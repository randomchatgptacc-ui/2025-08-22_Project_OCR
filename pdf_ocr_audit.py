#!/usr/bin/env python3
"""
pdf_ocr_audit.py

CLI tool that scans a directory for PDF files, checks the first N pages for
extractable text using PyMuPDF (fitz), and runs OCR with ocrmypdf if the first
pages appear non-searchable (below a configurable character threshold).

Features:
- Recursive scan for .pdf files.
- Check up to --pages-to-check pages and count characters of extracted text.
- If char count < --threshold, perform OCR using ocrmypdf (Tesseract).
- Write OCR outputs into --output directory, preserving relative paths and filenames.
- Optional --backup-dir to copy originals before OCRing.
- --dry-run mode analyzes only; does not write backups or OCR outputs.
- CSV logging (--log) with detailed fields.
- Threaded processing (--workers).
- Exit codes:
    0 = all OK (no file-level failures)
    1 = fatal error (e.g., missing input directory)
    2 = partial errors (some files failed OCR/processing)

Usage example:
pdf-ocr-audit --input ./pdfs --output ./ocr_out --backup-dir ./backup_originals --lang deu+eng

Dependencies (should be installed by the user):
- PyMuPDF (imported as fitz)
- ocrmypdf
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Optional

import fitz  # PyMuPDF
import ocrmypdf

# CSV columns required
CSV_FIELDS = [
    "timestamp",
    "file",
    "searchable_before",
    "char_count_first_pages",
    "engine",
    "action",
    "status",
    "duration_s",
    "output_file",
    "backup_file",
    "error",
]

@dataclass
class ResultRow:
    timestamp: str
    file: str
    searchable_before: str
    char_count_first_pages: int
    engine: str
    action: str
    status: str
    duration_s: float
    output_file: str
    backup_file: str
    error: str

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="pdf-ocr-audit",
        description="Audit PDFs for searchability and run OCR on non-searchable files."
    )
    parser.add_argument("--input", "-i", required=True, help="Input directory to scan for PDFs.")
    parser.add_argument("--output", "-o", default="./ocr_out", help="Output directory for OCRed PDFs.")
    parser.add_argument("--backup-dir", "-b", default=None, help="Optional directory to copy originals before OCR.")
    parser.add_argument("--log", "-l", default="./ocr_log.csv", help="CSV log file path.")
    parser.add_argument("--lang", default="deu+eng", help="Language(s) for OCR (Tesseract), e.g., deu+eng")
    parser.add_argument("--threshold", type=int, default=80, help="Character threshold to consider a PDF searchable.")
    parser.add_argument("--pages-to-check", type=int, default=3, help="Number of first pages to check for text.")
    parser.add_argument("--workers", type=int, default=2, help="Number of worker threads.")
    parser.add_argument("--dry-run", action="store_true", help="Analyze only; do not write outputs or backups.")
    return parser.parse_args()

def find_pdfs(root: Path) -> list[Path]:
    """Recursively find .pdf files (case-insensitive) under root."""
    pdfs: list[Path] = []
    for p in root.rglob("*.pdf"):
        if p.is_file():
            pdfs.append(p)
    # Also consider uppercase extension
    for p in root.rglob("*.PDF"):
        if p.is_file() and p not in pdfs:
            pdfs.append(p)
    return sorted(pdfs)

def analyze_pdf_text_chars(pdf_path: Path, pages_to_check: int) -> int:
    """
    Extract text from up to pages_to_check first pages and return total character count.
    Raises exceptions upward for the caller to handle and log.
    """
    doc = fitz.open(str(pdf_path))
    try:
        total = 0
        pcount = min(doc.page_count, pages_to_check)
        for i in range(pcount):
            page = doc.load_page(i)
            text = page.get_text()
            if text:
                total += len(text)
        return total
    finally:
        doc.close()

def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

def write_csv_header_if_needed(log_path: Path, lock: Lock) -> None:
    """
    Ensure the CSV exists and has a header. Use lock to prevent race conditions among threads.
    """
    with lock:
        if not log_path.exists() or log_path.stat().st_size == 0:
            ensure_parent_dir(log_path)
            with log_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writeheader()

def append_csv_row(log_path: Path, lock: Lock, row: ResultRow) -> None:
    with lock:
        with log_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writerow(asdict(row))

def process_file(
    pdf_path: Path,
    input_root: Path,
    output_root: Path,
    backup_dir: Optional[Path],
    lang: str,
    threshold: int,
    pages_to_check: int,
    dry_run: bool,
) -> ResultRow:
    """
    Analyze a single PDF and perform OCR if needed. Returns a ResultRow describing the action/outcome.
    """
    start_time = time.time()
    timestamp = datetime.now(timezone.utc).isoformat()
    rel_path = pdf_path.relative_to(input_root)
    output_file_path = output_root.joinpath(rel_path)
    backup_file_path = Path("")  # empty string if none
    engine_str = "ocrmypdf+Tesseract"
    try:
        char_count = analyze_pdf_text_chars(pdf_path, pages_to_check)
    except Exception as e:
        duration = time.time() - start_time
        return ResultRow(
            timestamp=timestamp,
            file=str(pdf_path),
            searchable_before="unknown",
            char_count_first_pages=0,
            engine="",
            action="analyze_failed",
            status="failure",
            duration_s=round(duration, 3),
            output_file="",
            backup_file="",
            error=str(e),
        )

    searchable_before = "yes" if char_count >= threshold else "no"

    # Decide action
    if searchable_before == "yes":
        duration = time.time() - start_time
        return ResultRow(
            timestamp=timestamp,
            file=str(pdf_path),
            searchable_before=searchable_before,
            char_count_first_pages=char_count,
            engine="",
            action="skipped_searchable",
            status="success",
            duration_s=round(duration, 3),
            output_file="",
            backup_file="",
            error="",
        )

    # At this point, we should OCR
    if dry_run:
        duration = time.time() - start_time
        return ResultRow(
            timestamp=timestamp,
            file=str(pdf_path),
            searchable_before=searchable_before,
            char_count_first_pages=char_count,
            engine=engine_str,
            action="would_ocr_dry_run",
            status="dry-run",
            duration_s=round(duration, 3),
            output_file=str(output_file_path),
            backup_file=str(backup_file_path) if backup_file_path else "",
            error="",
        )

    # Ensure output parent dir exists
    ensure_parent_dir(output_file_path)

    # Optionally backup original
    if backup_dir:
        backup_target = backup_dir.joinpath(rel_path)
        ensure_parent_dir(backup_target)
        try:
            shutil.copy2(str(pdf_path), str(backup_target))
            backup_file_path = backup_target
        except Exception as e:
            duration = time.time() - start_time
            return ResultRow(
                timestamp=timestamp,
                file=str(pdf_path),
                searchable_before=searchable_before,
                char_count_first_pages=char_count,
                engine=engine_str,
                action="backup_failed",
                status="failure",
                duration_s=round(duration, 3),
                output_file="",
                backup_file="",
                error=f"backup_error: {e}",
            )

    # Perform OCR using ocrmypdf high-level API
    try:
        # ocrmypdf.ocr(input_file, output_file, language=lang, force_ocr=True)
        # We do not want to overwrite original; output_file is in output_root
        # Let ocrmypdf write the file; if it raises, capture exception.
        ocrmypdf.ocr(
            str(pdf_path),
            str(output_file_path),
            language=lang,
            force_ocr=True,
            progress_bar=False,
        )
        duration = time.time() - start_time
        return ResultRow(
            timestamp=timestamp,
            file=str(pdf_path),
            searchable_before=searchable_before,
            char_count_first_pages=char_count,
            engine=engine_str,
            action="ocr_completed",
            status="success",
            duration_s=round(duration, 3),
            output_file=str(output_file_path),
            backup_file=str(backup_file_path) if backup_file_path else "",
            error="",
        )
    except Exception as e:
        duration = time.time() - start_time
        # Attempt to remove partially written output file if exists
        try:
            if output_file_path.exists():
                output_file_path.unlink()
        except Exception:
            pass
        return ResultRow(
            timestamp=timestamp,
            file=str(pdf_path),
            searchable_before=searchable_before,
            char_count_first_pages=char_count,
            engine=engine_str,
            action="ocr_failed",
            status="failure",
            duration_s=round(duration, 3),
            output_file="",
            backup_file=str(backup_file_path) if backup_file_path else "",
            error=str(e),
        )

def main() -> None:
    args = parse_args()

    input_root = Path(args.input).resolve()
    output_root = Path(args.output).resolve()
    log_path = Path(args.log).resolve()
    backup_dir = Path(args.backup_dir).resolve() if args.backup_dir else None

    # Basic validation
    if not input_root.exists() or not input_root.is_dir():
        print(f"FATAL: Input directory does not exist or is not a directory: {input_root}", file=sys.stderr)
        sys.exit(1)

    # Prepare output and backup dirs (do not create input)
    if not args.dry_run:
        output_root.mkdir(parents=True, exist_ok=True)
        if backup_dir:
            backup_dir.mkdir(parents=True, exist_ok=True)

    # Find PDFs
    pdfs = find_pdfs(input_root)

    if not pdfs:
        # Nothing to do, but still ensure log header exists
        lock = Lock()
        write_csv_header_if_needed(log_path, lock)
        print("No PDF files found. Exiting.")
        sys.exit(0)

    lock = Lock()
    write_csv_header_if_needed(log_path, lock)

    # Threaded processing
    failures = 0
    fatal = False

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as exe:
        future_to_path = {
            exe.submit(
                process_file,
                pdf_path,
                input_root,
                output_root,
                backup_dir,
                args.lang,
                args.threshold,
                args.pages_to_check,
                args.dry_run,
            ): pdf_path
            for pdf_path in pdfs
        }

        for fut in as_completed(future_to_path):
            pdf_path = future_to_path[fut]
            try:
                row = fut.result()
            except Exception as e:
                # This should be rare because process_file catches its own exceptions.
                row = ResultRow(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    file=str(pdf_path),
                    searchable_before="unknown",
                    char_count_first_pages=0,
                    engine="",
                    action="worker_failed",
                    status="failure",
                    duration_s=0.0,
                    output_file="",
                    backup_file="",
                    error=str(e),
                )

            # Write CSV row
            try:
                append_csv_row(log_path, lock, row)
            except Exception as e:
                print(f"Error writing log for {pdf_path}: {e}", file=sys.stderr)
                # treat as failure
                failures += 1
                continue

            # Assess status
            if row.status != "success" and row.status != "dry-run":
                failures += 1

    # Final exit code
    if fatal:
        sys.exit(1)
    if failures > 0:
        sys.exit(2)
    sys.exit(0)

if __name__ == "__main__":
    main()
