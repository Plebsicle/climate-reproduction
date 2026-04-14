"""Convert a PDF file to a plain-text (.txt) file.

Notes:
- This extracts embedded text. If the PDF pages are scanned images, the output
  will be mostly empty; OCR would be required in that case.

Usage:
  python scripts/pdf_to_txt.py input.pdf [output.txt]

Optional:
  --max-pages N   Convert only the first N pages
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract text from a PDF into a .txt file")
    parser.add_argument("pdf", type=Path, help="Path to input PDF")
    parser.add_argument(
        "out",
        type=Path,
        nargs="?",
        default=None,
        help="Path to output .txt (default: alongside PDF)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Convert only the first N pages (default: all)",
    )
    return parser.parse_args()


def pdf_to_text(pdf_path: Path, max_pages: int | None = None) -> str:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency 'pypdf'. Install it with: pip install pypdf"
        ) from exc

    reader = PdfReader(str(pdf_path))
    page_count = len(reader.pages)
    if max_pages is not None:
        if max_pages <= 0:
            raise ValueError("--max-pages must be >= 1")
        page_count = min(page_count, max_pages)

    chunks: list[str] = []
    for i in range(page_count):
        page = reader.pages[i]
        text = page.extract_text() or ""
        chunks.append(f"\n\n===== Page {i + 1} / {len(reader.pages)} =====\n\n")
        chunks.append(text)

    return "".join(chunks)


def main() -> None:
    args = _parse_args()

    pdf_path: Path = args.pdf
    if not pdf_path.is_file():
        raise SystemExit(f"PDF not found: {pdf_path}")

    out_path: Path
    if args.out is None:
        out_path = pdf_path.with_suffix(".txt")
    else:
        out_path = args.out
        if out_path.is_dir():
            out_path = out_path / (pdf_path.stem + ".txt")

    text = pdf_to_text(pdf_path, max_pages=args.max_pages)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8", errors="replace")

    print(f"Wrote: {out_path}")
    print(f"Chars: {len(text):,}")


if __name__ == "__main__":
    main()
