"""Resolve body page numbers for the report's level-2 headings.

Run this only on the rendered PDF of the report, after building the first-pass
DOCX.  It reads text only; it does not train models, use labels, or touch
submission files.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
SOURCE = REPORT_DIR / "员工离职预测实验报告_正式稿.md"
OUTPUT = REPORT_DIR / "toc_pages.json"


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    source = SOURCE.read_text(encoding="utf-8")
    body = source.split("---", 2)[2] if source.startswith("---") else source
    headings = re.findall(r"^## (.+)$", body, flags=re.MULTILINE)
    pages = [normalize(page.extract_text() or "") for page in PdfReader(str(args.pdf)).pages]

    marker_candidates = [
        normalize("员工离职预测既是典型的二分类问题"),
        normalize("本课程项目基于 Kaggle Playground Series S6E12"),
    ]
    body_start = None
    for marker in marker_candidates:
        for index, page in enumerate(pages):
            if marker in page:
                body_start = index
                break
        if body_start is not None:
            break
    if body_start is None:
        for index, page in enumerate(pages):
            if "摘要" in page and "目录" not in page:
                body_start = index
                break
    if body_start is None:
        raise SystemExit("Could not locate the report body start in the PDF")

    mapping = {}
    missing = []
    for heading in headings:
        target = normalize(heading)
        for index in range(body_start, len(pages)):
            if target in pages[index]:
                mapping[heading] = index - body_start + 1
                break
        else:
            missing.append(heading)

    args.output.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(mapping, ensure_ascii=False, indent=2))
    print("body_start_pdf_page", body_start + 1, "mapped", len(mapping), "of", len(headings))
    if missing:
        print("MISSING", missing)


if __name__ == "__main__":
    main()
