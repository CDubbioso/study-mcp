"""Inventory of your course material: what you have, in which formats, and how messy it is.

Point it at the folder that holds your courses (one subfolder per course is ideal).
Nothing is uploaded or changed; it only reads file names, sizes and PDF text.

Usage:
    python -m study_mcp.inventory "C:/Users/carlo/OneDrive/Leiden"
    python -m study_mcp.inventory "C:/Users/carlo/OneDrive/Leiden" --depth 2
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import logging
logging.getLogger("pypdf").setLevel(logging.ERROR)

KINDS = {
    ".pdf": "pdf",
    ".md": "notes", ".tex": "notes", ".txt": "notes",
    ".srt": "transcript", ".vtt": "transcript",
    ".pptx": "slides", ".ppt": "slides",
    ".docx": "doc", ".doc": "doc",
    ".ipynb": "notebook",
}
SKIP_DIRS = {".git", ".obsidian", "__pycache__", ".venv", "node_modules", ".ipynb_checkpoints"}


def pdf_stats(path: Path) -> tuple[int, bool]:
    """(pages, looks_scanned). Scanned = the first pages contain almost no extractable text."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = len(reader.pages)
        sample = "".join((reader.pages[i].extract_text() or "") for i in range(min(3, pages)))
        return pages, len(sample.strip()) < 40
    except Exception:
        return 0, False


def course_of(path: Path, root: Path, depth: int) -> str:
    parts = path.relative_to(root).parts[:-1]
    return "/".join(parts[:depth]) if parts else "(root)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--depth", type=int, default=1, help="folder levels that make up a course name")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()

    by_course: dict[str, Counter] = defaultdict(Counter)
    pages: Counter = Counter()
    scanned: list[str] = []
    other_ext: Counter = Counter()
    transcripts_as_txt: list[str] = []
    total_bytes = 0

    for f in root.rglob("*"):
        if not f.is_file() or any(p in SKIP_DIRS for p in f.parts):
            continue
        kind = KINDS.get(f.suffix.lower())
        if kind is None:
            other_ext[f.suffix.lower() or "(none)"] += 1
            continue
        course = course_of(f, root, args.depth)
        if kind == "notes" and f.suffix.lower() == ".txt" and "transcri" in f.name.lower():
            kind = "transcript"
            transcripts_as_txt.append(str(f.relative_to(root)))
        by_course[course][kind] += 1
        total_bytes += f.stat().st_size
        if kind == "pdf":
            n, is_scanned = pdf_stats(f)
            pages[course] += n
            if is_scanned:
                scanned.append(str(f.relative_to(root)))

    cols = ["pdf", "slides", "notes", "transcript", "doc", "notebook"]
    print(f"\n{'course':<40}" + "".join(f"{c:>11}" for c in cols) + f"{'pdf pages':>11}")
    for course in sorted(by_course):
        c = by_course[course]
        print(f"{course[:39]:<40}" + "".join(f"{c[k]:>11}" for k in cols) + f"{pages[course]:>11}")
    totals = sum(by_course.values(), Counter())
    print(f"{'TOTAL':<40}" + "".join(f"{totals[k]:>11}" for k in cols) + f"{sum(pages.values()):>11}")
    print(f"\n{len(by_course)} courses, {sum(totals.values())} files, {total_bytes / 1e6:.0f} MB")

    if scanned:
        print(f"\n{len(scanned)} PDFs look scanned (no text layer; will need OCR):")
        for s in scanned[:10]:
            print("  " + s)
        if len(scanned) > 10:
            print(f"  ... and {len(scanned) - 10} more")
    if other_ext:
        print("\nIgnored file types: " + ", ".join(f"{e} ({n})" for e, n in other_ext.most_common(10)))

    out = Path("eval/inventory.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "root": str(root),
        "courses": {k: dict(v) for k, v in sorted(by_course.items())},
        "pdf_pages": dict(pages),
        "scanned_pdfs": scanned,
        "ignored_types": dict(other_ext),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {out} (it contains your folder names: keep it out of git)")


if __name__ == "__main__":
    main()
