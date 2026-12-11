"""Validate eval/questions.yaml: required fields, types, unique ids, and that every source file exists.

Usage:
    python -m study_mcp.check_questions "C:/Users/carlo/OneDrive/Leiden"
    python -m study_mcp.check_questions "C:/Users/carlo/OneDrive/Leiden" --file eval/questions.example.yaml
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import yaml

TYPES = {"lookup", "concept", "cross_course", "unanswerable"}
REQUIRED = ("id", "course", "type", "question", "answer", "sources")


def check(questions: list[dict], root: Path | None) -> list[str]:
    errors = []
    ids = Counter(q.get("id") for q in questions)
    for dup, n in ids.items():
        if n > 1:
            errors.append(f"duplicate id {dup} ({n} times)")

    for q in questions:
        qid = q.get("id", "?")
        missing = [k for k in REQUIRED if k not in q]
        if missing:
            errors.append(f"{qid}: missing {', '.join(missing)}")
            continue
        if q["type"] not in TYPES:
            errors.append(f"{qid}: type '{q['type']}' not one of {sorted(TYPES)}")
        if q["type"] == "unanswerable":
            if q["sources"]:
                errors.append(f"{qid}: unanswerable questions must have no sources")
            continue
        if not q["answer"].strip():
            errors.append(f"{qid}: answer is empty")
        if not q["sources"]:
            errors.append(f"{qid}: needs at least one source")
        for s in q["sources"]:
            if "file" not in s:
                errors.append(f"{qid}: a source has no file")
                continue
            if not any(k in s for k in ("page", "slide", "timestamp", "line")):
                errors.append(f"{qid}: source {s['file']} needs a page, slide, timestamp or line")
            if root is not None and not (root / s["file"]).exists():
                errors.append(f"{qid}: file not found: {s['file']}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", help="course folder root, to check that source files exist")
    parser.add_argument("--file", type=Path, default=Path("eval/questions.yaml"))
    args = parser.parse_args()

    questions = yaml.safe_load(args.file.read_text(encoding="utf-8")) or []
    root = args.root.expanduser().resolve() if args.root else None
    errors = check(questions, root)

    by_type = Counter(q.get("type") for q in questions)
    by_course = Counter(q.get("course") for q in questions)
    print(f"{len(questions)} questions | " + ", ".join(f"{t} {by_type[t]}" for t in sorted(TYPES)))
    print("per course: " + ", ".join(f"{c} {n}" for c, n in sorted(by_course.items())))
    if by_type["unanswerable"] < max(1, len(questions) // 10):
        print("tip: aim for about 10% unanswerable questions")
    if errors:
        print(f"\n{len(errors)} problems:")
        for e in errors:
            print("  " + e)
    else:
        print("\nall good")


if __name__ == "__main__":
    main()
