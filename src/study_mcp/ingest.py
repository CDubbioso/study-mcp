"""Turn course files into chunks, each tagged with course, file, and PDF page or transcript lines, then embed them.

Usage:
    python -m study_mcp.ingest                      # reads sources.yaml, writes index/
    python -m study_mcp.ingest --no-embed           # chunk only, to check the log first
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import yaml

logging.getLogger("pypdf").setLevel(logging.ERROR)

MAX_CHARS = 1000        # target chunk size
MIN_PAGE_CHARS = 40     # pages with less text than this are logged as empty
LINE_OVERLAP = 2        # transcript chunks share their last lines with the next chunk
BOOK_PAGES = 300        # a PDF this long, in a course that also has a Chapters folder, counts as a full book
TEXT_EXTS = {".txt", ".md"}


@dataclass
class Chunk:
    id: int
    course: str
    file: str               # relative to root, forward slashes: same form as eval/questions.yaml
    kind: str               # pdf | transcript | note
    page: int | None        # PDF page (1-based, what a PDF viewer shows)
    line_start: int | None  # 1-based, for .txt/.md
    line_end: int | None
    text: str


# ---------- cleaning ----------

def fix_spaces(text: str) -> str:
    """Some textbook PDFs glue words together ('Consideragainthesituation'). Split long letter runs
    into words. Only runs of 20+ letters are touched, so real long words and formulas stay as they are."""
    if not re.search(r"[A-Za-z]{20,}", text):
        return text
    import wordninja

    return re.sub(r"[A-Za-z]{20,}", lambda m: " ".join(wordninja.split(m.group())), text)


def split_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split one page into pieces of at most max_chars, at paragraph or sentence boundaries."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    pieces, current = [], ""
    for part in re.split(r"(?<=[.!?])\s+|\n{2,}", text):
        if current and len(current) + len(part) + 1 > max_chars:
            pieces.append(current.strip())
            current = ""
        while len(part) > max_chars:      # one huge unbroken piece
            pieces.append(part[:max_chars])
            part = part[max_chars:]
        current += part + " "
    if current.strip():
        pieces.append(current.strip())
    return pieces


def chunk_lines(lines: list[str], max_chars: int = MAX_CHARS) -> list[tuple[int, int, str]]:
    """Group transcript lines into (first_line, last_line, text), 1-based, with a small overlap."""
    out, start, size, i = [], 0, 0, 0
    while i < len(lines):
        size += len(lines[i]) + 1
        i += 1
        if size >= max_chars or i == len(lines):
            text = "\n".join(lines[start:i]).strip()
            if text:
                out.append((start + 1, i, text))
            if i == len(lines):
                break
            start = max(start + 1, i - LINE_OVERLAP)
            size = sum(len(x) + 1 for x in lines[start:i])
    return out


# ---------- reading files ----------

def read_pdf(path: Path, log: list[str], rel: str) -> list[tuple[int, str]]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        n = len(reader.pages)
    except Exception as e:  # damaged file
        log.append(f"DAMAGED  {rel}: {type(e).__name__}: {e}")
        return []
    pages, empty, bad = [], 0, 0
    for i in range(n):
        try:
            text = reader.pages[i].extract_text() or ""
        except Exception:
            bad += 1
            continue
        if len(text.strip()) < MIN_PAGE_CHARS:
            empty += 1
            continue
        pages.append((i + 1, fix_spaces(text)))
    if bad:
        log.append(f"BADPAGES {rel}: {bad} of {n} pages could not be read")
    if empty and empty >= n / 2:
        log.append(f"EMPTY    {rel}: {empty} of {n} pages have no text (scanned? needs OCR)")
    return pages


def course_of(rel_to_source: Path, source: dict) -> str:
    if "course" in source:
        return source["course"]
    depth = source.get("course_depth", 1)
    parts = rel_to_source.parts
    return parts[depth - 1] if len(parts) >= depth else Path(source["path"]).name


def is_full_book(path: Path, course_dir: Path, n_pages: int) -> bool:
    chapters = [d for d in course_dir.rglob("*") if d.is_dir() and d.name.lower() == "chapters"]
    if not chapters or n_pages < BOOK_PAGES:
        return False
    return not any(c in path.parents for c in chapters) and sum(1 for c in chapters for _ in c.glob("*.pdf")) >= 3


def iter_files(root: Path, sources: list[dict], exclude: list[str]):
    for source in sources:
        base = root / source["path"]
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".pdf", *TEXT_EXTS}:
                continue
            rel = path.relative_to(root).as_posix()
            if any(fnmatch(rel, pat) for pat in exclude):
                continue
            yield path, rel, source, base


def build_chunks(root: Path, sources: list[dict], exclude: list[str]) -> tuple[list[Chunk], list[str]]:
    log: list[str] = []
    chunks: list[Chunk] = []
    for path, rel, source, base in iter_files(root, sources, exclude):
        course = course_of(path.relative_to(base), source)
        if path.suffix.lower() == ".pdf":
            pages = read_pdf(path, log, rel)
            if not pages:
                continue
            n_pages = max(p for p, _ in pages)
            course_dir = base / Path(course) if "course_depth" in source else base
            if is_full_book(path, course_dir, n_pages):
                log.append(f"SKIPPED  {rel}: {n_pages}-page full book, the course has chapter files")
                continue
            for page, text in pages:
                for piece in split_text(text):
                    chunks.append(Chunk(len(chunks), course, rel, "pdf", page, None, None, piece))
        else:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            kind = "transcript" if "transcript" in rel.lower() else "note"
            for a, b, text in chunk_lines(lines):
                chunks.append(Chunk(len(chunks), course, rel, kind, None, a, b, text))
    return chunks, log


# ---------- index on disk ----------

def embed_text(c: Chunk) -> str:
    """What the model sees: a short header gives it the course and file name as context."""
    return f"{c.course} | {Path(c.file).stem}\n{c.text}"


def save_index(out: Path, chunks: list[Chunk], vectors: np.ndarray | None, model: str, log: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    if vectors is not None:
        np.save(out / "embeddings.npy", vectors)
    (out / "meta.json").write_text(json.dumps({"model": model, "chunks": len(chunks)}, indent=2), encoding="utf-8")
    (out / "ingest_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=Path, default=Path("sources.yaml"))
    ap.add_argument("--out", type=Path, default=Path("index"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-embed", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.sources.read_text(encoding="utf-8"))
    root = Path(cfg["root"])
    t0 = time.time()
    chunks, log = build_chunks(root, cfg["sources"], cfg.get("exclude", []))
    print(f"{len(chunks)} chunks from {len({c.file for c in chunks})} files in {time.time() - t0:.0f}s")
    by_course: dict[str, int] = {}
    for c in chunks:
        by_course[c.course] = by_course.get(c.course, 0) + 1
    for course, n in sorted(by_course.items()):
        print(f"  {course}: {n}")
    for line in log:
        print(line)

    from study_mcp.embed import DEFAULT_MODEL, get_embedder

    model = args.model or DEFAULT_MODEL
    vectors = None
    if not args.no_embed:
        print(f"embedding with {model} (first run downloads the model)...")
        embedder = get_embedder(model)
        texts = [embed_text(c) for c in chunks]
        parts = []
        t_embed = time.time()
        for i in range(0, len(texts), 128):
            parts.append(embedder.embed_documents(texts[i : i + 128]))
            done = min(i + 128, len(texts))
            eta = (time.time() - t_embed) / done * (len(texts) - done)
            print(f"  {done}/{len(texts)}  about {eta / 60:.1f} min left   ", end="\r")
        vectors = np.vstack(parts)
        print()
    save_index(args.out, chunks, vectors, model, log)
    print(f"saved to {args.out}/ in {time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
