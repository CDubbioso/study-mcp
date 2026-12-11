"""Baseline search: embed the question, rank chunks by cosine similarity.

Usage:
    python -m study_mcp.search "why does a hopfield network always settle" --k 5 --course "Neural Computing"
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from study_mcp.embed import Embedder, get_embedder
from study_mcp.ingest import Chunk


@dataclass
class Hit:
    score: float
    chunk: Chunk

    def where(self) -> str:
        c = self.chunk
        return f"p.{c.page}" if c.page else f"lines {c.line_start}-{c.line_end}"


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder):
        self.chunks, self.vectors, self.embedder = chunks, vectors, embedder

    @classmethod
    def load(cls, folder: Path = Path("index"), embedder: Embedder | None = None) -> "Index":
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        chunks = [Chunk(**json.loads(line)) for line in (folder / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        vectors = np.load(folder / "embeddings.npy")
        return cls(chunks, vectors, embedder or get_embedder(meta["model"]))

    def search(self, query: str, k: int = 5, course: str | None = None) -> list[Hit]:
        scores = self.vectors @ self.embedder.embed_query(query)
        if course:
            mask = np.array([c.course == course for c in self.chunks])
            scores = np.where(mask, scores, -1.0)
        top = np.argsort(-scores)[:k]
        return [Hit(float(scores[i]), self.chunks[i]) for i in top if scores[i] > -1.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--course", default=None)
    ap.add_argument("--index", type=Path, default=Path("index"))
    args = ap.parse_args()
    for h in Index.load(args.index).search(args.query, args.k, args.course):
        c = h.chunk
        print(f"{h.score:.3f}  {c.course} | {Path(c.file).name} | {h.where()}")
        print("       " + c.text[:160].replace("\n", " "))


if __name__ == "__main__":
    main()
