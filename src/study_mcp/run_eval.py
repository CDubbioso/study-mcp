"""Run eval/questions.yaml against the index and report recall@k by course and question type.

A question is a hit when one of the top-k chunks is on a page (or transcript line) listed in its sources.
Unanswerable questions have no right chunk: the report shows their top score next to the answerable ones,
which is what a "not in your notes" threshold will be chosen from later.

Usage:
    python -m study_mcp.run_eval --name baseline
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import yaml

from study_mcp.search import Hit, Index


def source_matches(src: dict, hit: Hit) -> bool:
    c = hit.chunk
    if c.file != src["file"].replace("\\", "/"):
        return False
    if "page" in src:
        return c.page == src["page"]
    if "line" in src:
        return c.line_start is not None and c.line_start <= src["line"] <= c.line_end
    return True  # slide/timestamp sources: file-level match only


def score_question(q: dict, hits: list[Hit], indexed_files: set[str] | None = None) -> dict:
    out = {"id": q["id"], "course": q["course"], "type": q["type"], "top_score": hits[0].score if hits else 0.0}
    if q["type"] == "unanswerable":
        return out
    files = {s["file"].replace("\\", "/") for s in q["sources"]}
    if indexed_files is not None and not files & indexed_files:
        out["not_indexed"] = True  # the right file never made it into the index: an ingest problem, not a search miss
        return out
    ranks = [r for r, h in enumerate(hits, 1) if any(source_matches(s, h) for s in q["sources"])]
    found = [any(source_matches(s, h) for h in hits) for s in q["sources"]]
    out.update(
        hit=bool(ranks),
        rank=ranks[0] if ranks else None,
        all_sources=all(found),
        file_hit=any(h.chunk.file in files for h in hits),
    )
    return out


def pct(n: int, d: int) -> str:
    return f"{n}/{d} = {100 * n / d:.0f}%" if d else "-"


def report(results: list[dict], k: int) -> str:
    missing = [r for r in results if r.get("not_indexed")]
    ans = [r for r in results if r["type"] != "unanswerable" and not r.get("not_indexed")]
    lines = [f"recall@{k} (right page or line in the top {k}): {pct(sum(r['hit'] for r in ans), len(ans))}"]
    lines.append(f"right file in the top {k}:                     {pct(sum(r['file_hit'] for r in ans), len(ans))}")
    ranks = [r["rank"] for r in ans if r["rank"]]
    if ranks:
        lines.append(f"mean reciprocal rank:                         {sum(1 / x for x in ranks) / len(ans):.2f}")
    for key in ("course", "type"):
        groups = defaultdict(list)
        for r in ans:
            groups[r[key]].append(r)
        lines.append(f"\nby {key}:")
        for name, rs in sorted(groups.items()):
            lines.append(f"  {name:<24} {pct(sum(r['hit'] for r in rs), len(rs))}")
    if missing:
        lines.append(f"\nnot counted, source file missing from the index: {', '.join(r['id'] for r in missing)}")
    cross = [r for r in ans if r["type"] == "cross_course"]
    if cross:
        lines.append(f"\ncross-course questions with every source found: {pct(sum(r['all_sources'] for r in cross), len(cross))}")
    un = [r for r in results if r["type"] == "unanswerable"]
    if un:
        tops = [r["top_score"] for r in ans]
        lines.append("\nunanswerable (should say 'not in your notes'), top-1 similarity:")
        for r in un:
            lines.append(f"  {r['id']}  {r['top_score']:.3f}")
        lines.append(
            f"  answerable questions, top-1 similarity: median {statistics.median(tops):.3f}, "
            f"min {min(tops):.3f}, max {max(tops):.3f}"
        )
        lines.append("  (if the two ranges overlap, a score threshold alone can't tell them apart)")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=Path("eval/questions.yaml"))
    ap.add_argument("--index", type=Path, default=Path("index"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--name", default="baseline")
    args = ap.parse_args()

    questions = yaml.safe_load(args.questions.read_text(encoding="utf-8"))
    index = Index.load(args.index)
    indexed = {c.file for c in index.chunks}
    results, misses = [], []
    for q in questions:
        hits = index.search(q["question"], args.k)
        r = score_question(q, hits, indexed)
        r["retrieved"] = [{"file": h.chunk.file, "where": h.where(), "score": round(h.score, 3)} for h in hits]
        results.append(r)
        if q["type"] != "unanswerable" and not r.get("not_indexed") and not r["hit"]:
            misses.append((q, r))

    print(report(results, args.k))
    if misses:
        print(f"\nmisses ({len(misses)}):")
        for q, r in misses:
            print(f"  {q['id']}  {q['question']}")
            for s in q["sources"]:
                print(f"      want: {Path(s['file']).name} {'p.' + str(s['page']) if 'page' in s else 'line ' + str(s.get('line', '?'))}")
            for x in r["retrieved"][:3]:
                print(f"      got:  {Path(x['file']).name} {x['where']} ({x['score']})")

    out = Path("eval/results")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved eval/results/{args.name}.json")


if __name__ == "__main__":
    main()
