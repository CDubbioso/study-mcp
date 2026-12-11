from pathlib import Path

import numpy as np
import yaml

from study_mcp.embed import HashEmbedder
from study_mcp.ingest import Chunk, build_chunks, chunk_lines, fix_spaces, save_index, split_text
from study_mcp.run_eval import report, score_question, source_matches
from study_mcp.search import Hit, Index


def test_fix_spaces_splits_glued_words_only():
    fixed = fix_spaces("Consideragainthesituationinthepreviousexample. heteroskedasticity is long")
    assert "Consider again the situation" in fixed
    assert "heteroskedasticity" in fixed  # real long word, under the 20-letter threshold


def test_fix_spaces_leaves_normal_text():
    t = "VaR at 99% for a 10-day horizon is sqrt(10) times the one-day VaR"
    assert fix_spaces(t) == t


def test_split_text_respects_limit_and_keeps_everything():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    pieces = split_text(text, max_chars=300)
    assert all(len(p) <= 300 for p in pieces)
    assert "Sentence number 199" in pieces[-1]
    assert len(pieces) > 5


def test_chunk_lines_ranges_overlap_and_cover_everything():
    lines = [f"line {i} " + "x" * 80 for i in range(1, 101)]
    chunks = chunk_lines(lines, max_chars=500)
    assert chunks[0][0] == 1 and chunks[-1][1] == 100
    for (a1, b1, _), (a2, b2, _) in zip(chunks, chunks[1:]):
        assert a2 <= b1 + 1 and a2 > a1  # next chunk starts inside or right after the previous one
    covered = {n for a, b, _ in chunks for n in range(a, b + 1)}
    assert covered == set(range(1, 101))


def test_build_chunks_transcript_and_course(tmp_path: Path):
    course = tmp_path / "Uni" / "Neural Computing" / "transcripts"
    course.mkdir(parents=True)
    (course / "transcript_cnn.txt").write_text("\n".join(f"sentence {i} about convolution" for i in range(50)), encoding="utf-8")
    chunks, log = build_chunks(tmp_path, [{"path": "Uni/Neural Computing", "course": "Neural Computing"}], [])
    assert chunks and all(c.course == "Neural Computing" and c.kind == "transcript" for c in chunks)
    assert chunks[0].file == "Uni/Neural Computing/transcripts/transcript_cnn.txt"
    assert chunks[0].line_start == 1


def test_build_chunks_course_depth_and_exclude(tmp_path: Path):
    for course in ("Risk Management", "Time Series"):
        d = tmp_path / "Finance" / course
        d.mkdir(parents=True)
        (d / "notes.txt").write_text("garch volatility model\n" * 5, encoding="utf-8")
    (tmp_path / "Finance" / "Time Series" / "Full Book.txt").write_text("skip me\n", encoding="utf-8")
    chunks, _ = build_chunks(tmp_path, [{"path": "Finance", "course_depth": 1}], ["**/Full Book*"])
    assert {c.course for c in chunks} == {"Risk Management", "Time Series"}
    assert not any("Full Book" in c.file for c in chunks)


def test_damaged_pdf_is_logged_not_fatal(tmp_path: Path):
    d = tmp_path / "C"
    d.mkdir()
    (d / "broken.pdf").write_bytes(b"not a pdf")
    chunks, log = build_chunks(tmp_path, [{"path": "C", "course": "C"}], [])
    assert chunks == [] and any("DAMAGED" in line for line in log)


def make_index(tmp_path: Path) -> Index:
    chunks = [
        Chunk(0, "Neural Computing", "nc/notes.pdf", "pdf", 11, None, None, "hopfield network capacity patterns neurons"),
        Chunk(1, "Neural Computing", "nc/cnn.txt", "transcript", None, 10, 20, "convolution kernel padding stride output size"),
        Chunk(2, "Risk Management", "rm/week2.pdf", "pdf", 15, None, None, "ewma lambda volatility update"),
    ]
    emb = HashEmbedder()
    vectors = emb.embed_documents([c.text for c in chunks])
    save_index(tmp_path / "index", chunks, vectors, "hash", [])
    return Index.load(tmp_path / "index")


def test_index_roundtrip_and_search(tmp_path: Path):
    index = make_index(tmp_path)
    hits = index.search("how many patterns can a hopfield network store", k=2)
    assert hits[0].chunk.page == 11
    only_rm = index.search("volatility", k=3, course="Risk Management")
    assert [h.chunk.course for h in only_rm] == ["Risk Management"]


def test_source_matching_page_and_line():
    page_hit = Hit(0.9, Chunk(0, "c", "a.pdf", "pdf", 11, None, None, "t"))
    line_hit = Hit(0.9, Chunk(1, "c", "b.txt", "transcript", None, 10, 20, "t"))
    assert source_matches({"file": "a.pdf", "page": 11}, page_hit)
    assert not source_matches({"file": "a.pdf", "page": 12}, page_hit)
    assert source_matches({"file": "b.txt", "line": 15}, line_hit)
    assert not source_matches({"file": "b.txt", "line": 25}, line_hit)
    assert source_matches({"file": "b\\x.txt".replace("b\\x", "b"), "line": 10}, line_hit)


def test_score_question_and_report(tmp_path: Path):
    index = make_index(tmp_path)
    qs = [
        {"id": "a", "course": "Neural Computing", "type": "lookup", "question": "hopfield capacity patterns neurons",
         "answer": "x", "sources": [{"file": "nc/notes.pdf", "page": 11}]},
        {"id": "b", "course": "Risk Management", "type": "concept", "question": "unrelated words entirely",
         "answer": "x", "sources": [{"file": "rm/week2.pdf", "page": 15}]},
        {"id": "u", "course": "Risk Management", "type": "unanswerable", "question": "bitcoin", "answer": "", "sources": []},
    ]
    results = [score_question(q, index.search(q["question"], 1)) for q in qs]
    assert results[0]["hit"] and results[0]["rank"] == 1
    assert not results[1]["hit"]
    assert "top_score" in results[2] and "hit" not in results[2]
    text = report(results, 1)
    assert "1/2 = 50%" in text and "unanswerable" in text


def test_question_with_unindexed_file_is_not_counted(tmp_path: Path):
    index = make_index(tmp_path)
    q = {"id": "z", "course": "Risk Management", "type": "lookup", "question": "ewma", "answer": "x",
         "sources": [{"file": "rm/not_ingested.pdf", "page": 1}]}
    r = score_question(q, index.search(q["question"], 3), {c.file for c in index.chunks})
    assert r.get("not_indexed") and "hit" not in r
    assert "source file missing from the index: z" in report([r], 3)
