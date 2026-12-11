from pathlib import Path

import yaml

from study_mcp.check_questions import check

EXAMPLE = Path(__file__).parent.parent / "eval" / "questions.example.yaml"


def test_example_file_is_valid_without_root():
    questions = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    assert check(questions, root=None) == []


def test_missing_fields_and_bad_type():
    errors = check([{"id": "a", "course": "X", "type": "trivia", "question": "?", "answer": "y",
                     "sources": [{"file": "f.pdf", "page": 1}]}, {"id": "b"}], None)
    assert any("type 'trivia'" in e for e in errors)
    assert any("b: missing" in e for e in errors)


def test_unanswerable_must_have_no_sources():
    errors = check([{"id": "u", "course": "X", "type": "unanswerable", "question": "?", "answer": "",
                     "sources": [{"file": "f.pdf", "page": 1}]}], None)
    assert errors == ["u: unanswerable questions must have no sources"]


def test_source_needs_location_and_existing_file(tmp_path):
    (tmp_path / "real.pdf").write_bytes(b"x")
    qs = [{"id": "q", "course": "X", "type": "lookup", "question": "?", "answer": "y",
           "sources": [{"file": "real.pdf"}, {"file": "gone.pdf", "page": 2}]}]
    errors = check(qs, tmp_path)
    assert "q: source real.pdf needs a page, slide, timestamp or line" in errors
    assert "q: file not found: gone.pdf" in errors


def test_duplicate_ids():
    q = {"id": "d", "course": "X", "type": "unanswerable", "question": "?", "answer": "", "sources": []}
    assert "duplicate id d (2 times)" in check([q, q], None)
