"""Tests for merging the T2-RAGBench pages that the source ships twice."""

from __future__ import annotations

from typing import Any

import pytest

from agentic_rag.data.t2_ragbench_loader import T2RagBenchLoader


def _row(**values: Any) -> dict[str, Any]:
    row = {
        "id": "q",
        "context_id": "ctx",
        "question": "How much revenue?",
        "context": "Revenue was 5.",
        "file_name": "ACME/2018/page_12.pdf",
        "company_name": "Acme Corp",
        "report_year": "2018",
        "program_answer": "5.0",
        "split": "train",
    }
    return {**row, **values}


@pytest.fixture
def load(monkeypatch: pytest.MonkeyPatch):
    def _load(rows: list[tuple[str, dict[str, Any]]]):
        loader = T2RagBenchLoader()
        monkeypatch.setattr(loader, "_iter_all_rows", lambda: iter(rows))
        return loader.load()

    return _load


def test_the_same_report_page_in_finqa_and_convfinqa_becomes_one_document(load):
    dataset = load(
        [
            ("FinQA", _row(id="f1", context_id="finqa_1")),
            ("ConvFinQA", _row(id="c1", context_id="conv_9")),
        ]
    )

    assert [doc.document_id for doc in dataset.documents] == ["t2_ragbench::FinQA::finqa_1"]
    assert {judgment.document_id for judgment in dataset.judgments} == {
        "t2_ragbench::FinQA::finqa_1"
    }
    assert len(dataset.queries) == 2


def test_tat_dqa_pages_are_merged_by_text_because_their_file_names_repeat(load):
    dataset = load(
        [
            ("TAT-DQA", _row(id="a", context_id="1", file_name="x.pdf", context="Cost: 7")),
            ("TAT-DQA", _row(id="b", context_id="2", file_name="x.pdf", context="cost  7")),
            ("TAT-DQA", _row(id="c", context_id="3", file_name="x.pdf", context="Cost: 8")),
        ]
    )

    assert len(dataset.documents) == 2


def test_documents_carry_a_readable_title_company_and_year(load):
    dataset = load([("TAT-DQA", _row(company_name="rogers-communications-inc"))])

    document = dataset.documents[0]
    assert document.title == "Rogers Communications Inc annual report 2018"
    assert document.metadata["entity"] == "Rogers Communications Inc"
    assert document.metadata["year"] == "2018"
