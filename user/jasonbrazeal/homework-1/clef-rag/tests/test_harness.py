import json
import math
import threading
import time

import pytest
from fakes import FakeModels

from clef_rag.config import RagError
from clef_rag.harness import runner
from clef_rag.harness.cache import JsonCache
from clef_rag.harness.capacity import TokenBudget
from clef_rag.harness.config import load_config
from clef_rag.harness.generation_eval import (
    aggregate,
    generate,
    is_infrastructure_error,
    scores,
)
from clef_rag.harness.judge import groundedness, judge_answer
from clef_rag.harness.questions import (
    GenerationQuestion,
    RetrievalQuestion,
    build_views,
    select,
)
from clef_rag.harness.retrieval_eval import paper_recall, score_question
from clef_rag.harness.stats import cohen_kappa, compare, paired_permutation_test
from clef_rag.index import Index
from clef_rag.ingest import ingest
from clef_rag.models import TruncatedEmbeddings
from clef_rag.retrieve import Retriever, RetrieverSettings


def canonical_item(**overrides):
    item = {
        "id": "t-01",
        "track": "BioASQ",
        "category": "single-paper",
        "question": "Which method reranks sparse retrieval?",
        "retrieval_split": "dev",
        "generation_split": "dev",
        "gold_sources": [{"paper": "paper1", "pages": [2]}],
        "reference_answer": "Sparse retrieval with reranking.",
        "evidence": [{"paper": "paper1", "page": 2, "quote": "Conclusion."}],
        "reference_status": "drafted",
    }
    return {**item, **overrides}


def unanswerable_item(**overrides):
    return canonical_item(
        id="t-u1",
        category="unanswerable",
        question="Which team won the 2027 edition?",
        retrieval_split=None,
        gold_sources=[],
        evidence=[],
        reference_answer="The corpus does not cover 2027; abstain.",
        rationale="Outside the corpus.",
        **overrides,
    )


def generation_question(answerable=True):
    return GenerationQuestion(
        id="t-01" if answerable else "t-u1",
        track="BioASQ",
        category="single-paper" if answerable else "unanswerable",
        split="dev",
        question="Which method reranks sparse retrieval?",
        answerable=answerable,
        reference_answer="Sparse retrieval with reranking.",
        reference_status="drafted",
        gold_sources=[],
        evidence=[],
        rationale=None,
    )


def test_truncated_embeddings_keep_prefix_at_unit_length():
    class Fixed(FakeModels):
        def embed_documents(self, texts):
            return [[3.0, 4.0, 12.0] for _ in texts]

    truncated = TruncatedEmbeddings(Fixed(), 2)
    assert truncated.embed_query("x") == pytest.approx([0.6, 0.8])
    with pytest.raises(RagError, match="Cannot truncate"):
        TruncatedEmbeddings(Fixed(), 4).embed_query("x")


def test_variant_index_reuses_full_size_embedding_cache(corpus):
    data, directory, html, models, first = corpus
    calls = models.calls
    variant = directory / "variants" / "dim-2"
    manifest = ingest(
        data,
        variant,
        models,
        html_file=html,
        progress=lambda _: None,
        dimensions=2,
        cache_dir=directory,
    )
    assert models.calls == calls
    assert manifest["new_embeddings"] == 0
    assert manifest["embedding_dimensions"] == 2
    assert manifest["chunks"] == first["chunks"]
    with Index(variant) as index:
        assert index.dimensions == 2
        stored = index.collection.get(limit=1, include=["embeddings"])["embeddings"]
        assert len(stored[0]) == 2
        hits = Retriever(index, models).search("sparse retrieval")
        assert hits[0]["document_id"] == "paper1"


def test_retriever_settings_change_ranking_but_defaults_do_not(corpus):
    _, directory, _, models, _ = corpus
    with Index(directory) as index:
        default = Retriever(index, models).search("sparse retrieval")
        explicit = Retriever(index, models, RetrieverSettings()).search(
            "sparse retrieval"
        )
        assert [h["id"] for h in default] == [h["id"] for h in explicit]
        assert default[0]["page"] == 1 and default[0]["start_char"] == 0
        no_intro = Retriever(
            index, models, RetrieverSettings(prepend_intro=False)
        ).search("conclusion")
        assert no_intro[0]["page"] == 2
        everything = Retriever(index, models).search("retrieval", top_k=0)
        assert len(everything) > 6
        shuffled = Retriever(index, models, RetrieverSettings(shuffle=True))
        assert [h["id"] for h in shuffled.search("q")] == [
            h["id"] for h in shuffled.search("q")
        ]
    with pytest.raises(RagError, match="semantic_weight"):
        RetrieverSettings(semantic_weight=2)


def test_score_question_reports_depth_and_paper_recall(corpus):
    _, directory, _, models, _ = corpus
    question = RetrievalQuestion(
        id="q",
        track="BioASQ",
        category="single-paper",
        split="dev",
        question="sparse retrieval reranking conclusion",
        gold_sources=[{"paper": "paper1", "pages": [2]}],
    )
    with Index(directory) as index:
        row = score_question(Retriever(index, models), question, (1, 6), (20,), 40)
    assert set(row["metrics"]) == {"1", "6"}
    assert row["recall_at_depth"]["20"] == 1.0
    assert row["paper_recall"]["1"] == 1.0
    assert len(row["retrieved"]) <= 6
    sources = [{"document_id": "b", "page": 1}, {"document_id": "a", "page": 3}]
    gold = [{"paper": "a", "pages": [2]}, {"paper": "c", "pages": [2]}]
    assert paper_recall(sources, gold, 1) == 0
    assert paper_recall(sources, gold, 2) == 0.5


def test_views_share_questions_and_reject_inconsistencies():
    retrieval, generation = build_views([canonical_item(), unanswerable_item()])
    assert [q["id"] for q in retrieval] == ["t-01"]
    assert "papers" not in retrieval[0]
    assert [q["answerable"] for q in generation] == [True, False]
    assert generation[1]["grounding"] is None
    with pytest.raises(ValueError, match="page 2"):
        build_views([canonical_item(gold_sources=[{"paper": "paper1", "pages": [1]}])])
    with pytest.raises(ValueError, match="must also be retrieval"):
        build_views([canonical_item(retrieval_split=None)])
    with pytest.raises(ValueError, match="Duplicate"):
        build_views([canonical_item(), canonical_item()])


def test_select_filters_split_and_spreads_a_limited_sample():
    questions = [
        RetrievalQuestion(
            str(i), "t", "single-paper", "dev" if i < 8 else "test", "q", []
        )
        for i in range(10)
    ]
    assert len(select(questions, "test", None)) == 2
    assert [q.id for q in select(questions, "dev", 4)] == ["0", "2", "4", "6"]
    assert len(select(questions, "all", None)) == 10


def test_config_enforces_model_policy_and_baseline(tmp_path):
    def write(**overrides):
        config = {
            "baseline": "baseline",
            "retrieval_questions": "r.json",
            "generation_questions": "g.json",
            "generator": "gemma3:4b",
            "judge": "gemma3:12b",
            "systems": [{"name": "baseline"}],
            **overrides,
        }
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config))
        return path

    config = load_config(write(), tmp_path)
    assert config.system("baseline").retriever == RetrieverSettings()
    with pytest.raises(ValueError, match="different model"):
        load_config(write(judge="gemma3:4b"), tmp_path)
    with pytest.raises(ValueError, match="not allowed"):
        load_config(write(judge="llama3:70b"), tmp_path)
    with pytest.raises(ValueError, match="not a configured system"):
        load_config(write(baseline="other"), tmp_path)
    with pytest.raises(ValueError, match="unknown keys"):
        load_config(write(systems=[{"name": "baseline", "rerank": True}]), tmp_path)
    with pytest.raises(ValueError, match="not allowed"):
        load_config(
            write(systems=[{"name": "baseline", "embedding": {"model": "bge-m3"}}]),
            tmp_path,
        )


def test_judge_restricts_support_to_cited_sources_and_scores_groundedness():
    claims = [
        {"text": "A uses BM25.", "sources": ["S1", "S2"]},
        {"text": "B uses SPLADE.", "sources": ["S3"]},
    ]

    class Judge:
        def chat(self, system, question, schema, max_tokens):
            assert schema["properties"]["claims"]["minItems"] == 2
            assert "system" not in json.loads(question)
            return {
                "claims": [
                    {
                        "claim": 2,
                        "reason": "",
                        "supporting_sources": [],
                        "supported": False,
                    },
                    {
                        "claim": 1,
                        "reason": "",
                        "supporting_sources": ["S1", "S3"],
                        "supported": True,
                    },
                ],
                "answered": True,
                "correctness_reason": "",
                "correctness": "partial",
                "completeness": "partial",
                "relevance": "relevant",
                "unsolicited_content": False,
            }

    sources = [
        {"source_id": s, "document_id": "p", "title": "t", "page": 2, "text": "x"}
        for s in ("S1", "S2", "S3")
    ]
    verdict = judge_answer(Judge(), generation_question(), claims, sources)
    assert [c["claim"] for c in verdict["claims"]] == [1, 2]
    assert verdict["claims"][0]["supporting_sources"] == ["S1"]
    assert groundedness(claims, verdict) == {
        "citation_precision": pytest.approx(1 / 3),
        "citation_recall": 0.5,
    }


def row_with(answerable, supported, verdict=None):
    return {
        "id": "x",
        "answerable": answerable,
        "reference_status": "drafted",
        "generation": {
            "supported": supported,
            "answer": "Two words" if supported else "",
            "claims": [{"text": "Two words", "sources": ["S1"]}] if supported else [],
            "cached": False,
            "seconds": 1.0,
        },
        "judge": {"verdict": verdict, "cached": False, "seconds": 1.0}
        if verdict
        else None,
    }


VERDICT = {
    "claims": [
        {"claim": 1, "reason": "", "supporting_sources": ["S1"], "supported": True}
    ],
    "answered": True,
    "correctness_reason": "",
    "correctness": "partial",
    "completeness": "complete",
    "relevance": "relevant",
    "unsolicited_content": True,
}


def test_abstention_is_its_own_axis():
    abstained = row_with(True, False)
    abstained["scores"] = scores(abstained)
    assert abstained["scores"] == {
        "answered": False,
        "judged": False,
        "words": 0,
        "answer_score": 0.0,
    }
    answered = row_with(True, True, VERDICT)
    answered["scores"] = scores(answered)
    assert answered["scores"]["answer_score"] == 0.5
    assert answered["scores"]["citation_recall"] == 1.0
    refused = row_with(False, False)
    refused["scores"] = scores(refused)
    hallucinated = row_with(False, True, {**VERDICT, "correctness": "incorrect"})
    hallucinated["scores"] = scores(hallucinated)
    result = aggregate([abstained, answered, refused, hallucinated, {"id": "e"}])
    assert result["errors"] == 1
    assert result["abstention"] == {
        "answer_rate_answerable": 0.5,
        "abstention_rate_unanswerable": 0.5,
    }
    assert result["primary"]["answer_score"] == 0.25
    assert result["correctness"]["n"] == 1 and result["correctness"]["mean"] == 0.5
    assert result["conciseness"]["unsolicited_rate"] == 1.0
    assert result["diagnostic"] == {"grounded_not_correct": 1}


def test_generation_cache_reuses_only_identical_retrieval(tmp_path, monkeypatch):
    calls = []

    def fake_answer(question, sources, models):
        calls.append(question)
        return {"supported": True, "answer": "A [S1]", "sources": sources[:1]}

    monkeypatch.setattr("clef_rag.harness.generation_eval.generate_answer", fake_answer)
    cache = JsonCache(tmp_path)
    question = generation_question()
    sources = [{"chunk_id": "c1", "source_id": "S1"}]
    assert generate(question, sources, "k", None, cache)["cached"] is False
    assert generate(question, sources, "k", None, cache)["cached"] is True
    changed = [{"chunk_id": "c2", "source_id": "S1"}]
    assert generate(question, changed, "k", None, cache)["cached"] is False
    assert len(calls) == 2


def test_chain_failures_score_as_non_answers_but_server_errors_propagate(
    tmp_path, monkeypatch
):
    def failing(message):
        def answer(*_):
            raise RagError(message)

        return answer

    cache = JsonCache(tmp_path)
    sources = [{"chunk_id": "c1"}]
    monkeypatch.setattr(
        "clef_rag.harness.generation_eval.generate_answer",
        failing("The local model returned invalid structured output."),
    )
    record = generate(generation_question(), sources, "a", None, cache)
    assert record["supported"] is False and "invalid" in record["failure"]
    monkeypatch.setattr(
        "clef_rag.harness.generation_eval.generate_answer",
        failing("Local llama.cpp answer request failed: Connection error."),
    )
    with pytest.raises(RagError, match="Connection"):
        generate(generation_question(), sources, "b", None, cache)
    assert is_infrastructure_error(RagError("Error code: 500 - boom"))


def test_permutation_test_and_kappa():
    assert paired_permutation_test([0.0, 0.0], 100, 1) == 1.0
    assert paired_permutation_test([0.5] * 12, 2000, 1) < 0.01
    assert paired_permutation_test([0.5, -0.5] * 6, 2000, 1) > 0.5
    comparison = compare({"a": 0.2, "b": 0.5}, {"a": 0.6, "b": 0.5, "c": 1}, 100, 1)
    assert comparison.n == 2 and comparison.improved == 1 and comparison.tied == 1
    assert comparison.deltas["a"] == pytest.approx(0.4)
    assert cohen_kappa(["y", "y", "n", "n"], ["y", "n", "n", "n"]) == pytest.approx(0.5)
    assert cohen_kappa(["y", "y"], ["y", "y"]) == 1.0


def test_token_budget_admits_requests_up_to_capacity():
    budget = TokenBudget(10)
    order = []

    def hold(name, tokens, seconds):
        with budget.reserve(tokens):
            order.append(f"{name}+")
            time.sleep(seconds)
            order.append(f"{name}-")

    first = threading.Thread(target=hold, args=("a", 6, 0.2))
    first.start()
    time.sleep(0.05)
    second = threading.Thread(target=hold, args=("b", 6, 0))
    second.start()
    first.join()
    second.join()
    assert order == ["a+", "a-", "b+", "b-"]
    with budget.reserve(100):
        assert budget.available == 0


class FakeChat:
    """Answers every prompt in the generation chain and the judge deterministically."""

    def __init__(self, model):
        self.chat_model = model

    def digest(self, model):
        return "fake"

    def chat(self, system, question, schema=None, max_tokens=900):
        title = (schema or {}).get("title")
        if title == "judge_verdict":
            claims = schema["properties"]["claims"]["minItems"]
            return {
                **VERDICT,
                "correctness": "correct",
                "claims": [
                    {
                        "claim": n,
                        "reason": "",
                        "supporting_sources": ["S1"],
                        "supported": True,
                    }
                    for n in range(1, claims + 1)
                ],
            }
        if title == "answer_claims":
            return {
                "supported": True,
                "claims": [{"text": "Sparse retrieval.", "sources": ["S1"]}],
            }
        if "2027" in question:
            return {"supported": False, "reason": "Absent.", "unsupported_sources": []}
        return {"supported": True, "reason": "Present.", "unsupported_sources": []}


def test_harness_runs_matrix_writes_record_and_resumes(corpus, monkeypatch):
    _, directory, _, models, _ = corpus
    root = directory.parent
    monkeypatch.setattr(runner, "LocalModels", lambda *_: models)
    monkeypatch.setattr("clef_rag.harness.indexes.LocalModels", lambda *_: models)
    monkeypatch.setattr(runner, "BudgetedModels", FakeChat)
    monkeypatch.setattr(runner, "server_info", lambda port: {"port": port})
    second = canonical_item(
        id="t-02",
        question="classification of biomedical entities conclusion",
        generation_split=None,
        gold_sources=[{"paper": "paper2", "pages": [2]}],
    )
    retrieval, generation = build_views([canonical_item(), second, unanswerable_item()])
    (root / "r.json").write_text(json.dumps(retrieval))
    (root / "g.json").write_text(json.dumps(generation))
    (root / "config.json").write_text(
        json.dumps(
            {
                "baseline": "baseline",
                "retrieval_questions": "r.json",
                "generation_questions": "g.json",
                "generator": "gemma3:4b",
                "judge": "gemma3:12b",
                "depths": [2, 3],
                "deep_candidates": 5,
                "permutations": 100,
                "systems": [
                    {"name": "baseline"},
                    {"name": "dim-2", "embedding": {"dimensions": 2}},
                    {
                        "name": "control",
                        "retriever": {"shuffle": True, "prepend_intro": False},
                        "generation": False,
                    },
                ],
            }
        )
    )
    args = ["--config", "config.json", "--yes", "--split", "all", "--batch-size", "1"]
    assert runner.main(args, root=root) == 0
    (run,) = (root / "runs").glob("*-nogit")
    meta = json.loads((run / "meta.json").read_text())
    assert meta["status"] == "completed"
    assert meta["questions"]["generation"]["reference_status"] == {"drafted": 2}
    assert (directory / "variants" / "dim-2" / "current.json").is_file()
    assert not list((run / "responses").glob("*.parts"))
    lines = (run / "responses" / "baseline.jsonl").read_text().splitlines()
    by_id = {json.loads(line)["id"]: json.loads(line) for line in lines}
    assert set(by_id) == {"t-01", "t-02", "t-u1"}
    assert by_id["t-01"]["retrieval"] and by_id["t-01"]["generation"]
    assert by_id["t-u1"]["generation"]["scores"]["answered"] is False
    baseline = json.loads((run / "metrics" / "baseline.json").read_text())
    assert baseline["generation"]["primary"]["answer_score"] == 1.0
    assert baseline["generation"]["abstention"]["abstention_rate_unanswerable"] == 1.0
    control = json.loads((run / "metrics" / "control.json").read_text())
    assert control["generation"] is None
    assert "ndcg" in control["comparison"]
    summary = (run / "summary.md").read_text()
    assert "## Retrieval" in summary and "Negative control" in summary
    assert (run / "logs" / "console.log").read_text()
    time.sleep(1)
    assert runner.main(args, root=root) == 0
    latest = max((root / "runs").glob("*-nogit"))
    rerun = json.loads((latest / "metrics" / "baseline.json").read_text())
    assert rerun["generation"]["cache"] == {
        "generations_reused": 2,
        "judgments_reused": 1,
    }
    assert math.isclose(
        rerun["retrieval"]["primary"]["value"],
        baseline["retrieval"]["primary"]["value"],
    )
