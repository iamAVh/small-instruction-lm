"""Tests for the BM25 retriever and the RAG context builder."""

from __future__ import annotations

import pytest

from src.rag.retriever import BM25Retriever, Retrieved, build_context, tokenise

CORPUS = [
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It is 330 "
    "metres tall and was completed in 1889.",
    "Photosynthesis is the process by which green plants convert light energy into "
    "chemical energy, producing glucose and oxygen.",
    "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions, "
    "covering more than 60 million square miles.",
    "Python is a high-level programming language known for its readable syntax and "
    "extensive standard library.",
    "The Great Barrier Reef is the world's largest coral reef system, located off "
    "the coast of Queensland, Australia.",
]


@pytest.fixture(scope="module")
def retriever() -> BM25Retriever:
    return BM25Retriever(CORPUS)


def test_tokenise_lowercases_and_drops_stopwords():
    tokens = tokenise("The Quick Brown Fox and THE dog")
    assert "the" not in tokens
    assert "and" not in tokens
    assert "quick" in tokens and "brown" in tokens


def test_tokenise_handles_empty_and_punctuation():
    assert tokenise("") == []
    assert tokenise("!!! ??? ...") == []
    assert tokenise("well-known e-mail") == ["well", "known", "e", "mail"]


def test_empty_corpus_is_rejected():
    with pytest.raises(ValueError, match="empty corpus"):
        BM25Retriever([])


def test_retriever_indexes_every_document(retriever):
    assert len(retriever) == len(CORPUS)


@pytest.mark.parametrize(
    "query,expected_substring",
    [
        ("How tall is the Eiffel Tower?", "Eiffel"),
        ("What is photosynthesis?", "Photosynthesis"),
        ("Which is the largest ocean?", "Pacific"),
        ("Tell me about the programming language Python", "Python"),
        ("Where is the Great Barrier Reef?", "Barrier Reef"),
    ],
)
def test_retrieval_ranks_the_relevant_passage_first(retriever, query, expected_substring):
    results = retriever.search(query, top_k=1)
    assert results, f"no results for {query!r}"
    assert expected_substring in results[0].text


def test_search_respects_top_k(retriever):
    for k in (1, 2, 3):
        assert len(retriever.search("tower ocean python", top_k=k)) <= k


def test_scores_are_sorted_descending(retriever):
    results = retriever.search("tower in Paris completed 1889", top_k=5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_query_with_no_matching_terms_returns_nothing(retriever):
    assert retriever.search("zzzz qqqq wwww") == []


def test_empty_or_stopword_only_query_returns_nothing(retriever):
    assert retriever.search("") == []
    assert retriever.search("the and of to") == []


def test_results_carry_a_valid_corpus_index(retriever):
    for result in retriever.search("Eiffel Tower Paris", top_k=3):
        assert 0 <= result.index < len(CORPUS)
        assert result.text == CORPUS[result.index]


def test_retrieval_is_deterministic(retriever):
    a = retriever.search("largest ocean on Earth", top_k=3)
    b = retriever.search("largest ocean on Earth", top_k=3)
    assert [(r.index, r.score) for r in a] == [(r.index, r.score) for r in b]


# --- context building -------------------------------------------------------------


def test_build_context_joins_passages():
    retrieved = [Retrieved(0, 1.0, "First passage."), Retrieved(1, 0.5, "Second passage.")]
    context = build_context(retrieved)
    assert "First passage." in context
    assert "Second passage." in context


def test_build_context_respects_the_character_budget():
    retrieved = [Retrieved(i, 1.0, "x" * 500) for i in range(10)]
    context = build_context(retrieved, max_chars=1200)
    assert len(context) <= 1200 + 10


def test_build_context_skips_oversized_passages_rather_than_truncating():
    """A passage cut mid-sentence often loses the fact it was retrieved for."""
    retrieved = [Retrieved(0, 2.0, "y" * 5000), Retrieved(1, 1.0, "short and useful")]
    context = build_context(retrieved, max_chars=1000)
    assert "short and useful" in context
    assert "y" * 5000 not in context


def test_build_context_handles_empty_input():
    assert build_context([]) == ""


def test_build_context_ignores_blank_passages():
    retrieved = [Retrieved(0, 1.0, "   "), Retrieved(1, 0.9, "real content")]
    assert build_context(retrieved).strip() == "real content"


def test_retrieved_context_is_usable_in_a_prompt(retriever):
    """End-to-end shape check: retrieval output slots into the prompt template."""
    from src.data.format import build_prompt

    results = retriever.search("How tall is the Eiffel Tower?", top_k=2)
    prompt = build_prompt("How tall is the Eiffel Tower?", build_context(results))
    assert "### Instruction:" in prompt
    assert "### Input:" in prompt
    assert prompt.endswith("### Response:\n")
    assert "Eiffel" in prompt
