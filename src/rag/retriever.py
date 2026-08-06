"""A minimal BM25 retriever, implemented directly rather than pulled in.

BM25 is ~60 lines and has no dependencies; adding `rank_bm25` or a vector database to
this project would be more setup than substance. Lexical retrieval is also the right
tool here: Dolly questions share a lot of surface vocabulary with their source
passages ("when was the Eiffel Tower completed" -> a passage containing "Eiffel Tower"
and "completed"), which is precisely the case where BM25 is competitive with dense
retrieval at a fraction of the cost.

The limitation is the usual one: no synonym or paraphrase matching. A question asking
about "the French capital" will not retrieve a passage that only says "Paris".
Embedding-based retrieval is the fix, and is noted as future work.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Dropped before indexing: they appear in nearly every document, so they carry almost
# no discriminative signal while inflating scores for long documents.
STOPWORDS = frozenset(
    """a an and are as at be by for from has have in is it its of on or that the to
    was were will with what when where which who whom why how this these those they
    their there here about into over under then than""".split()
)


def tokenise(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in STOPWORDS]


@dataclass
class Retrieved:
    index: int
    score: float
    text: str


class BM25Retriever:
    """Okapi BM25 over an in-memory corpus.

    ``k1`` controls term-frequency saturation (how quickly repeated terms stop adding
    score) and ``b`` controls length normalisation. The 1.5 / 0.75 defaults are the
    standard ones and were not tuned here -- there is no labelled retrieval set to
    tune them against, and claiming tuned values without that would be dishonest.
    """

    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        if not corpus:
            raise ValueError("cannot build a retriever over an empty corpus")
        self.corpus = corpus
        self.k1 = k1
        self.b = b

        self.doc_tokens = [tokenise(doc) for doc in corpus]
        self.doc_lengths = [len(t) for t in self.doc_tokens]
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths)

        self.term_freqs: list[Counter] = [Counter(t) for t in self.doc_tokens]

        # Inverted index: term -> list of (doc_index, term_frequency). Scoring only
        # touches documents that share a term with the query, which keeps a query over
        # thousands of passages well under a millisecond.
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for doc_index, freqs in enumerate(self.term_freqs):
            for term, freq in freqs.items():
                self.postings.setdefault(term, []).append((doc_index, freq))

        n_docs = len(corpus)
        self.idf: dict[str, float] = {}
        for term, posting in self.postings.items():
            doc_freq = len(posting)
            # BM25 probabilistic IDF with the standard +1 guard, which keeps the value
            # positive for terms appearing in more than half the corpus.
            self.idf[term] = math.log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))

    def __len__(self) -> int:
        return len(self.corpus)

    def search(self, query: str, top_k: int = 3) -> list[Retrieved]:
        query_terms = tokenise(query)
        if not query_terms:
            return []

        scores: dict[int, float] = {}
        for term in query_terms:
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = self.idf[term]
            for doc_index, freq in posting:
                length_norm = 1 - self.b + self.b * (
                    self.doc_lengths[doc_index] / self.avg_doc_length
                )
                numerator = freq * (self.k1 + 1)
                denominator = freq + self.k1 * length_norm
                scores[doc_index] = scores.get(doc_index, 0.0) + idf * (
                    numerator / denominator
                )

        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        return [Retrieved(index=i, score=s, text=self.corpus[i]) for i, s in ranked]


def build_context(
    retrieved: list[Retrieved], max_chars: int = 1200, separator: str = "\n\n"
) -> str:
    """Concatenate retrieved passages into a single context block.

    Capped by character count because the prompt still has to fit the model's context
    window alongside the instruction and the response. Passages are added in rank
    order and a passage that would overflow the budget is skipped rather than cut
    mid-sentence -- a truncated passage often loses the very fact it was retrieved for.
    """
    parts: list[str] = []
    used = 0
    for item in retrieved:
        text = item.text.strip()
        if not text:
            continue
        if used + len(text) > max_chars:
            continue
        parts.append(text)
        used += len(text) + len(separator)
    return separator.join(parts)
