"""Hybrid BM25 + TF-IDF cosine retrieval & grounded answer synthesis."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "did", "do",
    "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into",
    "is", "it", "its", "may", "might", "no", "not", "of", "on", "or", "our",
    "should", "so", "such", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "us", "was", "we", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_+#.-]*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def tokenize(text: str) -> list[str]:
    """Tokenize text into normalized lowercase terms without stopwords."""
    raw = _TOKEN_RE.findall(text.lower())
    return [tok.strip(".,-") for tok in raw if len(tok.strip(".,-")) > 1 and tok not in STOPWORDS]


@dataclass(frozen=True)
class IndexedChunk:
    chunk_id: int
    document_id: int
    document_title: str
    chunk_index: int
    content: str


@dataclass(frozen=True)
class RetrievalHit:
    chunk_id: int
    document_id: int
    document_title: str
    chunk_index: int
    content: str
    score: float
    matched_terms: list[str]


class HybridRetriever:
    """Combines BM25 lexical scoring with TF-IDF cosine similarity."""

    def __init__(self, chunks: list[IndexedChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(c.content) for c in chunks]
        self.doc_tf = [Counter(tokens) for tokens in self.doc_tokens]
        self.doc_len = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0

        df: Counter[str] = Counter()
        for tf in self.doc_tf:
            df.update(tf.keys())
        self.df = df
        self.n_docs = len(chunks)

        # Precompute TF-IDF norms for cosine similarity.
        self.tfidf_vecs: list[dict[str, float]] = []
        self.tfidf_norms: list[float] = []
        for tf in self.doc_tf:
            vec: dict[str, float] = {}
            for term, count in tf.items():
                idf = math.log((1 + self.n_docs) / (1 + self.df[term])) + 1.0
                vec[term] = (1.0 + math.log(count)) * idf
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.tfidf_vecs.append(vec)
            self.tfidf_norms.append(norm)

    def search(self, query: str, top_k: int = 4, min_score: float = 0.08) -> list[RetrievalHit]:
        """Rank indexed chunks against the query using normalized hybrid scoring."""
        q_tokens = tokenize(query)
        if not q_tokens or self.n_docs == 0:
            return []

        q_counts = Counter(q_tokens)
        q_vec: dict[str, float] = {}
        for term, count in q_counts.items():
            idf = math.log((1 + self.n_docs) / (1 + self.df.get(term, 0))) + 1.0
            q_vec[term] = (1.0 + math.log(count)) * idf
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        raw_bm25: list[float] = []
        raw_cos: list[float] = []
        matched_per_doc: list[list[str]] = []

        for idx in range(self.n_docs):
            tf = self.doc_tf[idx]
            dl = self.doc_len[idx]
            bm25 = 0.0
            matched: list[str] = []

            for term in q_counts:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                matched.append(term)
                doc_freq = self.df.get(term, 0)
                bm25_idf = math.log(1.0 + (self.n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / (self.avgdl or 1.0)))
                bm25 += bm25_idf * ((freq * (self.k1 + 1.0)) / (denom or 1.0))

            dot = sum(q_vec[t] * self.tfidf_vecs[idx].get(t, 0.0) for t in q_vec)
            cos = dot / (q_norm * self.tfidf_norms[idx])

            raw_bm25.append(bm25)
            raw_cos.append(cos)
            matched_per_doc.append(sorted(set(matched)))

        max_bm25 = max(raw_bm25) or 1.0
        scored_hits: list[RetrievalHit] = []
        for idx, chunk in enumerate(self.chunks):
            if not matched_per_doc[idx]:
                continue
            norm_bm25 = raw_bm25[idx] / max_bm25
            coverage = len(matched_per_doc[idx]) / len(q_counts)
            hybrid = 0.5 * raw_cos[idx] + 0.35 * norm_bm25 + 0.15 * coverage
            if hybrid < min_score:
                continue
            scored_hits.append(
                RetrievalHit(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_title=chunk.document_title,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    score=round(min(hybrid, 1.0), 4),
                    matched_terms=matched_per_doc[idx],
                )
            )

        scored_hits.sort(key=lambda h: h.score, reverse=True)
        return scored_hits[:top_k]


def synthesize_grounded_answer(query: str, hits: list[RetrievalHit]) -> tuple[str, float]:
    """Build a strictly cited, hallucination-resistant answer from retrieved hits."""
    if not hits:
        return (
            "I could not find grounded evidence in your indexed documents to answer that question. "
            "Try indexing relevant documentation or rephrasing your query.",
            0.0,
        )

    q_terms = set(tokenize(query))
    matched_sentences: list[tuple[float, str, RetrievalHit]] = []
    fallback_sentences: list[tuple[float, str, RetrievalHit]] = []

    for hit in hits:
        sentences = [s.strip() for s in _SENTENCE_RE.split(hit.content) if len(s.strip()) > 12]
        if not sentences:
            sentences = [hit.content]
        for sentence in sentences:
            s_terms = set(tokenize(sentence))
            overlap = len(q_terms & s_terms)
            sent_score = hit.score + (overlap / max(1, len(q_terms)))
            if overlap > 0:
                matched_sentences.append((sent_score, sentence, hit))
            else:
                fallback_sentences.append((sent_score, sentence, hit))

    ranked_sentences = matched_sentences if matched_sentences else fallback_sentences
    ranked_sentences.sort(key=lambda item: item[0], reverse=True)
    chosen: list[str] = []
    seen_text: set[str] = set()
    for _, sentence, hit in ranked_sentences:
        norm = sentence.lower()
        if norm in seen_text:
            continue
        seen_text.add(norm)
        chosen.append(f"{sentence} [{hit.document_title} #{hit.chunk_index + 1}]")
        if len(chosen) == 3:
            break

    confidence = round(min(0.99, sum(h.score for h in hits[:2]) / min(2, len(hits))), 2)
    return " ".join(chosen), confidence
