"""Modular RAG pipeline: chunking, retrieval, grounded prompt assembly, and verification."""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


ABSTAIN_MESSAGE = "I don't have information about that in the provided help center articles."

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "how", "i", "in", "is", "it", "many", "my", "of", "on", "or",
    "per", "the", "this", "to", "what", "when", "with", "your",
}


@dataclass
class DocumentChunk:
    article_id: str
    title: str
    chunk_id: str
    text: str


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with basic stopword removal."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def chunk_articles(
    articles: list[dict[str, str]], max_words: int = 80, overlap: int = 15
) -> list[DocumentChunk]:
    """Split help desk articles into overlapping word-window chunks."""
    chunks: list[DocumentChunk] = []
    step = max(max_words - overlap, 1)
    for art in articles:
        full_text = f"{art['title']}. {art['content']}"
        words = full_text.split()
        if len(words) <= max_words:
            chunks.append(
                DocumentChunk(
                    article_id=art["id"],
                    title=art["title"],
                    chunk_id=f"{art['id']}-c0",
                    text=full_text,
                )
            )
            continue
        for idx, start in enumerate(range(0, len(words), step)):
            segment = " ".join(words[start : start + max_words])
            chunks.append(
                DocumentChunk(
                    article_id=art["id"],
                    title=art["title"],
                    chunk_id=f"{art['id']}-c{idx}",
                    text=segment,
                )
            )
            if start + max_words >= len(words):
                break
    return chunks


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two dense vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


class BM25ChunkRetriever:
    """Pure-Python BM25 retriever over document chunks (offline/test baseline)."""

    def __init__(self, chunks: list[DocumentChunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        self.df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            self.df.update(set(toks))
        self.n_docs = len(chunks)
        self.avg_dl = sum(len(t) for t in self.doc_tokens) / max(self.n_docs, 1)

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def retrieve(
        self, query: str, top_k: int = 3, min_score: float = 0.5
    ) -> list[tuple[DocumentChunk, float]]:
        q_toks = tokenize(query)
        scored: list[tuple[DocumentChunk, float]] = []
        for chunk, d_toks in zip(self.chunks, self.doc_tokens):
            tf_map = Counter(d_toks)
            dl = len(d_toks)
            score = 0.0
            for term in q_toks:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(self.avg_dl, 1e-9))
                score += self._idf(term) * (tf * (self.k1 + 1.0)) / denom
            if score >= min_score:
                scored.append((chunk, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


class DenseChunkRetriever:
    """Embedding-based retriever using cosine similarity and a relevance threshold."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embed_fn: Callable[[list[str]], list[list[float]]],
    ):
        self.chunks = chunks
        self.embed_fn = embed_fn
        self.vectors = self.embed_fn([c.text for c in chunks])

    def retrieve(
        self, query: str, top_k: int = 3, min_score: float = 0.30
    ) -> list[tuple[DocumentChunk, float]]:
        q_vec = self.embed_fn([query])[0]
        scored = [
            (chunk, cosine_similarity(q_vec, vec))
            for chunk, vec in zip(self.chunks, self.vectors)
        ]
        filtered = [item for item in scored if item[1] >= min_score]
        filtered.sort(key=lambda item: item[1], reverse=True)
        return filtered[:top_k]


def build_rag_prompt(
    question: str, retrieved: list[tuple[DocumentChunk, float]]
) -> tuple[str, str]:
    """Construct grounded system and user prompts requiring inline [KB-XX] citations."""
    system_prompt = (
        "You are a grounded help-desk assistant. Answer the question using ONLY the "
        "retrieved context snippets below. Cite every used article using its bracketed ID "
        "(for example, [KB-03]). If the context does not contain the answer, respond with: "
        f'"{ABSTAIN_MESSAGE}"'
    )
    if not retrieved:
        context_block = "(No relevant help center articles retrieved.)"
    else:
        lines = [
            f"[{chunk.article_id}] {chunk.title}: {chunk.text}"
            for chunk, _ in retrieved
        ]
        context_block = "\n\n".join(lines)

    user_prompt = f"Context:\n{context_block}\n\nQuestion: {question}\nAnswer:"
    return system_prompt, user_prompt


def verify_rag_answer(
    answer: str,
    expected_citations: list[str],
    expected_facts: list[str],
    should_abstain: bool,
) -> dict[str, bool]:
    """Verify citation presence, factual grounding, or out-of-scope abstention."""
    low = answer.lower()
    abstain_cues = (
        "don't have information",
        "do not have information",
        "not mentioned",
        "not provided",
        "cannot answer",
        "no relevant",
    )

    if should_abstain:
        abstained = any(cue in low for cue in abstain_cues)
        return {
            "citation_ok": True,
            "facts_ok": True,
            "abstention_ok": abstained,
            "passed": abstained,
        }

    citation_ok = all(f"[{cid}]" in answer or cid in answer for cid in expected_citations)
    facts_ok = all(fact.lower() in low for fact in expected_facts)
    return {
        "citation_ok": citation_ok,
        "facts_ok": facts_ok,
        "abstention_ok": True,
        "passed": citation_ok and facts_ok,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    articles = json.loads((root / "data" / "help_desk_articles.json").read_text(encoding="utf-8"))
    questions = json.loads((root / "data" / "rag_eval_questions.json").read_text(encoding="utf-8"))

    chunks = chunk_articles(articles)
    retriever = BM25ChunkRetriever(chunks)
    print(f"Indexed {len(chunks)} chunks from {len(articles)} articles.")

    for q in questions:
        hits = retriever.retrieve(q["question"], top_k=2, min_score=1.2)
        hit_ids = [(c.article_id, round(s, 2)) for c, s in hits]
        print(f"{q['qid']}: abstain={q['should_abstain']} | retrieved={hit_ids}")


if __name__ == "__main__":
    main()
