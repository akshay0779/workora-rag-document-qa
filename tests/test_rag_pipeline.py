"""Unit tests for chunking, retrieval, grounded prompt formatting, verification, and Colab syntax."""

import ast
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rag_pipeline import (
    ABSTAIN_MESSAGE,
    BM25ChunkRetriever,
    build_rag_prompt,
    chunk_articles,
    verify_rag_answer,
)


class TestRAGPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.articles = json.loads(
            (ROOT / "data" / "help_desk_articles.json").read_text(encoding="utf-8")
        )
        cls.questions = json.loads(
            (ROOT / "data" / "rag_eval_questions.json").read_text(encoding="utf-8")
        )
        cls.chunks = chunk_articles(cls.articles)
        cls.retriever = BM25ChunkRetriever(cls.chunks)

    def test_chunking_and_retrieval(self) -> None:
        self.assertGreaterEqual(len(self.chunks), len(self.articles))
        hits = self.retriever.retrieve("duplicate subscription charge refund", top_k=2)
        self.assertEqual(hits[0][0].article_id, "KB-03")

        oos = self.retriever.retrieve("London customer support phone number", top_k=2, min_score=2.5)
        self.assertEqual(oos, [])

    def test_build_rag_prompt_and_verification(self) -> None:
        hits = self.retriever.retrieve("API requests per minute HTTP 429", top_k=2)
        sys_p, user_p = build_rag_prompt("How many API requests per minute?", hits)
        self.assertIn("[KB-06]", user_p)
        self.assertIn("Cite every used article", sys_p)

        ok = verify_rag_answer(
            "Each workspace is limited to 120 API requests per minute [KB-06].",
            expected_citations=["KB-06"],
            expected_facts=["120"],
            should_abstain=False,
        )
        self.assertTrue(ok["passed"])

        abstain_ok = verify_rag_answer(
            ABSTAIN_MESSAGE,
            expected_citations=[],
            expected_facts=[],
            should_abstain=True,
        )
        self.assertTrue(abstain_ok["passed"])

    def test_colab_notebook_syntax(self) -> None:
        nb = json.loads(
            (ROOT / "notebooks" / "rag_document_qa_colab.ipynb").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for idx, cell in enumerate(code_cells):
            lines = [
                ln
                for ln in "".join(cell["source"]).splitlines()
                if not ln.lstrip().startswith("!")
            ]
            ast.parse("\n".join(lines), filename=f"cell_{idx}")


if __name__ == "__main__":
    unittest.main()
