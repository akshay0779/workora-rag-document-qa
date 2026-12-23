# Answering Questions from Documents (RAG) — Workora GenAI Internship (Task 5)

This repository completes **Task 5: Answering Questions from Documents (RAG)** by combining dense semantic retrieval (`sentence-transformers/all-MiniLM-L6-v2`) with an open-weight language model (`Qwen/Qwen2.5-0.5B-Instruct`) to answer Help Desk questions with inline `[KB-XX]` citations and similarity-gated abstention on out-of-scope queries.

## Quick Launch in Google Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/akshay0779/workora-rag-document-qa/blob/main/notebooks/rag_document_qa_colab.ipynb)

Direct Colab URL:
`https://colab.research.google.com/github/akshay0779/workora-rag-document-qa/blob/main/notebooks/rag_document_qa_colab.ipynb`

## Architecture
1. **Chunking (`chunk_articles`)**: Splits Help Desk JSON articles into overlapping chunks with `article_id` and `title` metadata.
2. **Dense Retrieval (`DenseChunkRetriever`)**: Encodes chunks with `all-MiniLM-L6-v2` and filters by cosine similarity threshold (`min_score=0.32`).
3. **Grounded Prompting (`build_rag_prompt`)**: Forces answers to rely exclusively on retrieved context with explicit `[KB-XX]` citations.
4. **Verification (`verify_rag_answer`)**: Checks citation presence, expected numeric/policy facts, and safe abstention across 6 in-scope + 2 out-of-scope test questions (`data/rag_eval_questions.json`).

## Verify Locally
```bash
python src/rag_pipeline.py
python -m unittest discover -s tests -v
```
