# Agentic RAG pipeline

[![CI](https://github.com/Kumar-Suprabhat/agentic-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Kumar-Suprabhat/agentic-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)

AI assistants that answer from documents (retrieval-augmented generation, RAG) are only as good as
the documents they find. This project builds an agent that plans its own search for every question
and tests it against four standard search methods. It ranks best on all five public datasets.

**Jump to:** [Results](#results) · [Quickstart](#quickstart) · [The pipelines](#the-pipelines) · [Datasets](#datasets) · [Further reading](#further-reading) · [Tech stack](#tech-stack)

## Results

![Agentic pipeline wins every dataset](report/figures/a4_all5_by_dataset.png)

**The agentic pipeline wins every dataset** on the full 4,271-query evaluation. Mean nDCG@10
(how well the right documents are ranked, from 0 to 1) = **0.617** vs the best classic baseline
(Hybrid RRF) at **0.564** - a +0.053 lift, statistically significant on four of the five datasets
(NFCorpus is close).

Four classic retrieval pipelines (BM25, dense, hybrid, hybrid + cross-encoder reranker) and one
agentic pipeline run on the same 72,549 documents and 4,271 questions, with the same generator, and
are scored the same way.

**It also gives the most correct answers** where there is an answer key: 48% vs 41% for the best
classic pipeline on multi-hop news, and 66% vs 62% on finance (within the margin of error). On the
other three datasets it is level with the hybrid pipelines.

---

![Dense retrieval by embedding model](report/figures/b1_embedding_dense_ndcg.png)

**The embedding model is a high-leverage upgrade.** Running dense retrieval with three embedders on
the same questions lifted mean nDCG@10 from 0.501 (MiniLM) to 0.569 (bge-large) - a ~14% relative
gain from swapping one component.

---

![Median retrieval time per question](report/figures/a3_latency.png)

![Ranking quality against time for each pipeline](report/figures/a7_quality_and_time.png)

**Expensive is not always better.** The cross-encoder pipelines are ~20x slower than dense search,
and on number-heavy corpora (MultiHop news, T2 finance tables) blanket reranking actually *hurts*
ranking quality. The agentic pipeline takes about as long as the reranker, but uses its scores as
one signal among many.

---

## Quickstart

Prerequisites: Python 3.11+, Docker, about 2 GB of disk for model downloads.

```powershell
# 1. Start Postgres + Qdrant
docker compose up -d postgres qdrant

# 2. Install and configure
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env

# 3. Build the dataset, index it, and train the agentic pipeline
python -m agentic_rag.cli init-db          # create Postgres tables
python -m agentic_rag.cli build-dataset    # download + combine 5 public benchmarks
python -m agentic_rag.cli index            # chunk + embed + store
python -m agentic_rag.cli calibrate        # fit the grading thresholds
python -m agentic_rag.cli train-router     # train the `learned_router` mode

# 4. Run the full evaluation
python -m agentic_rag.cli evaluate         # run all 5 pipelines; prints <run-id>
python -m agentic_rag.cli report <run-id>  # write report/results.md and results.json
python report/figures/make_figures.py      # draw the charts

# 5. (optional) Serve the API + demo UI
python -m agentic_rag.cli serve            # demo at http://localhost:8000, API docs at /docs
```

`evaluate` also writes and scores answers, which needs an LLM (`LLM_BACKEND` in `.env`). Without one,
use `evaluate --retrieval-only`.

## The pipelines

| | Pipeline | What it adds |
|---|---|---|
| P1 | `sparse_bm25` | Lexical keyword matching |
| P2 | `dense` | Semantic (bi-encoder) search |
| P3 | `hybrid_rrf` | Fuses P1 + P2 (Reciprocal Rank Fusion) |
| P4 | `hybrid_reranked` | Cross-encoder re-ranks the top candidates |
| P5 | `agentic_corrective` | Per-query runtime decision over retrieval |

The agentic pipeline (P5) has three modes, chosen with the `AGENTIC_MODE` setting:

- **`learned_router`** *(default once trained)* - a LangGraph state machine that searches by keyword
  and by meaning, looks inside each publisher or company the question names, reads the best documents
  with the cross-encoder, and lets a trained XGBoost ranker merge everything found. Trained on 2,315
  separate questions.
- **`heuristic_router`** *(zero-training default)* - hand-written rules that send each question to
  BM25 or Hybrid+Rerank.
- **`per_doc`** - the classic CRAG shape: grade each retrieved document, rewrite and retry once if
  unsure, abstain if the evidence is weak.

## Datasets

Five public benchmarks, downloaded from Hugging Face at build time. The two largest are sampled down
to 1,500 questions each.

| Dataset | What it tests | Docs / Queries |
|---|---|---|
| [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) | Scientific claim verification | 5.2k / 300 |
| [BEIR NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus) | Medical and nutrition retrieval | 3.6k / 323 |
| [BEIR FiQA-2018](https://huggingface.co/datasets/BeIR/fiqa) | Financial opinion question answering | 57.6k / 648 |
| [MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) | Multi-hop news QA, including unanswerable questions | 609 / 2,556 |
| [T2-RAGBench](https://huggingface.co/datasets/G4KMU/t2-ragbench-splits) | Finance text-and-table numeric QA | 5.5k / 23,088 |

## Further reading

| Doc | For |
|---|---|
| [report/RESULTS_SUMMARY.md](report/RESULTS_SUMMARY.md) | Plain-language results with charts (start here) |
| [report/RESULTS_TECHNICAL.md](report/RESULTS_TECHNICAL.md) | Full tables, statistics, and the four controlled experiments |

## Tech stack

| | |
|---|---|
| **GenAI / RAG** | **Retrieval-Augmented Generation (RAG)** · **AI Agents / Agentic AI** · **Large Language Models (LLMs)** · **Semantic Search** · **Prompt Engineering** · **LLM-as-a-Judge Evaluation** |
| **AI / ML** | **Machine Learning** · **Natural Language Processing (NLP)** · **LangGraph** · **sentence-transformers** · **Hugging Face Transformers** · **PyTorch** · **OpenAI SDK** · **Ollama** · **XGBoost** |
| **Retrieval** | **BM25** · **Dense bi-encoder ANN** · **Reciprocal Rank Fusion (RRF)** · **Cross-encoder reranking** · **Corrective RAG (CRAG)** · **Heuristic query routing** · **Learned (XGBoost) query routing** |
| **Models** | gpt-4o-mini · Gemma 4 E4B · Qwen2.5-14B-Instruct (judge) · flan-t5-base · all-MiniLM-L6-v2 · BAAI/bge-m3 · BAAI/bge-large-en-v1.5 · cross-encoder/ms-marco-MiniLM-L-6-v2 |
| **Databases** | **Vector Database (Qdrant)** · **PostgreSQL 16** · **pgvector** |
| **Backend / APIs** | **Python 3.11+** · **FastAPI** · **REST API** · **Pydantic v2** · **SQLAlchemy 2.0** · **Docker** · **Docker Compose** · **Uvicorn** |
| **DevOps / CI** | **CI/CD** · **GitHub Actions** · **Git** |
| **Evaluation** | **nDCG@10** · **Recall@10** · **MRR@10** · **MAP@10** · **LLM-as-judge** · **Paired-bootstrap significance testing** · **Bonferroni correction** · **Abstention accuracy** |
| **Code quality** | **pytest** · **mypy (static type checking)** · **Ruff** |
