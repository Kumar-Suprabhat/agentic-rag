# Results at a Glance

*A plain-language summary of what this project found. For the full tables, statistics, and
methodology, see [RESULTS_TECHNICAL.md](RESULTS_TECHNICAL.md).*

---

## What was tested

This project builds **five different "search + answer" systems** (RAG pipelines) and puts them
through the same exam: the same library of 72,549 documents, the same 4,271 questions, the same
answer model, scored the same way. The goal isn't to show that RAG works - it's to find out **which
approach actually wins, on which kind of question, and at what cost.**

The five approaches, simplest to most sophisticated:

| | Approach | In one line |
|---|---|---|
| 1 | **Keyword search (BM25)** | Classic word-matching - the baseline. |
| 2 | **Semantic search (Dense)** | Matches *meaning* using AI embeddings, not just words. |
| 3 | **Hybrid** | Combines keyword + semantic search. |
| 4 | **Hybrid + Re-ranker** | Adds a second, pickier AI model to re-order the top results. |
| 5 | **Agentic** | Plans its searches *per question*, reads the results, and combines what it found. |

The agentic pipeline has three selectable modes (same `agentic_corrective` slot):

| Mode | Decision function | Training | How it decides |
|---|---|---|---|
| **`learned_router`** *(recommended)* | LangGraph agent + XGBoost ranker | 2,315 training questions, separate from the test | Searches in several ways, looks inside the publisher or company a question names, follows up on the best documents, and lets a trained model put everything in order. |
| **`heuristic_router`** *(zero-training default)* | Hand-written rules | None | Classifies each question by text features and routes to BM25 or Hybrid+Rerank. |
| **`per_doc`** | LangGraph + grader | None | CRAG-style: grade each retrieved document, rewrite-and-retry once if unsure, abstain if evidence is weak. |

"Agentic" here means **per-query runtime adaptivity** - the pipeline decides what to do for *this*
question instead of running fixed steps. The decision function can be an LLM, a hand-written rule,
or a trained model; all three are agentic in the same sense.

---

## Finding 1 - All five approaches compared on the same questions

![All five pipelines by dataset](figures/a4_all5_by_dataset.png)

- **The agentic pipeline wins every dataset** in its recommended `learned_router` mode: mean
  nDCG@10 = **0.617**, vs the best classic baseline (Hybrid) at **0.564**. That is a **+0.053
  lift** (95% confidence interval +0.047 to +0.059).
- **The lead is statistically clear on four datasets.** On the fifth, NFCorpus, the agent is ahead
  of the re-ranker by only 0.010, which is too little to be sure of.
- **The win comes from combining, not from choosing.** The agent doesn't bet on one search method.
  It collects what several searches found and orders all of it, so it keeps a good result that only
  one of them had.
- **Always using the re-ranker can hurt.** On the two datasets full of names, dates, and exact
  numbers (MultiHop news, T2 finance tables), plain keyword search beats the re-ranker by a wide
  margin (0.743 vs 0.667, and 0.814 vs 0.711). The agent uses the re-ranker as one opinion among
  many, and beats both.
- **Mode trade-off at a glance.** The three agentic modes land at `learned_router` 0.617 /
  `heuristic_router` 0.569 / `per_doc` 0.548. Only the trained mode wins every dataset.
- **Hybrid is the best simple default**: the highest classic average, never the worst on any
  dataset, and it needs no re-ranker.
- **What it costs in time.** On a laptop, the agent needs about 0.7 seconds per question, as long as
  the re-ranker does. Hybrid needs 0.035 seconds, so it is the better choice when speed matters more
  than the best ranking.

![Median retrieval time per question](figures/a3_latency.png)

> **The headline:** no classic technique is universally best. An agent that uses all of them and
> has learned how much to trust each one beats every one of them.

## Finding 2 - What makes the agentic pipeline agentic (and what did and did not help)

The pipeline decides at run time what each question needs. All three ways to make that decision are
in the project, tested on the same questions:

1. **Per-document grading** (`per_doc` mode). Scores the same as Hybrid + Rerank, which it is built
   on (0.548 vs 0.549). It checks the evidence, but it can't find documents the search missed.
2. **Hand-written routing** (`heuristic_router` mode). Mean 0.569: a little above the best classic
   pipeline (0.564), but it doesn't win any single dataset. It hands over one pipeline's list
   unchanged, so it can never beat the pipeline it picked.
3. **Trained merging** (`learned_router` mode, the recommended default). Another **+0.048** on top of
   the hand-written rules, and the only mode that wins every dataset.

All three modes are selectable at runtime via `AGENTIC_MODE`.

## Finding 3 - The learned mode works on questions it has never seen

The agent is only useful if it also works on new questions:

- **Separate questions.** The agent is trained on 2,315 questions and tested on 4,271 others. No
  question, and no set of correct documents, is in both. The code refuses to run a test on questions
  the model was trained on.
- **Whole datasets left out.** When one dataset is kept out of training completely, the agent's score
  on it drops by only 0.018 on average (0.623 to 0.605). It has learned how to weigh searches, not
  what these five datasets look like.
- **Where it still loses.** On finance questions that name no company, the agent only ties with
  keyword search, because there is nothing to look up. And in 68% of its wrong first results on
  finance, it found the *right annual report but the wrong page*.

One limit: the *design* of the agent was chosen with cross-validation that included 1,000 of these
test questions (from MultiHop and T2). The trained model itself has never seen them, and the three
other datasets are completely free of this.

## Finding 4 - A better embedding model gives a big, measurable lift

Using a GPU, the semantic-search step was re-run with three different embedding models on the
**exact same 4,271 questions**, so the only thing that changed was the model.

![Dense retrieval by embedding model](figures/b1_embedding_dense_ndcg.png)

- **Both larger models (bge-m3, bge-large) beat the small default (MiniLM)** - average
  semantic-search quality rose from **0.50 to 0.57**, about a **14% improvement.**
- **bge-large** is best on the science, medical and finance-chat questions.
- **bge-m3** is best on the sets full of numbers and names (finance tables: 0.67 to 0.79).
- **This matters for the agent too.** Everything in Finding 1 uses the small model. On finance-chat
  questions, plain semantic search with bge-large (0.439) even beats the agent with the small model
  (0.406). Giving the agent the larger model is the most promising next step; it was not measured.

> **The headline:** swapping one component - the embedding model - lifted plain semantic search as
> much as adding keyword search to it did (+0.07 vs +0.06).

## Finding 5 - Better search gives more correct answers, where the answer can be checked

One model (Gemma, self-hosted) wrote the answers for all five pipelines: 1,077 questions each, 5,385
answers in total. Every answer was scored.

| Correct answers | Keyword | Semantic | Hybrid | Re-ranker | **Agentic** |
|---|--:|--:|--:|--:|--:|
| News questions (MultiHop) | 41% | 26% | 36% | 29% | **48%** |
| Finance questions (T2) | 62% | 53% | 60% | 55% | **66%** |

- **The agent gives the most correct answers on both datasets that have an answer key.** On finance
  alone, its lead over keyword search is too small to be certain; over both datasets together, it is
  clear.
- **On science, medical and finance-chat questions there is no measurable winner.** They have no
  answer key, so a second AI model (Qwen) compared each answer with the documents that people had
  marked as correct. The agent scored 0.40, Hybrid 0.41 and the re-ranker 0.42: too close to call.
- **No made-up answers where there was no answer.** 177 news questions deliberately can't be answered
  from the library. All five pipelines refused every one of them.

> **The headline:** the agent finds better documents everywhere. That turns into clearly better
> answers when a question depends on names, numbers or several documents.

---

## "Why aren't the scores closer to 100%?"

This is the most common question. Three reasons:

1. **These are research benchmarks, not toy data.** The questions are often phrased very differently
   from the documents that answer them, and there are 72,549 documents to choose from. How hard a
   dataset is matters more than which system you use: every system scores 0.24-0.41 on FiQA and
   NFCorpus, and 0.67-0.84 on T2.

2. **The answer key is incomplete.** People marked the correct documents for each question, but they
   didn't read all 72,549. If a system finds a good document that nobody marked, it counts as wrong.

3. **The score punishes a correct document in the wrong place.** Having the right document in place 5
   instead of 1 earns only 39% of the points, even though a reader would still find it.

---

## What this project demonstrates

- **End-to-end RAG engineering:** ingestion, chunking, dual databases (Postgres + Qdrant), four
  classic retrieval strategies plus an agentic pipeline with three selectable decision functions,
  generation, and a live API, all built from scratch.
- **Honest evaluation:** every pipeline and mode runs on the same 4,271 questions, with confidence
  intervals, and ties are reported as ties. The code refuses to test the agent on a question it was
  trained on.
- **An agent that wins at finding documents** - on every dataset, on questions it was not trained on.
- **Classical ML inside the agentic loop:** the recommended `learned_router` mode is an XGBoost
  ranker over 24 features inside a LangGraph state machine. Agentic does not mean "LLM-only".
- **Practical takeaways:** "combine searches instead of choosing one," "look inside the source that
  the question names," "test on questions the model has never seen," "don't re-rank everything when
  questions are about names and numbers," "hybrid is a safe default."

*All numbers come from the saved results of the runs. See
[RESULTS_TECHNICAL.md](RESULTS_TECHNICAL.md) for every table and the exact commands.*
