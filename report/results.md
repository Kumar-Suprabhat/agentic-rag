# Evaluation report: `run-20261224T181741-585b7a61`

## Mean nDCG@10 over the datasets, each with the same weight

| strategy | mean_ndcg |
|---|---|
| agentic_corrective | 0.617 |
| hybrid_rrf | 0.564 |
| hybrid_reranked | 0.549 |
| sparse_bm25 | 0.544 |
| dense | 0.501 |


## Retrieval metrics at 10 documents, per (dataset, strategy)

Questions without any relevant document (the unanswerable ones) are left out.

| dataset | strategy | ndcg_at_k | recall_at_k | mrr_at_k | map_at_k | num_queries |
|---|---|---|---|---|---|---|
| fiqa | agentic_corrective | 0.406 | 0.485 | 0.478 | 0.325 | 648 |
| fiqa | dense | 0.372 | 0.445 | 0.450 | 0.295 | 648 |
| fiqa | hybrid_reranked | 0.368 | 0.437 | 0.443 | 0.295 | 648 |
| fiqa | hybrid_rrf | 0.350 | 0.430 | 0.422 | 0.272 | 648 |
| fiqa | sparse_bm25 | 0.237 | 0.293 | 0.296 | 0.180 | 648 |
| multihop_rag | agentic_corrective | 0.797 | 0.879 | 0.868 | 0.702 | 1323 |
| multihop_rag | dense | 0.581 | 0.692 | 0.675 | 0.461 | 1323 |
| multihop_rag | hybrid_reranked | 0.667 | 0.767 | 0.794 | 0.537 | 1323 |
| multihop_rag | hybrid_rrf | 0.707 | 0.808 | 0.800 | 0.591 | 1323 |
| multihop_rag | sparse_bm25 | 0.743 | 0.838 | 0.822 | 0.637 | 1323 |
| nfcorpus | agentic_corrective | 0.316 | 0.160 | 0.499 | 0.227 | 323 |
| nfcorpus | dense | 0.249 | 0.122 | 0.431 | 0.172 | 323 |
| nfcorpus | hybrid_reranked | 0.306 | 0.153 | 0.512 | 0.215 | 323 |
| nfcorpus | hybrid_rrf | 0.279 | 0.140 | 0.480 | 0.195 | 323 |
| nfcorpus | sparse_bm25 | 0.268 | 0.140 | 0.454 | 0.184 | 323 |
| scifact | agentic_corrective | 0.723 | 0.837 | 0.694 | 0.682 | 300 |
| scifact | dense | 0.633 | 0.784 | 0.592 | 0.580 | 300 |
| scifact | hybrid_reranked | 0.692 | 0.819 | 0.662 | 0.647 | 300 |
| scifact | hybrid_rrf | 0.692 | 0.821 | 0.659 | 0.646 | 300 |
| scifact | sparse_bm25 | 0.659 | 0.779 | 0.627 | 0.615 | 300 |
| t2_ragbench | agentic_corrective | 0.842 | 0.975 | 0.799 | 0.799 | 1500 |
| t2_ragbench | dense | 0.670 | 0.888 | 0.601 | 0.601 | 1500 |
| t2_ragbench | hybrid_reranked | 0.711 | 0.931 | 0.641 | 0.641 | 1500 |
| t2_ragbench | hybrid_rrf | 0.791 | 0.963 | 0.735 | 0.735 | 1500 |
| t2_ragbench | sparse_bm25 | 0.814 | 0.963 | 0.765 | 0.765 | 1500 |


## Agentic pipeline minus each baseline, nDCG@10

Paired bootstrap over questions, 95% confidence interval. `p_corrected` is the Bonferroni correction for all comparisons in the table.

| dataset | baseline | n | mean_difference | ci_low | ci_high | p_value | p_corrected |
|---|---|---|---|---|---|---|---|
| fiqa | sparse_bm25 | 648 | 0.169 | 0.150 | 0.188 | 0.000 | 0.005 |
| fiqa | dense | 648 | 0.033 | 0.020 | 0.047 | 0.000 | 0.005 |
| fiqa | hybrid_rrf | 648 | 0.056 | 0.043 | 0.069 | 0.000 | 0.005 |
| fiqa | hybrid_reranked | 648 | 0.038 | 0.027 | 0.048 | 0.000 | 0.005 |
| multihop_rag | sparse_bm25 | 1323 | 0.055 | 0.047 | 0.063 | 0.000 | 0.005 |
| multihop_rag | dense | 1323 | 0.216 | 0.203 | 0.230 | 0.000 | 0.005 |
| multihop_rag | hybrid_rrf | 1323 | 0.090 | 0.081 | 0.099 | 0.000 | 0.005 |
| multihop_rag | hybrid_reranked | 1323 | 0.131 | 0.121 | 0.141 | 0.000 | 0.005 |
| nfcorpus | sparse_bm25 | 323 | 0.048 | 0.035 | 0.062 | 0.000 | 0.005 |
| nfcorpus | dense | 323 | 0.067 | 0.049 | 0.086 | 0.000 | 0.005 |
| nfcorpus | hybrid_rrf | 323 | 0.037 | 0.026 | 0.049 | 0.000 | 0.005 |
| nfcorpus | hybrid_reranked | 323 | 0.010 | 0.002 | 0.019 | 0.014 | 0.341 |
| scifact | sparse_bm25 | 300 | 0.065 | 0.042 | 0.089 | 0.000 | 0.005 |
| scifact | dense | 300 | 0.090 | 0.063 | 0.119 | 0.000 | 0.005 |
| scifact | hybrid_rrf | 300 | 0.031 | 0.014 | 0.049 | 0.000 | 0.010 |
| scifact | hybrid_reranked | 300 | 0.031 | 0.012 | 0.050 | 0.001 | 0.024 |
| t2_ragbench | sparse_bm25 | 1500 | 0.028 | 0.019 | 0.038 | 0.000 | 0.005 |
| t2_ragbench | dense | 1500 | 0.172 | 0.157 | 0.187 | 0.000 | 0.005 |
| t2_ragbench | hybrid_rrf | 1500 | 0.051 | 0.041 | 0.061 | 0.000 | 0.005 |
| t2_ragbench | hybrid_reranked | 1500 | 0.131 | 0.118 | 0.144 | 0.000 | 0.005 |
| mean of datasets | sparse_bm25 | 4094 | 0.073 | 0.066 | 0.080 | 0.000 | 0.005 |
| mean of datasets | dense | 4094 | 0.116 | 0.108 | 0.124 | 0.000 | 0.005 |
| mean of datasets | hybrid_rrf | 4094 | 0.053 | 0.047 | 0.059 | 0.000 | 0.005 |
| mean of datasets | hybrid_reranked | 4094 | 0.068 | 0.063 | 0.074 | 0.000 | 0.005 |


## Written answers, per (dataset, strategy)

`correct`: share of answerable questions with the gold answer. `judge_score`: where no gold answer exists, a second model compares the answer with the documents that people marked as relevant (0, 0.5 or 1; a refusal counts as 0).

| dataset | strategy | written | answerable | correct | wrongly_refused | unanswerable | correctly_refused | judged | judge_score |
|---|---|---|---|---|---|---|---|---|---|
| fiqa | agentic_corrective | 100 | 0 | - | - | 0 | - | 100 | 0.545 |
| fiqa | dense | 100 | 0 | - | - | 0 | - | 100 | 0.475 |
| fiqa | hybrid_reranked | 100 | 0 | - | - | 0 | - | 100 | 0.535 |
| fiqa | hybrid_rrf | 100 | 0 | - | - | 0 | - | 100 | 0.495 |
| fiqa | sparse_bm25 | 100 | 0 | - | - | 0 | - | 100 | 0.400 |
| multihop_rag | agentic_corrective | 477 | 300 | 0.480 | 0.413 | 177 | 1.000 | 0 | - |
| multihop_rag | dense | 477 | 300 | 0.263 | 0.633 | 177 | 1.000 | 0 | - |
| multihop_rag | hybrid_reranked | 477 | 300 | 0.293 | 0.620 | 177 | 1.000 | 0 | - |
| multihop_rag | hybrid_rrf | 477 | 300 | 0.360 | 0.523 | 177 | 1.000 | 0 | - |
| multihop_rag | sparse_bm25 | 477 | 300 | 0.407 | 0.490 | 177 | 1.000 | 0 | - |
| nfcorpus | agentic_corrective | 100 | 0 | - | - | 0 | - | 100 | 0.250 |
| nfcorpus | dense | 100 | 0 | - | - | 0 | - | 100 | 0.225 |
| nfcorpus | hybrid_reranked | 100 | 0 | - | - | 0 | - | 100 | 0.270 |
| nfcorpus | hybrid_rrf | 100 | 0 | - | - | 0 | - | 100 | 0.255 |
| nfcorpus | sparse_bm25 | 100 | 0 | - | - | 0 | - | 100 | 0.255 |
| scifact | agentic_corrective | 100 | 0 | - | - | 0 | - | 100 | 0.410 |
| scifact | dense | 100 | 0 | - | - | 0 | - | 100 | 0.430 |
| scifact | hybrid_reranked | 100 | 0 | - | - | 0 | - | 100 | 0.465 |
| scifact | hybrid_rrf | 100 | 0 | - | - | 0 | - | 100 | 0.470 |
| scifact | sparse_bm25 | 100 | 0 | - | - | 0 | - | 100 | 0.395 |
| t2_ragbench | agentic_corrective | 300 | 300 | 0.657 | 0.150 | 0 | - | 0 | - |
| t2_ragbench | dense | 300 | 300 | 0.527 | 0.310 | 0 | - | 0 | - |
| t2_ragbench | hybrid_reranked | 300 | 300 | 0.553 | 0.260 | 0 | - | 0 | - |
| t2_ragbench | hybrid_rrf | 300 | 300 | 0.600 | 0.193 | 0 | - | 0 | - |
| t2_ragbench | sparse_bm25 | 300 | 300 | 0.623 | 0.203 | 0 | - | 0 | - |


## Agentic pipeline minus each baseline, correct answers

| dataset | baseline | n | mean_difference | ci_low | ci_high | p_value | p_corrected |
|---|---|---|---|---|---|---|---|
| multihop_rag | sparse_bm25 | 477 | 0.046 | 0.015 | 0.078 | 0.004 | 0.046 |
| multihop_rag | dense | 477 | 0.136 | 0.101 | 0.174 | 0.000 | 0.002 |
| multihop_rag | hybrid_rrf | 477 | 0.075 | 0.044 | 0.109 | 0.000 | 0.002 |
| multihop_rag | hybrid_reranked | 477 | 0.117 | 0.080 | 0.155 | 0.000 | 0.002 |
| t2_ragbench | sparse_bm25 | 300 | 0.033 | -0.007 | 0.073 | 0.133 | 1.000 |
| t2_ragbench | dense | 300 | 0.130 | 0.073 | 0.183 | 0.000 | 0.002 |
| t2_ragbench | hybrid_rrf | 300 | 0.057 | 0.013 | 0.100 | 0.012 | 0.146 |
| t2_ragbench | hybrid_reranked | 300 | 0.103 | 0.053 | 0.153 | 0.000 | 0.002 |
| mean of datasets | sparse_bm25 | 777 | 0.040 | 0.014 | 0.065 | 0.002 | 0.022 |
| mean of datasets | dense | 777 | 0.133 | 0.101 | 0.166 | 0.000 | 0.002 |
| mean of datasets | hybrid_rrf | 777 | 0.066 | 0.039 | 0.093 | 0.000 | 0.002 |
| mean of datasets | hybrid_reranked | 777 | 0.110 | 0.080 | 0.142 | 0.000 | 0.002 |


## Agentic pipeline minus each baseline, judge score

| dataset | baseline | n | mean_difference | ci_low | ci_high | p_value | p_corrected |
|---|---|---|---|---|---|---|---|
| fiqa | sparse_bm25 | 100 | 0.145 | 0.085 | 0.210 | 0.000 | 0.003 |
| fiqa | dense | 100 | 0.070 | 0.010 | 0.130 | 0.024 | 0.381 |
| fiqa | hybrid_rrf | 100 | 0.050 | -0.005 | 0.105 | 0.086 | 1.000 |
| fiqa | hybrid_reranked | 100 | 0.010 | -0.030 | 0.055 | 0.728 | 1.000 |
| nfcorpus | sparse_bm25 | 100 | -0.005 | -0.055 | 0.045 | 0.922 | 1.000 |
| nfcorpus | dense | 100 | 0.025 | -0.010 | 0.060 | 0.198 | 1.000 |
| nfcorpus | hybrid_rrf | 100 | -0.005 | -0.050 | 0.045 | 0.894 | 1.000 |
| nfcorpus | hybrid_reranked | 100 | -0.020 | -0.060 | 0.020 | 0.406 | 1.000 |
| scifact | sparse_bm25 | 100 | 0.015 | -0.040 | 0.070 | 0.644 | 1.000 |
| scifact | dense | 100 | -0.020 | -0.075 | 0.035 | 0.550 | 1.000 |
| scifact | hybrid_rrf | 100 | -0.060 | -0.115 | -0.010 | 0.024 | 0.384 |
| scifact | hybrid_reranked | 100 | -0.055 | -0.115 | 0.005 | 0.082 | 1.000 |
| mean of datasets | sparse_bm25 | 300 | 0.052 | 0.020 | 0.085 | 0.002 | 0.035 |
| mean of datasets | dense | 300 | 0.025 | -0.003 | 0.055 | 0.098 | 1.000 |
| mean of datasets | hybrid_rrf | 300 | -0.005 | -0.035 | 0.025 | 0.771 | 1.000 |
| mean of datasets | hybrid_reranked | 300 | -0.022 | -0.050 | 0.007 | 0.143 | 1.000 |


## Cost of the answers

| dataset | strategy | mean_generation_latency_s | prompt_tokens | completion_tokens | writer_cost_usd | judge_cost_usd |
|---|---|---|---|---|---|---|
| fiqa | agentic_corrective | 1.562 | 84982 | 4517 | 0.000 | 0.000 |
| fiqa | dense | 1.255 | 77058 | 4659 | 0.000 | 0.000 |
| fiqa | hybrid_reranked | 1.234 | 84469 | 4715 | 0.000 | 0.000 |
| fiqa | hybrid_rrf | 1.775 | 85641 | 4455 | 0.000 | 0.000 |
| fiqa | sparse_bm25 | 0.905 | 88625 | 3738 | 0.000 | 0.000 |
| multihop_rag | agentic_corrective | 1.998 | 721051 | 23756 | 0.000 | 0.000 |
| multihop_rag | dense | 1.519 | 645868 | 21720 | 0.000 | 0.000 |
| multihop_rag | hybrid_reranked | 1.404 | 686840 | 22954 | 0.000 | 0.000 |
| multihop_rag | hybrid_rrf | 1.590 | 730285 | 22914 | 0.000 | 0.000 |
| multihop_rag | sparse_bm25 | 1.363 | 736275 | 22757 | 0.000 | 0.000 |
| nfcorpus | agentic_corrective | 1.916 | 92594 | 5025 | 0.000 | 0.000 |
| nfcorpus | dense | 1.112 | 84235 | 4393 | 0.000 | 0.000 |
| nfcorpus | hybrid_reranked | 1.314 | 92668 | 5266 | 0.000 | 0.000 |
| nfcorpus | hybrid_rrf | 1.337 | 88611 | 4730 | 0.000 | 0.000 |
| nfcorpus | sparse_bm25 | 0.957 | 84845 | 4698 | 0.000 | 0.000 |
| scifact | agentic_corrective | 1.304 | 99424 | 3440 | 0.000 | 0.000 |
| scifact | dense | 1.186 | 94005 | 3350 | 0.000 | 0.000 |
| scifact | hybrid_reranked | 1.240 | 100641 | 3374 | 0.000 | 0.000 |
| scifact | hybrid_rrf | 0.877 | 98340 | 3369 | 0.000 | 0.000 |
| scifact | sparse_bm25 | 0.773 | 98515 | 3431 | 0.000 | 0.000 |
| t2_ragbench | agentic_corrective | 2.268 | 397631 | 12694 | 0.000 | 0.000 |
| t2_ragbench | dense | 1.940 | 391382 | 10750 | 0.000 | 0.000 |
| t2_ragbench | hybrid_reranked | 1.930 | 402114 | 11766 | 0.000 | 0.000 |
| t2_ragbench | hybrid_rrf | 2.199 | 397397 | 12565 | 0.000 | 0.000 |
| t2_ragbench | sparse_bm25 | 1.328 | 397394 | 11917 | 0.000 | 0.000 |


## The agentic pipeline's modes, nDCG@10

- learned_router: `run-20261224T181741-585b7a61`
- heuristic_router: `run-20261224T194631-ae770ee4`
- per_doc: `run-20261224T195052-7cf8a869`

| dataset | learned_router | heuristic_router | per_doc |
|---|---|---|---|
| fiqa | 0.406 | 0.357 | 0.368 |
| multihop_rag | 0.797 | 0.685 | 0.665 |
| nfcorpus | 0.316 | 0.305 | 0.304 |
| scifact | 0.723 | 0.687 | 0.689 |
| t2_ragbench | 0.842 | 0.813 | 0.711 |
| mean of datasets | 0.617 | 0.569 | 0.548 |


First mode minus each other mode:

| dataset | baseline | n | mean_difference | ci_low | ci_high | p_value | p_corrected |
|---|---|---|---|---|---|---|---|
| fiqa | heuristic_router | 648 | 0.049 | 0.037 | 0.060 | 0.000 | 0.002 |
| fiqa | per_doc | 648 | 0.038 | 0.026 | 0.049 | 0.000 | 0.002 |
| multihop_rag | heuristic_router | 1323 | 0.113 | 0.103 | 0.122 | 0.000 | 0.002 |
| multihop_rag | per_doc | 1323 | 0.132 | 0.122 | 0.143 | 0.000 | 0.002 |
| nfcorpus | heuristic_router | 323 | 0.011 | 0.003 | 0.019 | 0.011 | 0.137 |
| nfcorpus | per_doc | 323 | 0.012 | 0.004 | 0.020 | 0.006 | 0.077 |
| scifact | heuristic_router | 300 | 0.037 | 0.017 | 0.056 | 0.000 | 0.002 |
| scifact | per_doc | 300 | 0.035 | 0.015 | 0.056 | 0.001 | 0.007 |
| t2_ragbench | heuristic_router | 1500 | 0.029 | 0.019 | 0.039 | 0.000 | 0.002 |
| t2_ragbench | per_doc | 1500 | 0.131 | 0.118 | 0.144 | 0.000 | 0.002 |
| mean of datasets | heuristic_router | 4094 | 0.048 | 0.042 | 0.053 | 0.000 | 0.002 |
| mean of datasets | per_doc | 4094 | 0.069 | 0.064 | 0.076 | 0.000 | 0.002 |


## Retrieval time per question (`run-20261224T234134-4f01db15`)

| strategy | questions | median_s | mean_s | p95_s |
|---|---|---|---|---|
| sparse_bm25 | 251 | 0.001 | 0.001 | 0.001 |
| dense | 251 | 0.033 | 0.038 | 0.060 |
| hybrid_rrf | 251 | 0.035 | 0.038 | 0.057 |
| hybrid_reranked | 251 | 0.673 | 0.655 | 0.940 |
| agentic_corrective | 251 | 0.728 | 0.744 | 1.080 |
