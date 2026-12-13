# AdRec-GenAI Local Reproduction Report

- **Started:** 2026-12-13 07:46:33 UTC
- **Finished:** 2026-12-13 07:54:05 UTC
- **OS / Host:** Windows 11 (AMD64)
- **Repo Root:** `C:/Users/venka/OneDrive/Desktop/AdRec-GenAI`
- **Environment (`.venv`):** Python `3.11.14`, PyTorch `2.15.0+cpu` (CUDA available: `False`), pandas `3.1.2`, sentence-transformers `5.3.0`
- **Execution Device:** `cpu`
- **Full Terminal Log:** [logs.txt](logs.txt)

## 1. Preflight & Dataset Verification (`kuairec/data/`)

| CSV File | Size (MB) |
|---|---:|
| `big_matrix.csv` | 1033.33 |
| `item_categories.csv` | 0.11 |
| `item_daily_features.csv` | 81.88 |
| `kuairec_caption_category.csv` | 1.87 |
| `small_matrix.csv` | 387.34 |
| `social_network.csv` | 0.01 |
| `user_features.csv` | 0.71 |

## 2. Executed Commands & Timings

| # | Step | Status | Duration | Output / Artifact | Command |
|---:|---|---|---:|---|---|
| 1 | Evaluate A2 (ID-Transformer, v1) | PASSED | 25.0s | `LLM-rec/outputs/eval_results_local/a2_id_transformer` | `C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\.venv\Scripts\python.exe -m kuairec.test.main --dataset-root C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\kuairec\data --device cpu --checkpoint C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\checkpoints_v1_uniform_negatives\a2_id_transformer\global_step8080.valid_loss=0.9053\model.pt --result-dir C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\a2_id_transformer` |
| 2 | Evaluate B2 (LLM-Transformer raw user emb, v1) | PASSED | 26.0s | `LLM-rec/outputs/eval_results_local/b2_llm_transformer` | `C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\.venv\Scripts\python.exe -m kuairec.test.main --dataset-root C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\kuairec\data --device cpu --checkpoint C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\checkpoints_v1_uniform_negatives\b2_llm_transformer\global_step8080.valid_loss=1.0334\model.pt --result-dir C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\b2_llm_transformer --use-llm-emb --use-user-llm` |
| 3 | Evaluate B2-Gen (LLM-Transformer generative user emb, v1) | PASSED | 26.3s | `LLM-rec/outputs/eval_results_local/b2_gen_llm_transformer` | `C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\.venv\Scripts\python.exe -m kuairec.test.main --dataset-root C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\kuairec\data --device cpu --checkpoint C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\checkpoints_v1_uniform_negatives\b2_gen_llm_transformer\global_step8080.valid_loss=0.9749\model.pt --result-dir C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\b2_gen_llm_transformer --use-llm-emb --use-user-llm --user-llm-path C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\kuairec\embeddings\user_llm_embeddings_generative.npy` |
| 4 | Run heuristic baselines (Popularity & Random) | PASSED | 151.3s | `LLM-rec/outputs/metrics/heuristic_baselines_local.json` | `C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\.venv\Scripts\python.exe C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\src\eval_baselines.py --maxlen 150 --out C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\metrics\heuristic_baselines_local.json` |
| 5 | Run transformer head/tail & bootstrap significance analysis | PASSED | 171.5s | `LLM-rec/outputs/metrics/transformer_analysis_local.json` | `C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\.venv\Scripts\python.exe C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\src\analyze_transformer_results.py --eval-dir C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local --out C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\metrics\transformer_analysis_local.json` |
| 6 | Run popularity debiasing rerank sweep | PASSED | 41.5s | `LLM-rec/outputs/metrics/popularity_debias_sweep_local.json` | `C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\.venv\Scripts\python.exe C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\src\rerank_popularity_debias.py --out C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\metrics\popularity_debias_sweep_local.json` |
| 7 | Regenerate paper figures | PASSED | 1.6s | `Generative_AI_for_Short_Video_Feed_Recommendation_on_KuaiRec__A_Proxy_Study_for_In_Feed_Ad_Optimization/img` | `C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\.venv\Scripts\python.exe C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\src\generate_paper_figures_v2.py` |

## 3. Transformer Ranking & Baseline Results (`big_matrix`)

Protocol: `users_evaluated=7176`, `num_items=10727`, `maxlen=150`, `topk=10`, `head_percent=0.2`

| Model / Baseline | Hit@10 | NDCG@10 | 95% CI (Hit@10) | Head Hit@10 | Tail Hit@10 |
|---|---:|---:|---|---:|---:|
| `popularity` | 5.87% | 2.94% | [5.34%, 6.41%] | 6.78% | 0.00% |
| `random` | 0.10% | 0.04% | [0.09%, 0.10%] | 0.10% | 0.07% |
| `A2_ID_Transformer` | 1.11% | 0.48% | [0.86%, 1.35%] | 1.29% | 0.00% |
| `B2_LLM_Transformer` | 1.16% | 0.57% | [0.92%, 1.41%] | 1.32% | 0.10% |
| `B2_Gen_LLM_Transformer` | 1.31% | 0.63% | [1.06%, 1.59%] | 1.50% | 0.10% |

### Paired Bootstrap Significance Tests (Hit@10)

| Comparison | Mean Diff | 95% CI (pp) | Approx. p-value | Significant (α=0.05) |
|---|---:|---|---:|:---:|
| `A2_ID_Transformer_vs_B2_LLM_Transformer` | +0.042pp | [-0.307, 0.376] | 0.8156 | No |
| `B2_LLM_Transformer_vs_B2_Gen_LLM_Transformer` | +0.153pp | [0.042, 0.265] | 0.0076 | Yes |
| `A2_ID_Transformer_vs_B2_Gen_LLM_Transformer` | +0.195pp | [-0.167, 0.543] | 0.3008 | No |
| `popularity_vs_A2_ID_Transformer` | -4.752pp | [-5.337, -4.167] | 0.0000 | Yes |
| `popularity_vs_B2_Gen_LLM_Transformer` | -4.557pp | [-5.156, -3.944] | 0.0000 | Yes |
| `random_vs_A2_ID_Transformer` | +1.020pp | [0.791, 1.270] | 0.0000 | Yes |

## 4. MLP Regression Metrics (Pre-computed Reference)

| Variant | Best Epoch | Best Val MSE | Best Val RMSE |
|---|---:|---:|---:|
| A1 Baseline MLP (ID only) | 6 | 2.891982 | 1.700583 |
| B1 LLM-MLP (raw user profile) | 8 | 2.637661 | 1.624088 |
| B1-Gen LLM-MLP (Mistral-7B summary) | 4 | 2.590764 | 1.609585 |

## 5. Popularity Debiasing Rerank Sweep

| Model | λ = 0.00 Hit@10 (Head / Tail) | λ = 0.10 Hit@10 (Head / Tail) | λ = 1.00 Hit@10 (Head / Tail) |
|---|---|---|---|
| `A2_ID_Transformer` | 1.11% (1.31% / 0.00%) | 0.13% (0.02% / 0.75%) | 0.10% (0.00% / 0.66%) |
| `B2_LLM_Transformer` | 1.16% (1.34% / 0.09%) | 0.08% (0.02% / 0.47%) | 0.10% (0.00% / 0.66%) |
| `B2_Gen_LLM_Transformer` | 1.31% (1.52% / 0.09%) | 0.10% (0.02% / 0.57%) | 0.10% (0.00% / 0.66%) |

## 6. Generated Output Locations

- **Transformer Evaluation Results:** `LLM-rec/outputs/eval_results_local/`
- **Heuristic Baselines JSON:** `LLM-rec/outputs/metrics/heuristic_baselines_local.json`
- **Transformer Analysis JSON:** `LLM-rec/outputs/metrics/transformer_analysis_local.json`
- **Popularity Debias Sweep JSON:** `LLM-rec/outputs/metrics/popularity_debias_sweep_local.json`
- **Paper Figures:** `Generative_AI_for_Short_Video_Feed_Recommendation_on_KuaiRec__A_Proxy_Study_for_In_Feed_Ad_Optimization/img/`

## 7. Detailed Step Output Tails

### Evaluate A2 (ID-Transformer, v1) (PASSED, 25.0s)

```text
Loaded KuaiRec interactions from C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\kuairec\data\big_matrix.csv with 7176 users and 10728 items.
C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\kuairec\train\model.py:41: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.self_attn.num_heads is odd
  self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_blocks)

  0%|          | 0/225 [00:00<?, ?it/s]
  0%|          | 1/225 [00:00<01:32,  2.41it/s]
 10%|█         | 23/225 [00:00<00:03, 57.83it/s]
 20%|█▉        | 44/225 [00:00<00:01, 98.26it/s]
 28%|██▊       | 62/225 [00:00<00:01, 120.42it/s]
 36%|███▌      | 80/225 [00:00<00:01, 135.28it/s]
 44%|████▎     | 98/225 [00:00<00:00, 133.12it/s]
 51%|█████     | 114/225 [00:01<00:00, 135.21it/s]
 58%|█████▊    | 130/225 [00:01<00:00, 137.48it/s]
 64%|██████▍   | 145/225 [00:01<00:00, 135.56it/s]
 71%|███████   | 160/225 [00:01<00:00, 134.24it/s]
 78%|███████▊  | 175/225 [00:01<00:00, 136.13it/s]
 84%|████████▍ | 189/225 [00:01<00:00, 136.62it/s]
 90%|█████████ | 203/225 [00:01<00:00, 135.97it/s]
 97%|█████████▋| 218/225 [00:01<00:00, 137.90it/s]
100%|██████████| 225/225 [00:01<00:00, 119.74it/s]
Evaluation complete: hit_rate@10=0.0111, ndcg@10=0.0048.
Recommendations saved to C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\a2_id_transformer\recommendations.jsonl
Metrics saved to C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\a2_id_transformer\metrics.json
Recommendation diagnostics saved to C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\a2_id_transformer\recommendation_diagnostics.json
Summary saved to C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\a2_id_transformer\summary.txt
```

### Evaluate B2 (LLM-Transformer raw user emb, v1) (PASSED, 26.0s)

```text
  0%|          | 1/225 [00:00<01:33,  2.39it/s]
  7%|▋         | 16/225 [00:00<00:05, 39.77it/s]
 14%|█▍        | 32/225 [00:00<00:02, 71.48it/s]
 20%|██        | 46/225 [00:00<00:02, 89.44it/s]
 26%|██▌       | 59/225 [00:00<00:01, 99.56it/s]
 32%|███▏      | 72/225 [00:00<00:01, 107.58it/s]
 38%|███▊      | 85/225 [00:01<00:01, 110.42it/s]
 44%|████▎     | 98/225 [00:01<00:01, 107.43it/s]
 49%|████▉     | 111/225 [00:01<00:01, 112.85it/s]
 55%|█████▍    | 123/225 [00:01<00:00, 111.16it/s]
 60%|██████    | 135/225 [00:01<00:00, 110.72it/s]
 65%|██████▌   | 147/225 [00:01<00:00, 106.08it/s]
 70%|███████   | 158/225 [00:01<00:00, 106.88it/s]
 75%|███████▌  | 169/225 [00:01<00:00, 106.39it/s]
 80%|████████  | 180/225 [00:01<00:00, 104.46it/s]
 85%|████████▍ | 191/225 [00:02<00:00, 100.83it/s]
 90%|████████▉ | 202/225 [00:02<00:00, 89.78it/s] 
 94%|█████████▍| 212/225 [00:02<00:00, 89.52it/s]
 99%|█████████▊| 222/225 [00:02<00:00, 86.79it/s]
100%|██████████| 225/225 [00:02<00:00, 90.76it/s]
Evaluation complete: hit_rate@10=0.0116, ndcg@10=0.0057.
Recommendations saved to C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\b2_llm_transformer\recommendations.jsonl
Metrics saved to C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\b2_llm_transformer\metrics.json
Recommendation diagnostics saved to C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\b2_llm_transformer\recommendation_diagnostics.json
Summary saved to C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\b2_llm_transformer\summary.txt
```

### Evaluate B2-Gen (LLM-Transformer generative user emb, v1) (PASSED, 26.3s)

```text
  7%|▋         | 16/225 [00:00<00:05, 39.17it/s]
 14%|█▍        | 32/225 [00:00<00:02, 69.91it/s]
 20%|██        | 45/225 [00:00<00:02, 84.94it/s]
 25%|██▌       | 57/225 [00:00<00:02, 82.46it/s]
 31%|███       | 69/225 [00:00<00:01, 91.31it/s]
 36%|███▌      | 80/225 [00:01<00:01, 89.37it/s]
 40%|████      | 91/225 [00:01<00:01, 89.42it/s]
 45%|████▍     | 101/225 [00:01<00:01, 89.94it/s]
 49%|████▉     | 111/225 [00:01<00:01, 92.13it/s]
 54%|█████▍    | 121/225 [00:01<00:01, 93.49it/s]
 59%|█████▊    | 132/225 [00:01<00:00, 97.34it/s]
 64%|██████▎   | 143/225 [00:01<00:00, 98.94it/s]
 68%|██████▊   | 154/225 [00:01<00:00, 99.75it/s]
 73%|███████▎  | 165/225 [00:01<00:00, 99.95it/s]
 78%|███████▊  | 176/225 [00:02<00:00, 94.60it/s]
 83%|████████▎ | 186/225 [00:02<00:00, 92.40it/s]
 88%|████████▊ | 197/225 [00:02<00:00, 96.44it/s]
 92%|█████████▏| 208/225 [00:02<00:00, 98.67it/s]
 97%|█████████▋| 218/225 [00:02<00:00, 97.27it/s]
100%|██████████| 225/225 [00:02<00:00, 85.97it/s]
Evaluation complete: hit_rate@10=0.0131, ndcg@10=0.0063.
Recommendations saved to C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\b2_gen_llm_transformer\recommendations.jsonl
Metrics saved to C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\b2_gen_llm_transformer\metrics.json
Recommendation diagnostics saved to C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\b2_gen_llm_transformer\recommendation_diagnostics.json
Summary saved to C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\eval_results_local\b2_gen_llm_transformer\summary.txt
```

### Run heuristic baselines (Popularity & Random) (PASSED, 151.3s)

```text
    "head_hit_rate@k": 0.06776114598422663,
    "head_ndcg@k": 0.03399175742174951,
    "tail_users": 963,
    "tail_hit_rate@k": 0.0,
    "tail_ndcg@k": 0.0
  },
  "random": {
    "users_evaluated": 7176,
    "hit_rate@k": 0.0009503901895206243,
    "ndcg@k": 0.00043990735834670036,
    "hit_rate_ci95": [
      0.0008821070234113713,
      0.0010256410256410256
    ],
    "head_users": 6213,
    "head_hit_rate@k": 0.0009898599710284888,
    "head_ndcg@k": 0.0004559780483376835,
    "tail_users": 963,
    "tail_hit_rate@k": 0.0006957424714434061,
    "tail_ndcg@k": 0.0003362238724547185,
    "note": "averaged over 100 draws"
  }
}

Wrote C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\metrics\heuristic_baselines_local.json
```

### Run transformer head/tail & bootstrap significance analysis (PASSED, 171.5s)

```text
Loaded KuaiRec interactions from C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\kuairec\data\big_matrix.csv with 7176 users and 10728 items.
users=7176  items=10727  topk=10  maxlen=150
head=1582 items (20%); targets: 6213 head / 963 tail

=== Hit@10 / NDCG@10 (head/tail) ===
popularity                   hit= 5.87%  ndcg= 2.94%  head= 6.78%  tail= 0.00%
random                       hit= 0.10%  ndcg= 0.04%  head= 0.10%  tail= 0.07%
A2_ID_Transformer            hit= 1.11%  ndcg= 0.48%  head= 1.29%  tail= 0.00%
B2_LLM_Transformer           hit= 1.16%  ndcg= 0.57%  head= 1.32%  tail= 0.10%
B2_Gen_LLM_Transformer       hit= 1.31%  ndcg= 0.63%  head= 1.50%  tail= 0.10%

=== Paired significance (bootstrap, hit rate) ===
  A2_ID_Transformer_vs_B2_LLM_Transformer       diff=+0.042pp  CI95=[-0.307, 0.376]  p~0.8156
* B2_LLM_Transformer_vs_B2_Gen_LLM_Transformer  diff=+0.153pp  CI95=[0.042, 0.265]  p~0.0076
  A2_ID_Transformer_vs_B2_Gen_LLM_Transformer   diff=+0.195pp  CI95=[-0.167, 0.543]  p~0.3008
* popularity_vs_A2_ID_Transformer               diff=-4.752pp  CI95=[-5.337, -4.167]  p~0.0000
* popularity_vs_B2_Gen_LLM_Transformer          diff=-4.557pp  CI95=[-5.156, -3.944]  p~0.0000
* random_vs_A2_ID_Transformer                   diff=+1.020pp  CI95=[0.791, 1.270]  p~0.0000

Wrote C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\metrics\transformer_analysis_local.json
```

### Run popularity debiasing rerank sweep (PASSED, 41.5s)

```text
  self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_blocks)
  lambda=0.00  hit= 1.16%  head= 1.34%  tail= 0.09%
  lambda=0.10  hit= 0.08%  head= 0.02%  tail= 0.47%
  lambda=0.20  hit= 0.08%  head= 0.00%  tail= 0.57%
  lambda=0.30  hit= 0.08%  head= 0.00%  tail= 0.57%
  lambda=0.50  hit= 0.10%  head= 0.00%  tail= 0.66%
  lambda=0.75  hit= 0.10%  head= 0.00%  tail= 0.66%
  lambda=1.00  hit= 0.10%  head= 0.00%  tail= 0.66%
  lambda=1.50  hit= 0.10%  head= 0.00%  tail= 0.66%
  lambda=2.00  hit= 0.10%  head= 0.00%  tail= 0.66%
  lambda=3.00  hit= 0.10%  head= 0.00%  tail= 0.66%

=== B2_Gen_LLM_Transformer: C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\checkpoints_v1_uniform_negatives\b2_gen_llm_transformer\global_step8080.valid_loss=0.9749\model.pt ===
  lambda=0.00  hit= 1.31%  head= 1.52%  tail= 0.09%
  lambda=0.10  hit= 0.10%  head= 0.02%  tail= 0.57%
  lambda=0.20  hit= 0.08%  head= 0.00%  tail= 0.57%
  lambda=0.30  hit= 0.08%  head= 0.00%  tail= 0.57%
  lambda=0.50  hit= 0.10%  head= 0.00%  tail= 0.66%
  lambda=0.75  hit= 0.10%  head= 0.00%  tail= 0.66%
  lambda=1.00  hit= 0.10%  head= 0.00%  tail= 0.66%
  lambda=1.50  hit= 0.10%  head= 0.00%  tail= 0.66%
  lambda=2.00  hit= 0.10%  head= 0.00%  tail= 0.66%
  lambda=3.00  hit= 0.10%  head= 0.00%  tail= 0.66%

Wrote C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\LLM-rec\outputs\metrics\popularity_debias_sweep_local.json
```

### Regenerate paper figures (PASSED, 1.6s)

```text
wrote C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\Generative_AI_for_Short_Video_Feed_Recommendation_on_KuaiRec__A_Proxy_Study_for_In_Feed_Ad_Optimization\img\fig2_mlp_regression.png  (MSE 2.8920 / 2.6377 / 2.5908)
wrote C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\Generative_AI_for_Short_Video_Feed_Recommendation_on_KuaiRec__A_Proxy_Study_for_In_Feed_Ad_Optimization\img\fig3_ablation.png
wrote C:\Users\venka\OneDrive\Desktop\AdRec-GenAI\Generative_AI_for_Short_Video_Feed_Recommendation_on_KuaiRec__A_Proxy_Study_for_In_Feed_Ad_Optimization\img\fig5_head_tail.png
```
