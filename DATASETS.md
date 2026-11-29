# Datasets and Model Checkpoints

This repository does **not** redistribute third-party driving images, ground-truth reference answers, or pretrained model weights.

## 1. Benchmark Datasets

- **DriveLM-nuScenes**: <https://huggingface.co/datasets/OpenDriveLab/DriveLM>
- **nuScenes (`CAM_FRONT` imagery)**: <https://www.nuscenes.org/nuscenes>

After obtaining access under each dataset's official terms, place the files locally under `data/` (ignored by `.gitignore`):

```text
data/
├── drivelm/
│   └── v1_1_train_nus.json
└── nuscenes/
    └── samples/CAM_FRONT/...
```

## 2. Disjoint Physical-Log Splits

Exact physical-log identifiers for all three disjoint splits are pinned in `configs/physical_log_splits.json`:
- **Evaluation**: 40 physical logs (533 scenes, 3,017 `CAM_FRONT` frames, 14,650 unique questions: 2,922 open-answer and 11,728 binary-answer).
- **In-Context Demonstrations (ICL)**: 6 physical logs (6 demonstrations spanning 4 distinct answer strings in `C_A`).
- **Development**: 4 physical logs (disjoint from evaluation and ICL).

## 3. Pinned Model Checkpoints

Exact HuggingFace repositories and immutable commit revisions are recorded in `configs/inference_settings.json`:

| Role / Size | HuggingFace Repository | Pinned Commit Revision | Decoding |
|---|---|---|---|
| Expert 2B | `Qwen/Qwen3-VL-2B-Instruct` | `89644892e4d85e24eaac8bacfd4f463576704203` | FP16 greedy, `max_new_tokens=256` |
| Expert 4B | `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | FP16 greedy, `max_new_tokens=256` |
| Expert 8B, Scene-Level Agent $A_2$, & Stage-2 Agent/Judge | `Qwen/Qwen3-VL-8B-Instruct` | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | FP16 greedy (`256` cand / `384` Agent / `256` Judge) |
| Scene-Level Agent $A_1$ & Judge $J$ | `llava-hf/llava-v1.6-vicuna-7b-hf` | `c916e6cdcd760b4cecd1dd4907f84ac649f93b23` | FP16 greedy |

## 4. Supplementary File S1 Contents (`artifacts/Supplementary_File_S1.zip`)

`Supplementary_File_S1.zip` (2.1 MB compressed) contains strictly non-personal, anonymized offline audit records for the 40-log cohort:
- `physical_log_splits.json`, `inference_settings.json`, `routing_rules.json`, `expert_prompt.txt`, `icl_examples.jsonl`, `review_prompt_templates.json`
- `questions.jsonl` (14,650 question IDs, log IDs, categories, question strings, input forms — no ground-truth reference answers)
- `candidate_calls.jsonl` (43,950 prompt SHA-256 hashes and finish reasons)
- `gate_decisions.jsonl` (14,650 gate activation and policy replacement records)
- `review_calls.jsonl` (1,749 anonymized Stage-2 reviewer/Judge prompts and parsed outputs)
- `item_scores.jsonl` (per-question archived metric values for all 9 Table 2 policies)
- `verify.py` (standalone Python standard-library verification script)
