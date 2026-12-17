# 01 - Project inventory and runtime

Audit snapshot: 2026-12-08. The Git repository root is the parent `ml` directory; the research project is `MARL-MDS-Research/`. In the training-readiness follow-up, only the PPO loss, its tests, the deterministic fallback test and workspace import-path setting were changed. Dataset files, pre-existing outputs and checkpoints were not changed.

## Inventory

- 271 project files inventoried excluding Python/cache metadata and the inventory CSV itself; 233 Git-tracked paths and 38 local/ignored/untracked paths, 95 Python source files and 10 Python test modules. Local paths include dataset/output artifacts and newly generated audit evidence.
- Main directories: `src/` (agents, coordination, evaluation, RL, rewards, training, utilities, publication), `tests/`, `configs/`, `data/`, `docs/`, `literature/`, `outputs/`, `paper/`, and `reports/`.
- Dataset assets: original XLSX (372,450,330 bytes), processed Parquet, split Parquet, three JSONL splits and manifests. The data subtree is about 2.5 GiB.
- Trained checkpoints/tokenizer weights: none found under the project. The workstation has a cached pretrained BART model that enabled the isolated inference run; it is not a project checkpoint.
- Notebooks: none found in the project inventory.
- Existing publication material includes Markdown/LaTeX/DOCX and eight architecture-figure PDFs. No PDF of this audit exists.
- The file inventory is in `reports/evidence/file_inventory.csv`; it includes tracked status and excludes ignored cache directories and itself.

## Runtime observed

| Component | Observed |
|---|---|
| OS | Windows 11, build 26300 |
| Python | 3.12.10, 64-bit |
| CPU | Intel Core i3-1005G1, 4 logical CPUs |
| RAM | 8,263,606,272 bytes (about 7.7 GiB) |
| Free C: space | 148,661,567,488 bytes at inspection |
| PyTorch / CUDA | torch 2.15.0; CPU build; CUDA unavailable; 0 GPUs |
| Transformers | 5.26.0 |
| sentence-transformers | 6.3.0 |
| Other installed audit dependencies | PyYAML 6.0.4, pandas 3.1.1, pyarrow 26.0.1, pytest 9.2.0, bert-score 0.3.13 |
| Not installed | accelerate, rouge-score, psutil |
| `nvidia-smi` | Not found |

This differs from older checked-in audit reports which say PyTorch and Transformers are absent. Those runtime claims are stale for this audit environment. The newly recorded pilot used CPU only.

## Actual execution graph

```mermaid
flowchart LR
  I[Input JSONL example] --> V[Schema validation]
  V --> A1[A1 sentence split, hashing features, salience and greedy budget pack]
  A1 --> A2[A2 cross-document attention and heuristic entity/date/number analysis]
  A2 --> A3[A3 evidence prompt to pretrained seq2seq model]
  A3 --> O[Summary, lexical attributions, timings and runtime metadata]
  A3 -. if optional backend unavailable .-> F[Extractive evidence-only fallback]
  O --> J[Output JSONL]
  R[Reward interface] -. diagnostic only; not wired into PPO training .-> O
  T[Generic PPO/A2C/REINFORCE trainer] -. gated and caller-factory driven .-> T
```

Entry points include `src/run_marl_mds.py`, `src/training/train_sft.py`, `src/training/train_marl.py`, `src/training/check_training_data.py`, `src/evaluation/run_evaluation.py`, and `src/evaluation/ablation/run_ablation.py`.

## Dependencies and gaps

Core dependencies are in `requirements.txt`; the optional pretrained stack is in `requirements-optional.txt`; evaluation and publication dependencies have separate manifests. There is no project lockfile for Python. The top-level `ml/package.json` is outside this research project and is not its execution entry point.

The implementation supports article-summary inference and architecture smoke tests. Verified event clusters, MDS training data, connected multi-agent policy learning, trained checkpoints, valid MDS evaluation, baseline measurements, and empirical ablations are absent. Detailed findings appear in reports 02-10.
