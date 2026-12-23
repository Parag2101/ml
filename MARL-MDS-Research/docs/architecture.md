# MARL-MDS architecture and execution status

## Dataset gate

NewsSumm is the roadmap-primary dataset target, but event-cluster membership and
cluster-level gold links are not verified in the checked-in workbook. Prepared
Multi-News JSONL has multiple documents per row and zero exact split overlap, but
upstream provenance, licensing, cluster semantics, and gold linkage are unverified.
Neither dataset passes the current MDS training/evaluation gate. Passing arbitrary
multi-document input through these modules tests interfaces, not dataset validity
or gold MDS performance.

## Sequential data flow

```mermaid
flowchart LR
  I[Validated example and source documents] --> A1[ A1 Hamilton evidence packing ]
  A1 --> P[Selected sentences with source/date/document IDs]
  P --> A2[ A2 entity/time alignment and cross-document attention ]
  A2 --> E[Fused evidence, conflicts, provenance]
  E --> A3[ A3 pretrained seq2seq or explicit extractive fallback ]
  A3 --> O[Summary with heuristic evidence links]
  O --> R[Reward component interfaces; no policy update]
```

### A1 Hamilton Packing Agent

`src/agents/hamilton_packing/` contains sentence splitting, a sentence encoder
interface, salience scoring, redundancy filtering, token costs and a deterministic
budget policy. The default encoder is a deterministic feature-hashing baseline, not a
pretrained sentence model. Configure `type: pretrained` and install the optional
sentence-transformers stack to use MiniLM. The greedy policy emits selected indices,
which can later be wrapped by an actor-critic policy; it is not trained here.

The token counter in the default configuration is a regex approximation. Select a
model-tokenizer-backed counter for strict model token budgets. The generator rejects
overlong tokenized prompts instead of silently truncating them.

### A2 Cross-Document Aggregation Agent

`src/agents/cross_document/` encodes selected evidence, computes scaled dot-product
attention across distinct document IDs, tracks surface entities and numerical/date
facts, orders dated evidence, and exposes low-confidence conflict candidates. The
single-document path is identity attention; it does not manufacture cross-document
relations. Entity resolution is exact normalized surface matching, not coreference.
The numerical disagreement detector is a candidate heuristic, not natural-language
inference; it does not auto-resolve or merge claims. Different dates are labeled
`temporal_change_candidate`, not a settled contradiction.

PD-RoPE is not implemented. The checked-in configuration explicitly records this.
An exact-phrase search in arXiv's index for “Positional Disentangling RoPE” did not
identify an authoritative formulation in the prior literature audit:
[arXiv exact-phrase search](https://arxiv.org/search/?query=%22Positional+Disentangling+RoPE%22&searchtype=all).
I could not verify an authoritative paper or exact mathematical definition for the
named mechanism from that search, so the repository does not invent one. Ordinary
positional features are retained separately in evidence and are not claimed as
PD-RoPE.

### A3 Faithful Generator Agent

`src/agents/faithful_generator/` provides a Hugging Face encoder-decoder adapter for
BART/PEGASUS/T5-compatible checkpoints. Its optional pretrained path uses automatic
CPU/CUDA selection and CUDA autocast when available. Model-loading and generation
errors other than a missing ML runtime are surfaced. A separately recorded
one-example BART pilot used a local checkpoint; it is explicitly pilot-only, not a
benchmark or training result.

Sentence-to-evidence links use lexical overlap and are only candidate attributions;
they are not factuality judgments. Claims without a lexical match are surfaced in
`unattributed_claims`.

## Coordination and rewards

`src/coordination/` validates Agent 1 JSONL messages and runs A1 -> A2 -> A3
sequentially. `src/agents/reward_interface.py` supplies ROUGE-L, lexical evidence
coverage, redundancy and length component interfaces; BERTScore is an optional
adapter and factuality requires an explicitly supplied scorer. Missing evaluators
return `None`, never a made-up score. Agent 3 adds gated SFT and on-policy RL
primitives; they do not change the existing inference pilot, whose `rl_trained`
field remains false.

## Submission storage layout

| Capability | Primary location | Responsibility |
|---|---|---|
| Agent 1 packing | `src/agents/hamilton_packing/` | Salience, sentence encoding, redundancy, token budgets, and deterministic selection |
| Agent 2 aggregation | `src/agents/cross_document/` | Document encoding, cross-attention, entity/temporal alignment, contradiction candidates, and evidence fusion |
| Agent 3 generation | `src/agents/faithful_generator/` | Pretrained backbone adapter, context adapter, evidence decoder, and explicit fallback generation |
| Coordination | `src/coordination/orchestrator.py`, `src/coordination/schemas.py` | Sequential A1 -> A2 -> A3 orchestration and JSONL message contracts |
| SFT and MARL entry points | `src/training/train_sft.py`, `src/training/train_marl.py` | Dataset-gated training entry points |
| RL and checkpoints | `src/reinforcement_learning/` | PPO/actor-critic helpers, environments, trainers, and checkpoint utilities |
| Rewards | `src/rewards/combined_reward.py`, `src/rewards/` | Multi-objective reward composition and component interfaces |
| Evaluation | `src/evaluation/` | Inference, baseline comparison, ablations, metrics, and statistical tests |
| Publication | `src/publication/` | Manuscript, LaTeX/DOCX, table, figure, and evidence-manifest builders |
| Generated outputs | `outputs/figures/`, `outputs/tables/`, `outputs/training/` | Figures, tables, and training status/checkpoints |
| Audit evidence | `reports/`, `reports/evidence/pilot/` | Canonical reports, test evidence, dataset gates, and verified pilot artifacts |
| Manuscript assets | `paper/manuscript/`, `paper/figures/`, `paper/tables/`, `paper/documentation/` | Submission manuscripts, figures, tables, and documentation |

## Execution

From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-optional.txt
python src/run_marl_mds.py --input data/splits/train.jsonl --limit 1
python -m pytest tests -q
```

For offline/interface validation, keep the core requirements only; the fallback
pipeline runs without downloading model weights. To request a pretrained encoder and
generator, install the optional stack and set encoder `type: pretrained`. Verify
hardware with `nvidia-smi` and the run diagnostics; do not assume a GPU exists.

## Agent 3 training gate

See [training.md](training.md) for the enforced JSONL eligibility contract,
commands, policy interfaces, checkpoint recovery, and runtime limitations. In
particular, NewsSumm cannot pass the verified-cluster gate. Synthetic interface tests
are not a substitute for verified MDS examples or trained policy checkpoints.
