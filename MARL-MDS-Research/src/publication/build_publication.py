"""Build an integrity-preserving manuscript, evidence manifest and publication artifacts."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in text)


def _inline_to_latex(text: str) -> str:
    math = []

    def preserve_math(match):
        math.append(match.group(0))
        return f"MARLMDSEMATH{len(math) - 1}TOKEN"

    text = re.sub(r"\\\(.*?\\\)", preserve_math, text)
    escaped = _latex_escape(text)
    escaped = re.sub(r"`([^`]+)`", r"\\texttt{\1}", escaped)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", escaped)
    escaped = re.sub(
        r"\[([A-Za-z]+\d{4}(?:\s*,\s*[A-Za-z]+\d{4})*)\]",
        lambda match: r"\cite{" + re.sub(r"\s+", "", match.group(1)) + "}",
        escaped,
    )
    for index, expression in enumerate(math):
        escaped = escaped.replace(f"MARLMDSEMATH{index}TOKEN", expression)
    return escaped


def _markdown_table_to_latex(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    columns = len(rows[0])
    if any(len(row) != columns for row in rows):
        raise ValueError("Markdown table rows must have the same number of columns.")
    layout = "l" + "p{0.65\\linewidth}" if columns == 2 else (
        "p{0.9\\linewidth}" * columns
    )
    output = [f"\\begin{{tabular}}{{{layout}}}", "\\toprule"]
    output.append(" & ".join(
        rf"\textbf{{{_inline_to_latex(cell)}}}" for cell in rows[0]
    ) + r" \\")
    output.append("\\midrule")
    output.extend(
        " & ".join(_inline_to_latex(cell) for cell in row) + r" \\"
        for row in rows[1:]
    )
    output.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(output)


def _markdown_to_latex(text: str) -> str:
    lines = text.splitlines()
    output = []
    paragraph = []
    list_environment = None
    in_math = False

    def flush_paragraph() -> None:
        if paragraph:
            output.append(_inline_to_latex(" ".join(paragraph)))
            paragraph.clear()

    def close_list() -> None:
        nonlocal list_environment
        if list_environment:
            output.append(f"\\end{{{list_environment}}}")
            list_environment = None

    index = 0
    while index < len(lines):
        raw_line = lines[index]
        stripped = raw_line.strip()
        if stripped == r"\[":
            flush_paragraph()
            close_list()
            output.append(r"\[")
            in_math = True
            index += 1
            continue
        if stripped == r"\]":
            output.append(r"\]")
            in_math = False
            index += 1
            continue
        if in_math:
            output.append(stripped)
            index += 1
            continue
        image_match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", stripped)
        if image_match:
            flush_paragraph()
            close_list()
            alt, image_path = image_match.groups()
            output.extend([
                r"\begin{figure}[htbp]",
                r"\centering",
                rf"\includegraphics[width=0.92\linewidth]{{{_latex_escape(image_path)}}}",
                rf"\caption{{{_inline_to_latex(alt)}}}",
                r"\end{figure}",
            ])
            index += 1
            continue
        if stripped.startswith("|"):
            flush_paragraph()
            close_list()
            table_rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                    table_rows.append(cells)
                index += 1
            output.append(_markdown_table_to_latex(table_rows))
            continue
        if not stripped:
            flush_paragraph()
            close_list()
        elif stripped.startswith("# "):
            flush_paragraph()
            close_list()
            output.append(f"\\section{{{_inline_to_latex(stripped[2:])}}}")
        elif stripped.startswith("## "):
            flush_paragraph()
            close_list()
            output.append(f"\\subsection{{{_inline_to_latex(stripped[3:])}}}")
        elif stripped.startswith("### "):
            flush_paragraph()
            close_list()
            output.append(f"\\subsubsection{{{_inline_to_latex(stripped[4:])}}}")
        else:
            item_match = re.match(r"^\s*(-|\*|\d+\.)\s+(.+)$", raw_line)
            if item_match:
                flush_paragraph()
                environment = (
                    "enumerate" if item_match.group(1).endswith(".") else "itemize"
                )
                if list_environment != environment:
                    close_list()
                    output.append(f"\\begin{{{environment}}}")
                    list_environment = environment
                output.append(f"\\item {_inline_to_latex(item_match.group(2))}")
            elif list_environment and raw_line[:1].isspace():
                output.append(_inline_to_latex(stripped))
            else:
                close_list()
                paragraph.append(stripped)
        index += 1
    flush_paragraph()
    close_list()
    return "\n\n".join(output)


def evidence_manifest() -> str:
    return """# Consolidated evidence manifest

| Paper claim | Evidence source | Status |
|---|---|---|
| NewsSumm is the roadmap-primary dataset target; checked-in cluster/gold linkage is not verified | Zenodo record 17670865; `configs/datasets.yaml` | Partial |
| Multi-News is a separate active-checkout candidate; splits contain 41,417 / 5,240 / 5,262 rows | `data/multinews/dataset_manifest.json` | Structurally checked |
| Prepared Multi-News upstream provenance, license, cluster semantics, and gold linkage are not verified | `data/multinews/dataset_manifest.json`; `src/training/provenance.py` | Not Run / blocked |
| The 134-byte committed train entry is a Git LFS pointer; local hydrated split bytes/counts/hashes are reconciled separately | `data/multinews/archive_checkout_reconciliation_20261223.json` | Measured |
| Aggregate exclusion counts exist only in the prior manifest; excluded row identities cannot be rebuilt without upstream source rows | `data/multinews/archive_checkout_reconciliation_20261223.json` | Not Run |
| Current exact train/validation/test overlap is reported by the active gate | `reports/roadmap4/training_gate.json` | Measured; does not establish provenance |
| Production SFT/RL training and a trained MARL-MDS checkpoint do not exist | `outputs/training/sft/training_blocked.json`; `reports/execution_logs/training_gate_20261223.json` | Not Run |
| Runtime is Python 3.12.10 and PyTorch CPU-only; CUDA/GPU unavailable | `reports/environment.json` | Measured |
| A1/A2/A3 are implemented inference modules with heuristic limitations and no integrated learned-agent training | `src/agents/`; `src/coordination/orchestrator.py`; `src/training/train_marl.py` | Implemented partially |
| PPO/REINFORCE helpers and reward components are interfaces/smoke-tested, not production MDS training | `src/reinforcement_learning/`; `src/rewards/`; `reports/03_reinforcement_learning_audit.md` | Not Run |
| One BART example exists as pilot-only evidence and is excluded from benchmark comparisons | `reports/multinews/predictions/bart.jsonl`; `reports/multinews/pilot_only_bart_metrics.json` | pilot-only |
| Current seven-model gate, A0-A7, BERTScore/NLI, robustness, statistics, and human evaluation | `reports/roadmap4/benchmark_report.json`; `reports/roadmap4/ablation_report.json` | Not Run |
| Author identity, affiliations, funding, COI, and AI-use declaration | `paper/manuscript/sections/declarations.md` | [AUTHOR TO CONFIRM] |

## Claim boundary

Implementation status and experimental status are deliberately separated.
Architecture and interfaces are supported by source code. No dataset-backed
MARL-MDS performance result is claimed. Historical pilot evidence is not a
comparative result.
"""


def section_files() -> dict[str, str]:
    return {
        "abstract.md": """# Abstract

This paper audits MARL-MDS, a prototype comprising deterministic evidence
packing, heuristic cross-document analysis, a generator interface, and
training/evaluation utilities. NewsSumm is the roadmap-primary dataset;
the checked-in workbook does not independently establish event clusters
or cluster-level gold-summary linkage. Prepared Multi-News files are a
separate active-checkout candidate. In the cited Git commit the 134-byte
train JSONL object is an LFS pointer; the hydrated local train/validation/test
files contain 41,417/5,240/5,262 rows with zero measured exact split overlap.
Upstream provenance,
licensing, cluster semantics, and gold linkage remain unverified, so the
MDS gate blocks training and evaluation. No production SFT/RL run, trained
MARL-MDS checkpoint, full baseline comparison, or ablation was completed.
One BART example is pilot-only. No comparative performance claim is made.

**Keywords:** multi-document summarization; reinforcement learning;
multi-agent learning; factual consistency; evidence alignment;
abstractive summarization""",
        "introduction.md": """# 1. Introduction

## 1.1 Background

Automatic summarization condenses source information while preserving
content and readability. Multi-document summarization adds the need to
select evidence across articles, reconcile shared and conflicting claims,
retain provenance and produce a coherent abstractive summary.

## 1.2 Dataset roles and evidence boundary

The roadmap identifies NewsSumm as the primary research target. Its Zenodo
record describes Indian-English multi-document news summarization, but the
checked-in workbook does not provide verified event-cluster membership or
cluster-level gold linkage. The active checkout separately contains prepared
Multi-News splits; their structure can be checked, but upstream files and
authoritative source/license evidence are absent. These datasets are not
silently treated as interchangeable.

## 1.3 Research objectives

The architecture is an explicit sequential inference pipeline. The default
A1/A2 behavior is heuristic; A3 provides generator interfaces and optional
fallbacks. The repository does not establish an end-to-end trainable
cooperative policy or claim that production training has occurred.

## 1.4 Contributions

The implemented contributions are:

1. deterministic A1 packing and heuristic A2 cross-document analysis;
2. explicit gates for dataset provenance, cluster/gold evidence, hardware,
   checkpoints, and split contamination;
3. RL/reward interfaces that are kept distinct from completed training; and
4. an integrity-first record of measured, pilot-only, and `Not Run` results.

No experimental contribution is claimed because no training or model
comparison was executed.""",
        "related_work.md": """# 2. Related Work

Encoder-decoder summarization systems provide important baselines. BART
uses denoising sequence-to-sequence pretraining [Lewis2020]; PEGASUS uses
gap-sentence generation [Zhang2020]; T5 formulates language tasks as text
generation [Raffel2020]. LED and BigBird address long-document context
through more efficient attention [Beltagy2020,Zaheer2020]. PRIMERA provides
multi-document pretraining by entity-based sentence masking [Xiao2022].
The published Multi-News dataset is a multi-document summarization resource
[Fabbri2019], but that fact does not independently verify the provenance or
cluster/gold linkage of prepared files in this checkout. NewsSumm is the
roadmap-primary Indian-English target [Motghare2025]. A prior publication
describes IndoSumm and CoheraText [MotghareAgarwalAgrawal2026]; its data and
results are prior work, not MARL-MDS evidence. `SAGE-MDS RL` and
`CoheraText-RL` are historical roadmap aliases; this manuscript uses only
the current model name MARL-MDS.

The Crossref record for the cited prior article lists Manish Motghare,
Megha Agarwal, and Avinash Agrawal as its authors, reports affiliations
there to Nagpur University and Stanford University, and records Suvidha
Foundation NGO as a funder. This metadata describes that prior article only;
it does not establish this manuscript's authors, affiliations, or funding.
Crossref does not provide an AI-use declaration for that prior publication;
the present manuscript's use of GPT-5.3 or any other generative tool remains
[AUTHOR TO CONFIRM].

PPO is a clipped policy-gradient method [Schulman2017]. Repository RL
utilities do not constitute a verified PPO run: no training factory wires
the production A1/A2/A3 inference flow to learned policies, no MARL-MDS
checkpoint exists, and SFT/KL anchoring is disabled. The repository makes
no established empirical or novelty claim.""",
        "problem_formulation.md": """# 3. Methodology

## 3.1 Formalization

Let source cluster \\(D=\\{d_1,\\ldots,d_m\\}\\), selected evidence
\\(E\\subseteq D\\), and human reference \\(S^*\\). The architecture decomposes
the MDS task into:

\\[
E=\\pi_{A1}(D),\\qquad Z=\\pi_{A2}(E),\\qquad
S\\sim \\pi_{A3}(\\cdot\\mid Z).
\\]

For a sentence cost \\(l_i\\), remaining budget \\(B\\), salience score
\\(q_i\\), and source-diversity bonus \\(\\delta\\), A1 greedily maximizes
the implemented utility

\\[
i^*=\\arg\\max_{i:l_i\\le B}
\\frac{q_i+\\delta\\mathbf 1[u_i\\text{ unseen}]}{l_i}.
\\]

For normalized representations \\(q_i,k_j\\), cross-document attention is

\\[
a_{ij}=\\operatorname{softmax}_{j:d_i\\ne d_j}
\\left(\\frac{\\cos(q_i,k_j)}{T}\\right),\\qquad
h_i=\\sum_j a_{ij}v_j.
\\]

For implemented PPO, the clipped objective uses

\\[
L^{CLIP}=\\mathbb E_t[
-\\min(r_t(\\theta)A_t,
\\operatorname{clip}(r_t(\\theta),1-\\epsilon,1+\\epsilon)A_t)],
\\]

with GAE

\\[
A_t=\\delta_t+(\\gamma\\lambda)A_{t+1},\\qquad
\\delta_t=r_t+\\gamma V(s_{t+1})-V(s_t).
\\]

These equations are implementation specifications, not evidence of a
trained model.""",
        "proposed_architecture.md": """## 3.2 MARL-MDS modules

## 3.2 MARL-MDS modules

### A1 Hamilton Packing

A1 segments sentences, estimates salience, filters redundancy and
applies a budget-aware greedy policy. The deterministic policy is in
`src/agents/hamilton_packing/selection_policy.py`.

### A2 Cross-Document Aggregation

A2 aligns normalized entity surface forms, preserves publication-date
features and computes cross-document attention. Numeric disagreements
and different dates are retained as unresolved candidates.

### A3 Faithful Generator

A3 optionally loads an encoder-decoder checkpoint and generates a
summary. If no model runtime is available, it uses an explicitly labeled
extractive fallback. The pilot output is not RL training or abstractive
model performance.

These figures illustrate the intended software flow; they are not empirical
results.

![Figure 1. Overall MARL-MDS architecture (design illustration)](../figures/figure_1_overall_architecture.png)
![Figure 2. Agent communication (design illustration)](../figures/figure_2_agent_communication.png)
![Figure 3. Hamilton packing (design illustration)](../figures/figure_3_hamilton_packing.png)
![Figure 4. Cross-document aggregation (design illustration)](../figures/figure_4_cross_document_aggregation.png)
![Figure 5. Faithful generator (design illustration)](../figures/figure_5_faithful_generator.png)
![Figure 6. RL workflow (design illustration)](../figures/figure_6_rl_workflow.png)
![Figure 7. Reward architecture (design illustration)](../figures/figure_7_reward_architecture.png)
![Figure 8. End-to-end pipeline (design illustration)](../figures/figure_8_end_to_end_pipeline.png)""",
        "reinforcement_learning.md": """## 3.3 Reinforcement learning and anchoring

Generic RL modules include PPO/REINFORCE and actor-critic utilities, GAE,
discounted returns, action masking, checkpoint/RNG recovery and
shared/local reward helpers. They are not wired into a trainable A1/A2/A3
system. The PPO configuration sets
`clip_epsilon=0.2`, `value_coefficient=0.5`,
`entropy_coefficient=0.01`, `kl_coefficient=0.02`, and
`max_gradient_norm=0.5`.

The reward interface defines weights of 0.30 ROUGE, 0.20 semantic,
0.25 factuality, 0.15 coverage, 0.05 redundancy and 0.05 length.
It refuses to compute a combined reward if a required component is missing.
Thus no weight combination is presented as an observed experimental result.

No production RL checkpoint exists and no data-backed MARL episode was
completed. KL/SFT anchoring and self-healing decoding are disabled pending
implementation and verification. The dataset provenance gate blocks use.""",
        "experimental_setup.md": """# 4. Experimental Protocol

## 4.1 NewsSumm

NewsSumm is the roadmap-primary dataset and is described by Zenodo record
17670865 as Indian-English multi-document news summarization. The checked-in
workbook contains article-summary rows; event-cluster membership and
cluster-level reference linkage are not verified. It is not admitted for
MDS training/evaluation.

## 4.2 Active Multi-News checkout

Prepared Multi-News JSONL contains 41,417 train, 5,240 validation, and 5,262
test rows. Exact overlap checks report zero intersecting train/validation,
train/test, and validation/test keys. The split manifest records file sizes,
row counts, and SHA-256 values. The Git object for `train.jsonl` in commit
`0f991ff5f0344ff145d9c9fe460e2324c0918549` is a 134-byte Git LFS pointer
declaring a 533,950,494-byte payload; the local hydrated file has that size
and its SHA-256 matches the LFS object ID. Validation/test checkout size
differences are recorded separately and reflect the configured Git line-ending
conversion. See `data/multinews/archive_checkout_reconciliation_20261223.json`.
Upstream files and authoritative license
evidence are absent; event-cluster semantics and cluster-gold linkage are
unverified. Therefore it fails the full provenance gate.

## 4.3 Optional single-document checks

CNN/DailyMail and Newsroom are optional single-document checks only. Their
frozen splits, license evidence, and evaluations are `Not Run`; neither is
presented as native multi-document evidence.

## 4.4 Baselines

The requested matrix is PEGASUS, BART, T5, PRIMERA, LED, BigBird-Pegasus,
and MARL-MDS. Full-test runs are `Not Run`. Pretrained model checkpoints
must pass local/network, license, adaptation, and hardware preflight before
loading; MARL-MDS has no trained checkpoint.

## 4.5 Hardware

Python 3.12.10 and PyTorch 2.15.0+cpu were observed. CUDA is unavailable,
GPU count is zero, and GPU VRAM is `N/A`; the execution mode is CPU-only.
Full SFT/RL and comparable baseline runs were not executed.""",
        "evaluation_metrics.md": """## 4.5 Evaluation measures and metric status

Repository code includes custom ROUGE-1/2/L/Lsum, optional BERTScore,
lexical coverage/redundancy/compression proxies, and paired bootstrap,
permutation, and Holm utilities. These implementations do not constitute
measured benchmark results. BERTScore, NLI/factuality, unsupported and
contradiction rates, broad coverage/diversity, robustness slices, efficiency
across models, confidence intervals, corrected tests, and human evaluation
are `Not Run` or `N/A`. The one-example BART ROUGE artifact is pilot-only.
Metric implementations/versions must be recorded with future predictions.""",
        "results.md": """# 5. Results

No full-test model benchmark, production SFT/RL, or A0-A7 ablation was
executed. The current gate blocks benchmark eligibility because data
provenance and cluster/gold linkage are unverified.

| Item | Measured result |
|---|---:|
| Multi-News split rows (train/validation/test) | 41,417 / 5,240 / 5,262 |
| Exact train/validation, train/test, validation/test overlap | 0 / 0 / 0 |
| Source provenance / license / cluster-gold verification | Not Run |
| Production SFT/RL and MARL-MDS checkpoint | Not Run / none |
| Full seven-model benchmark and A0-A7 | Not Run |
| BART ROUGE-1/2/L F1, one example | 0.2315 / 0.0583 / 0.1158 (pilot-only) |
| BERTScore, NLI/factuality, efficiency, statistics, human evaluation | Not Run |

The pilot values are historical one-example smoke metrics and are not
eligible as a validated MDS benchmark. No generalization, superiority, or
causal ablation claim is made.""",
        "ablation_study.md": """## 5.2 Ablation status

A0 (complete system), A1 (SFT-only/no RL), A2 (without Hamilton Packing),
A3 (without Cross-Document Aggregation), A4 (without generator RL), A5
(without factuality reward), A6 (without coverage reward), and A7 (without
redundancy penalty) are all `Not Run`. No valid training data, integrated
MARL checkpoint, component-switch protocol, or saved predictions are
available. KL sensitivity and independent-agent comparisons are separate
future analyses, not additional completed ablations.""",
        "statistical_analysis.md": """## 5.3 Statistical analysis status

Paired bootstrap CIs, paired significance tests, Holm correction, and
effect sizes are `Not Run`. Utilities exist, but no aligned, provenance-
verified prediction files are available for a model comparison.""",
        "qualitative_analysis.md": """## 5.4 Qualitative and human-evaluation status

One historical BART test example is available as pilot-only evidence. It
does not pass the current MDS provenance gate and is not presented as a
representative case study. Blinded human evaluation and inter-annotator
agreement are `Not Run`.""",
        "discussion.md": """# 6. Discussion

The source establishes a modular inference prototype and testable helper
interfaces, not an empirically validated MARL-MDS system. Multi-News exact
split overlap is zero, but this does not establish source authenticity,
license, cluster semantics, or cluster-level gold references. NewsSumm
remains the primary target but needs a verified cluster mapping. No
cooperative-RL benefit or comparative quality result was demonstrated.""",
        "limitations.md": """# 7. Limitations

- NewsSumm cluster membership and cluster-gold linkage are unverified.
- Multi-News source files and authoritative license evidence are absent.
- A1/A2 are heuristic; A3 has no SFT/RL checkpoint; the trainer is not wired
  end-to-end to the three inference agents.
- CUDA/GPU is unavailable; full training and comparable benchmark runs are
  `Not Run`.
- NLI/factuality and blinded human evaluation are `Not Run`.
- Exact overlap checks do not prove semantic deduplication.
- The roadmap PDF is absent from the workspace; exact required subsection
  alignment and journal style are therefore unverified.
- Author-specific metadata remains `[AUTHOR TO CONFIRM]`.""",
        "conclusion.md": """# 8. Conclusion

MARL-MDS is a prototype, not a validated MDS model. The next valid
experimental step is to verify the NewsSumm or Multi-News provenance,
license, event clusters, and cluster-level gold references; then freeze
the split, integrate and train the agents, and run a common seven-model
protocol before making performance claims.""",
        "data_availability.md": """# 9. Data and Code Availability

NewsSumm is described by Zenodo record 17670865 (DOI
10.5281/zenodo.17670865; CC BY 4.0). The checked-in workbook's cluster
structure and cluster-level gold linkage remain unverified. Multi-News
prepared split hashes, row counts, and sizes are in
`data/multinews/archive_checkout_reconciliation_20261223.json` and
`data/multinews/dataset_manifest.json`; the train entry in the Git commit is a
Git LFS pointer while the local train file is hydrated. Upstream files are not checked in
and source/license/cluster/gold provenance is unverified. Code is in the
repository. Aggregate exclusion counts survive in the prior manifest, but
row-level exclusion identities cannot be reconstructed because upstream
source files are unavailable; this reconciliation is `Not Run`. Optional
CNN/DailyMail and Newsroom checks are `Not Run` and scoped to single-document
summarization only. No trained MARL-MDS checkpoint is available.""",
        "ethics.md": """# 10. Declarations

## 10.1 Ethics

News content can contain errors, sensitive events, and publication bias.
Source attribution is not a factuality guarantee. Future use requires
verified dataset rights, privacy review where applicable, factual review,
and responsible presentation. Any human study requires prior ethics
review and informed consent; no human evaluation was run.""",
        "declarations.md": """## 10.2 Author and funding declarations

Authors and affiliations, including any CMU affiliation or relationship:
[AUTHOR TO CONFIRM]. Contributions: [AUTHOR TO CONFIRM]. Funding: [AUTHOR
TO CONFIRM]. Conflicts of interest: [AUTHOR TO CONFIRM]. AI usage:
[AUTHOR TO CONFIRM; state whether GPT-5.3 or any other generative-AI tool
was used and describe the scope; this audit does not assert GPT-5.3 use].
Ethics approval: [AUTHOR TO CONFIRM if human-subject work is later conducted].
Crossref lists Suvidha Foundation NGO as funder of the cited IndoSumm/CoheraText
prior work; this is not funding evidence for this submission. Crossref does not
record a GPT-5.3 or other AI-use statement for that prior paper. No affiliation
or author-specific disclosure is inferred from cited prior work.""",
    }


def references_bib() -> str:
    return r"""@misc{Lewis2020,
  title={BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension},
  author={Lewis, Mike and Liu, Yinhan and Goyal, Naman and Ghazvininejad, Marjan and Mohamed, Abdelrahman and Levy, Omer and Stoyanov, Ves and Zettlemoyer, Luke},
  year={2019},
  eprint={1910.13461},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}

@misc{Zhang2020,
  title={PEGASUS: Pre-training with Extracted Gap-sentences for Abstractive Summarization},
  author={Zhang, Jingqing and Zhao, Yao and Saleh, Mohammad and Liu, Peter J.},
  year={2019},
  eprint={1912.08777},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}

@article{Raffel2020,
  title={Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer},
  author={Raffel, Colin and Shazeer, Noam and Roberts, Adam and Lee, Katherine and Narang, Sharan and Matena, Michael and Zhou, Yanqi and Li, Wei and Liu, Peter J.},
  journal={Journal of Machine Learning Research},
  volume={21},
  number={140},
  pages={1--67},
  year={2020}
}

@article{Beltagy2020,
  title={Longformer: The Long-Document Transformer},
  author={Beltagy, Iz and Peters, Matthew E. and Cohan, Arman},
  journal={arXiv preprint arXiv:2004.05150},
  year={2020}
}

@article{Xiao2022,
  title={PRIMERA: Pyramid-based Masked Sentence Pre-training for Multi-document Summarization},
  author={Xiao, Wen and Beltagy, Iz and Carenini, Giuseppe and Cohan, Arman},
  journal={arXiv preprint arXiv:2110.08499},
  year={2022}
}

@article{Zaheer2020,
  title={Big Bird: Transformers for Longer Sequences},
  author={Zaheer, Manzil and Guruganesh, Guru and Dubey, Avinava and others},
  journal={arXiv preprint arXiv:2007.14062},
  year={2020}
}

@article{Schulman2017,
  title={Proximal Policy Optimization Algorithms},
  author={Schulman, John and Wolski, Filip and Dhariwal, Prafulla and Radford, Alec and Klimov, Oleg},
  journal={arXiv preprint arXiv:1707.06347},
  year={2017}
}

@inproceedings{Fabbri2019,
  title={Multi-News: A Large-Scale Multi-Document Summarization Dataset and Abstractive Hierarchical Model},
  author={Fabbri, Alexander R. and Li, Irene and She, Tianwei and Li, Suyi and Radev, Dragomir R.},
  booktitle={Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics},
  year={2019},
  pages={1074--1084}
}

@inproceedings{Lin2004,
  title={ROUGE: A Package for Automatic Evaluation of Summaries},
  author={Lin, Chin-Yew},
  booktitle={Text Summarization Branches Out},
  year={2004},
  pages={74--81}
}

@inproceedings{Devlin2019,
  title={BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding},
  author={Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina},
  booktitle={Proceedings of NAACL-HLT},
  year={2019},
  pages={4171--4186}
}

@misc{Motghare2025,
  title={NewsSumm: The World's Largest Human-Annotated Multi-Document News Summarization Dataset for Indian English},
  author={Motghare, Manish},
  publisher={Zenodo},
  year={2025},
  doi={10.5281/zenodo.17670865},
  note={Version 1.0.0; CC BY 4.0}
}

@article{MotghareAgarwalAgrawal2026,
  title={Summarizing India's News: IndoSumm and CoheraText for Multi-Document Abstractive Summarization},
  author={Motghare, Manish and Agarwal, Megha and Agrawal, Avinash},
  journal={IETE Technical Review},
  pages={1--20},
  year={2026},
  doi={10.1080/02564602.2026.2703143}
}
"""


def table_rows() -> list[dict[str, str]]:
    return [
        {"number": 1, "title": "Dataset roles and provenance", "status": "partial",
         "source": "configs/datasets.yaml"},
        {"number": 2, "title": "Multi-News archive/local split reconciliation", "status": "measured",
         "source": "data/multinews/archive_checkout_reconciliation_20261223.json"},
        {"number": 3, "title": "Existing summarization approaches", "status": "partial",
         "source": "docs/evaluation.md"},
        {"number": 4, "title": "Seven-model benchmark", "status": "Not Run",
         "source": "outputs/tables/model_configurations.csv"},
        {"number": 5, "title": "MARL-MDS architecture specifications", "status": "implemented_partially",
         "source": "docs/architecture.md"},
        {"number": 6, "title": "Agent-specific specifications", "status": "implemented_partially",
         "source": "docs/mathematical_formulation.md"},
        {"number": 7, "title": "Model hyperparameters", "status": "Not Run",
         "source": "configs/training_marl.yaml"},
        {"number": 8, "title": "RL configuration", "status": "Not Run",
         "source": "src/reinforcement_learning/ppo.py"},
        {"number": 9, "title": "Reward weights", "status": "Not Run",
         "source": "src/rewards/combined_reward.py"},
        {"number": 10, "title": "Training configuration", "status": "Not Run",
         "source": "reports/training_gate.md"},
        {"number": 11, "title": "Main ROUGE comparison", "status": "Not Run",
         "source": "reports/roadmap4/benchmark_report.json"},
        {"number": 12, "title": "Semantic comparison", "status": "Not Run",
         "source": "reports/roadmap4/benchmark_report.json"},
        {"number": 13, "title": "Factual consistency", "status": "Not Run",
         "source": "reports/roadmap4/benchmark_report.json"},
        {"number": 14, "title": "Content coverage", "status": "Not Run",
         "source": "reports/roadmap4/benchmark_report.json"},
        {"number": 15, "title": "Coherence and redundancy", "status": "Not Run",
         "source": "reports/roadmap4/benchmark_report.json"},
        {"number": 16, "title": "Computational efficiency", "status": "Not Run",
         "source": "reports/roadmap4/benchmark_report.json"},
        {"number": 17, "title": "Dataset-wise comparison", "status": "Not Run",
         "source": "reports/roadmap4/benchmark_report.json"},
        {"number": 18, "title": "A0-A7 ablation study", "status": "Not Run",
         "source": "reports/roadmap4/ablation_report.json"},
        {"number": 19, "title": "Statistical significance", "status": "Not Run",
         "source": "reports/statistical_analysis.md"},
        {"number": 20, "title": "Human evaluation", "status": "Not Run",
         "source": "src/evaluation/human_evaluation/annotation_protocol.md"},
        {"number": 21, "title": "Qualitative examples", "status": "pilot-only",
         "source": "reports/qualitative_analysis.md"},
        {"number": 22, "title": "Failure analysis", "status": "Not Run",
         "source": "reports/roadmap4/benchmark_report.json"},
        {"number": 23, "title": "Reproducibility configuration", "status": "partial",
         "source": "reports/environment.json"},
    ]


def latex_escape(text: str) -> str:
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#",
                    "{": r"\{", "}": r"\}"}
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def write_tables() -> None:
    rows = table_rows()
    import csv
    table_dir = PAPER / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    with (table_dir / "manuscript_tables.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("number", "title", "status", "source"))
        writer.writeheader()
        writer.writerows(rows)
    tex = "\\begin{tabular}{rllp{0.38\\linewidth}}\n"
    tex += "Table & Title & Status & Source\\\\\n"
    tex += "\\hline\n"
    for row in rows:
        tex += f"{row['number']} & {latex_escape(row['title'])} & {row['status']} & \\texttt{{{latex_escape(row['source'])}}}\\\\\n"
    tex += "\\end{tabular}\n"
    write(table_dir / "manuscript_tables.tex", tex)


def draw_architecture_figures() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    figure_dir = PAPER / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    def save(name: str, boxes: list[tuple[str, tuple[float, float, float, float]]],
             arrows: list[tuple[int, int]] = []) -> None:
        fig, axis = plt.subplots(figsize=(10, 5.5))
        axis.set_xlim(0, 10)
        axis.set_ylim(0, 6)
        axis.axis("off")
        positions = []
        for index, (label, box) in enumerate(boxes):
            x, y, width, height = box
            patch = FancyBboxPatch((x, y), width, height,
                                   boxstyle="round,pad=0.03,rounding_size=0.12",
                                   facecolor="#DCEAF7", edgecolor="#315A7D")
            axis.add_patch(patch)
            axis.text(x + width / 2, y + height / 2, label,
                      ha="center", va="center", fontsize=9, wrap=True)
            positions.append((x + width / 2, y + height / 2))
        for left, right in arrows:
            x1, y1 = positions[left]
            x2, y2 = positions[right]
            axis.annotate("", xy=(x2, y2), xytext=(x1, y1),
                          arrowprops={"arrowstyle": "->", "color": "#315A7D"})
        fig.tight_layout()
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(figure_dir / f"{name}.{suffix}", dpi=220)
        plt.close(fig)

    save("figure_1_overall_architecture", [
        ("Validated source\ncluster", (0.2, 2.2, 1.6, 1.6)),
        ("A1 Hamilton\nPacking", (2.5, 2.2, 1.6, 1.6)),
        ("A2 Cross-Document\nAggregation", (5.0, 2.2, 1.8, 1.6)),
        ("A3 Faithful\nGenerator", (7.6, 2.2, 1.6, 1.6)),
    ], [(0, 1), (1, 2), (2, 3)])
    save("figure_2_agent_communication", [
        ("A1: selected evidence", (0.5, 2.2, 2.2, 1.4)),
        ("A2: fused provenance", (3.9, 3.4, 2.2, 1.4)),
        ("A3: summary", (7.1, 2.2, 2.2, 1.4)),
    ], [(0, 1), (1, 2)])
    save("figure_3_hamilton_packing", [
        ("Sentences", (0.3, 2.2, 1.5, 1.4)),
        ("Salience", (2.2, 2.2, 1.5, 1.4)),
        ("Redundancy filter", (4.1, 2.2, 1.7, 1.4)),
        ("Token-budget policy", (6.5, 2.2, 2.0, 1.4)),
    ], [(0, 1), (1, 2), (2, 3)])
    save("figure_4_cross_document_aggregation", [
        ("Packed evidence", (0.3, 2.2, 1.7, 1.4)),
        ("Document-aware attention", (2.6, 2.2, 2.1, 1.4)),
        ("Entity/date alignment", (5.3, 2.2, 2.0, 1.4)),
        ("Fused provenance", (7.8, 2.2, 1.8, 1.4)),
    ], [(0, 1), (1, 2), (2, 3)])
    save("figure_5_faithful_generator", [
        ("Fused evidence", (0.4, 2.2, 1.8, 1.4)),
        ("Optional pretrained\nencoder-decoder", (3.0, 2.2, 2.2, 1.4)),
        ("Extractive fallback\n(if runtime unavailable)", (6.0, 2.2, 2.2, 1.4)),
    ], [(0, 1), (0, 2)])
    save("figure_6_rl_workflow", [
        ("Verified MDS gate", (0.2, 2.2, 1.8, 1.4)),
        ("Rollouts", (2.5, 2.2, 1.5, 1.4)),
        ("Rewards", (4.6, 2.2, 1.5, 1.4)),
        ("PPO/REINFORCE", (6.7, 2.2, 1.8, 1.4)),
        ("Checkpoint", (8.7, 2.2, 1.1, 1.4)),
    ], [(0, 1), (1, 2), (2, 3), (3, 4)])
    save("figure_7_reward_architecture", [
        ("ROUGE", (0.2, 3.6, 1.4, 1.2)),
        ("Semantic", (0.2, 2.2, 1.4, 1.2)),
        ("Factuality", (0.2, 0.8, 1.4, 1.2)),
        ("Coverage", (3.0, 3.6, 1.4, 1.2)),
        ("Redundancy", (3.0, 2.2, 1.4, 1.2)),
        ("Length", (3.0, 0.8, 1.4, 1.2)),
        ("Missing-component gate", (6.0, 2.2, 2.8, 1.4)),
    ], [(0, 6), (1, 6), (2, 6), (3, 6), (4, 6), (5, 6)])
    save("figure_8_end_to_end_pipeline", [
        ("Data gate", (0.2, 2.2, 1.4, 1.4)),
        ("A1", (2.0, 2.2, 1.2, 1.4)),
        ("A2", (3.8, 2.2, 1.2, 1.4)),
        ("A3", (5.6, 2.2, 1.2, 1.4)),
        ("Rewards", (7.3, 2.2, 1.4, 1.4)),
        ("RL update", (8.9, 2.2, 0.9, 1.4)),
    ], [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])


def build_latex() -> None:
    sections = section_files()
    body = []
    for name in ("abstract.md", "introduction.md", "related_work.md",
                 "problem_formulation.md", "proposed_architecture.md",
                 "reinforcement_learning.md", "experimental_setup.md",
                 "evaluation_metrics.md", "results.md", "ablation_study.md",
                 "statistical_analysis.md", "qualitative_analysis.md",
                 "discussion.md", "limitations.md", "conclusion.md",
                 "data_availability.md", "ethics.md", "declarations.md"):
        body.append(sections[name])
    write(PAPER / "manuscript" / "all_sections.md",
          "\n\n".join(body))

    abstract_latex = _markdown_to_latex(
        "\n".join(sections["abstract.md"].splitlines()[1:])
    )
    latex_body = "\n\n".join(
        _markdown_to_latex(sections[name])
        for name in ("introduction.md", "related_work.md",
                     "problem_formulation.md", "proposed_architecture.md",
                     "reinforcement_learning.md", "experimental_setup.md",
                     "evaluation_metrics.md", "results.md", "ablation_study.md",
                     "statistical_analysis.md", "qualitative_analysis.md",
                     "discussion.md", "limitations.md", "conclusion.md",
                     "data_availability.md", "ethics.md", "declarations.md")
    )

    main = r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage{amsmath}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{hyperref}
\usepackage{cite}
\usepackage{geometry}
\geometry{margin=1in}
\title{MARL-MDS: An Integrity-Gated Multi-Agent Summarization Prototype}
\author{[AUTHOR TO CONFIRM]}
\date{}
\begin{document}
\maketitle
"""
    main += "\\begin{abstract}\n" + abstract_latex + "\n\\end{abstract}\n"
    main += r"""
\section*{Keywords}
Multi-document summarization; reinforcement learning; multi-agent learning; factual consistency; evidence alignment; abstractive summarization

"""
    main += latex_body
    main += r"""
\bibliographystyle{plain}
\bibliography{references}
\end{document}
"""
    write(PAPER / "manuscript" / "main.tex", main)


def build_docx() -> None:
    try:
        from docx import Document
    except ImportError:
        write(PAPER / "manuscript" / "manuscript_build_status.md",
              "# DOCX status\n\nDOCX generation blocked: install `python-docx` from "
              "`requirements-publication.txt`, then rerun the builder.\n")
        return
    document = Document()
    document.add_heading(
        "MARL-MDS: An Integrity-Gated Multi-Agent Summarization Prototype",
        level=0,
    )
    sections = section_files()
    for name in ("abstract.md", "introduction.md", "related_work.md",
                 "problem_formulation.md", "proposed_architecture.md",
                 "reinforcement_learning.md", "experimental_setup.md",
                 "evaluation_metrics.md", "results.md", "ablation_study.md",
                 "statistical_analysis.md", "qualitative_analysis.md",
                 "discussion.md", "limitations.md", "conclusion.md",
                 "data_availability.md", "ethics.md", "declarations.md"):
        lines = sections[name].splitlines()
        index = 0
        while index < len(lines):
            line = lines[index]
            if line.strip().startswith("|"):
                rows = []
                while index < len(lines) and lines[index].strip().startswith("|"):
                    cells = [
                        cell.strip()
                        for cell in lines[index].strip().strip("|").split("|")
                    ]
                    if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                        rows.append(cells)
                    index += 1
                if rows:
                    table = document.add_table(rows=1, cols=len(rows[0]))
                    table.style = "Light Shading Accent 1"
                    for row_index, row in enumerate(rows):
                        cells = table.rows[0].cells if row_index == 0 else table.add_row().cells
                        for column_index, value in enumerate(row):
                            cells[column_index].text = value
                continue
            if line.startswith("# "):
                document.add_heading(line[2:], level=1)
            elif line.startswith("## "):
                document.add_heading(line[3:], level=2)
            elif line.startswith("### "):
                document.add_heading(line[4:], level=3)
            elif line.strip():
                document.add_paragraph(line)
            index += 1
    document.save(PAPER / "manuscript" / "manuscript.docx")


def build_checklists() -> None:
    write(PAPER / "documentation" / "evidence_manifest.md", evidence_manifest())
    write(PAPER / "documentation" / "citation_audit.md",
          """# Citation audit

- BART: arXiv 1910.13461 verified through arXiv.
- PEGASUS: arXiv 1912.08777 verified through arXiv.
- T5: arXiv 1910.10683 / JMLR 21.
- LED: arXiv 2004.05150.
- PRIMERA: arXiv 2110.08499 verified through arXiv.
- BigBird: arXiv 2007.14062 verified through arXiv.
- PPO: arXiv 1707.06347 verified through arXiv.
- Multi-News: arXiv 1906.01749 verified through arXiv.
- NewsSumm: Zenodo record 17670865, DOI 10.5281/zenodo.17670865.
- IndoSumm/CoheraText: IETE Technical Review DOI 10.1080/02564602.2026.2703143.
  Crossref lists authors Manish Motghare, Megha Agarwal, and Avinash Agrawal,
  affiliations Nagpur University and Stanford University, and Suvidha Foundation
  NGO as a funder. These are metadata for prior work only, not MARL-MDS results
  or this submission's affiliations/funding. Crossref has no AI-use declaration;
  present-project GPT-5.3 use remains [AUTHOR TO CONFIRM].
- ROUGE: Lin 2004, Text Summarization Branches Out.

NewsSumm metadata and the local workbook checksum do not establish native event
clusters or cluster-level gold linkage. Prior-paper affiliations and funder are
not transferred to this manuscript's authors/project.
""")
    write(PAPER / "documentation" / "scientific_integrity_report.md",
          evidence_manifest())
    write(PAPER / "documentation" / "manuscript_checklist.md",
          """# Manuscript checklist

- [x] Evidence audit complete
- [x] No fabricated experimental result
- [x] Dataset limitation stated
- [x] Training block stated
- [x] Baseline status stated
- [x] Ablation status stated
- [ ] External target journal guidelines selected
- [ ] Human evaluation completed
- [ ] Live baseline experiments completed
- [ ] LaTeX compiler validation completed
""")
    write(PAPER / "documentation" / "reproducibility_checklist.md",
          """# Reproducibility checklist

- [x] Dataset source and workbook SHA-256 recorded
- [x] Python version recorded
- [x] Training gate recorded
- [x] Baseline checkpoint names recorded
- [x] Split contamination check recorded
- [x] Runtime measured; PyTorch/Transformers available
- [x] CPU-only mode recorded; CUDA unavailable, zero GPUs, VRAM N/A
- [ ] Model checkpoints verified
- [ ] Predictions saved for every model
- [ ] Statistical tests run on measured pairs
- [ ] Human evaluation completed
- [ ] Exact roadmap subsection alignment; source roadmap PDF unavailable in workspace
""")
    write(PAPER / "documentation" / "journal_submission_checklist.md",
          """# Journal submission checklist

The manuscript is journal-neutral at present and does not claim compliance
with a specific publisher. Select a target journal before final submission,
then verify current word limits, anonymization, figure resolution, reference
style, data availability and ethics requirements.

- [ ] Target journal selected
- [ ] Author guidelines verified
- [ ] Author names and affiliations supplied
- [ ] Funding/conflicts supplied
- [ ] Live results added
- [ ] LaTeX compiled
""")
    write(PAPER / "documentation" / "figure_status.md",
          """# Figure status

Eight architecture/workflow figures were generated in PNG, PDF and SVG:

1. Overall MARL-MDS architecture
2. Three-agent communication
3. Hamilton Packing Agent
4. Cross-document Aggregation Agent
5. Faithful Generator Agent
6. RL training workflow
7. Multi-objective reward architecture
8. End-to-end training pipeline

The eight figures are design/workflow illustrations, not empirical results.
Experimental figures for training curves, ROUGE, semantic similarity,
factuality, coverage, efficiency, ablations and confidence intervals are
`Not Run` because measured result arrays do not exist. Roadmap-planned figures
not represented by these eight design diagrams remain `Not Run`; see
`outputs/figures/roadmap4_figure_status.json`. The design diagrams are stored
under `paper/figures/`. Seven existing plots under `outputs/figures/` are
descriptive NewsSumm workbook-audit figures, not model results; their provenance
is the local dataset audit and native cluster verification remains `Not Run`.
""")
    write(ROOT / "outputs" / "figures" / "roadmap4_figure_status.json",
          json.dumps({
              "generated_at": "2026-12-23",
              "design_figures": [
                  {
                      "figure": index,
                      "file": f"paper/figures/figure_{index}_{stem}.png",
                      "status": "supplementary_design_illustration",
                      "empirical": False,
                  }
                  for index, stem in enumerate((
                      "overall_architecture", "agent_communication",
                      "hamilton_packing", "cross_document_aggregation",
                      "faithful_generator", "rl_workflow",
                      "reward_architecture", "end_to_end_pipeline",
                  ), start=1)
              ],
              "roadmap_planned_empirical_figures": {
                  "training_curves": "Not Run",
                  "quality_metrics": "Not Run",
                  "factuality": "Not Run",
                  "coverage_efficiency": "Not Run",
                  "ablation_and_confidence_intervals": "Not Run",
              },
              "dataset_descriptive_audit_figures": {
                  "dataset": "NewsSumm",
                  "scope": "descriptive workbook audit; not model evaluation",
                  "source": "reports/data_audit.json",
                  "generator": "src/dataset_statistics.py",
                  "status": "measured_descriptive_only",
                  "native_event_cluster_verification": "Not Run",
                  "supports_model_quality_claims": False,
                  "files": [
                      "outputs/figures/article_length_distribution.png",
                      "outputs/figures/articles_by_category.png",
                      "outputs/figures/articles_by_newspaper.png",
                      "outputs/figures/articles_by_publication_year.png",
                      "outputs/figures/duplicate_record_distribution.png",
                      "outputs/figures/missing_value_distribution.png",
                      "outputs/figures/summary_length_distribution.png",
                  ],
              },
              "reason": (
                  "No provenance-eligible measured predictions or training runs "
                  "exist; no empirical charts are generated."
              ),
          }, indent=2))
    write(PAPER / "supplementary_material" / "README.md",
          """# Supplementary material

This supplement contains no measured experimental supplement. It includes
the human annotation protocol, evidence manifest, blocked benchmark report,
ablation status, reproducibility manifest and figure/table status.
- [ ] DOCX compatibility reviewed
""")


def main() -> None:
    for name, text in section_files().items():
        write(PAPER / "manuscript" / "sections" / name, text)
    write(PAPER / "manuscript" / "references.bib", references_bib())
    write_tables()
    draw_architecture_figures()
    build_latex()
    build_docx()
    build_checklists()
    print(json.dumps({
        "paper_directory": str(PAPER),
        "sections": len(section_files()),
        "major_sections": 10,
        "tables": len(table_rows()),
        "architecture_figures": 8,
        "latex_source": str(PAPER / "manuscript" / "main.tex"),
        "docx_status": (
            "generated" if (PAPER / "manuscript" / "manuscript.docx").exists()
            else "blocked_missing_python_docx"
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
