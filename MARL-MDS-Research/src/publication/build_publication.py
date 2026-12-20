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


DATASET = {
    "articles": 348766,
    "reference_summaries": 348760,
    "verified_clusters": 0,
    "test_examples": 34553,
    "test_documents_per_example": 1.0,
    "test_average_source_words": 343.06555147165227,
    "test_average_reference_words": 98.24568054872225,
}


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
    in_itemize = False
    in_math = False
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped == r"\[":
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
        if stripped.startswith("|"):
            table_rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                    table_rows.append(cells)
                index += 1
            if in_itemize:
                output.append("\\end{itemize}")
                in_itemize = False
            output.append(_markdown_table_to_latex(table_rows))
            continue
        if not stripped:
            if in_itemize:
                output.append("\\end{itemize}")
                in_itemize = False
        elif stripped.startswith("# "):
            output.append(f"\\section{{{_inline_to_latex(stripped[2:])}}}")
        elif stripped.startswith("## "):
            output.append(f"\\subsection{{{_inline_to_latex(stripped[3:])}}}")
        elif stripped.startswith("### "):
            output.append(f"\\subsubsection{{{_inline_to_latex(stripped[4:])}}}")
        elif stripped.startswith("- "):
            if not in_itemize:
                output.append("\\begin{itemize}")
                in_itemize = True
            output.append(f"\\item {_inline_to_latex(stripped[2:])}")
        else:
            if in_itemize:
                output.append("\\end{itemize}")
                in_itemize = False
            output.append(_inline_to_latex(stripped))
        index += 1
    if in_itemize:
        output.append("\\end{itemize}")
    return "\n\n".join(output)


def evidence_manifest() -> str:
    return """# Consolidated evidence manifest

| Paper claim | Evidence source | Status |
|---|---|---|
| NewsSumm release is 348,766 rows with 348,760 non-empty summaries | `reports/data_audit.md`; `reports/data_audit.json` | Measured |
| NewsSumm has no explicit event/cluster identifiers or verified MDS clusters | `reports/cluster_validation.md`; `reports/mds_suitability.md` | Measured |
| NewsSumm split is single-document and unsuitable for MDS; historical generated row counts vary | `reports/04_dataset_audit.md`; `reports/cluster_validation.md` | Measured limitation |
| Historical NewsSumm split scan found 13 train/test, 2 validation/test and 8 train/validation intersecting keys | `reports/04_dataset_audit.md` | Historical |
| Agent 3 ran no training and produced no SFT/RL checkpoint | `reports/training_gate.md`; `outputs/training/sft/training_blocked.json` | Measured |
| Prepared Multi-News files pass the structural and exact-overlap gate; upstream provenance is not independently verified | `data/multinews/dataset_manifest.json`; `reports/evidence/data_integrity_2026-12-20/training_gate.json` | Measured structural gate |
| Prepared Multi-News exact train/validation, train/test and validation/test overlap is zero | `reports/evidence/data_integrity_2026-12-20/training_gate.json` | Measured |
| PyTorch and Transformers are installed; CUDA is unavailable and CPU is selected | `reports/evidence/data_integrity_2026-12-20/training_gate.json` | Measured |
| A1 is a deterministic budgeted packing baseline with actor-critic-compatible actions | `src/agents/hamilton_packing/selection_policy.py`; `docs/mathematical_formulation.md` | Implemented |
| A2 uses cross-document attention, exact entity alignment and unresolved contradiction candidates | `src/agents/cross_document/`; `docs/mathematical_formulation.md` | Implemented |
| A3 has an optional pretrained backbone and explicit extractive fallback | `src/agents/faithful_generator/`; `outputs/pilot/run_manifest.json` | Implemented |
| PPO, REINFORCE, actor-critic and GAE interfaces exist but received no real data | `src/reinforcement_learning/`; `reports/training_gate.md` | Implemented but unexecuted |
| Reward weights are 0.30 ROUGE, 0.20 semantic, 0.25 factuality, 0.15 coverage, 0.05 redundancy and 0.05 length | `src/rewards/combined_reward.py` | Implemented as an interface/config; not measured |
| One BART smoke prediction has a measured ROUGE score; no full-test baseline comparison was run | `reports/multinews/benchmark_report.json`; `reports/baseline_results.csv` | Pilot only; full-test Not Run |
| BERTScore, source-grounded factuality, paired bootstrap, multiple-comparison correction and ablations were not run | `reports/baseline_results.csv`; `reports/ablation_results.csv`; `reports/statistical_analysis.md` | Not Run |
| Human evaluation remains pending | `src/evaluation/human_evaluation/annotation_protocol.md` | Pending |

## Claim boundary

Implementation status and experimental status are deliberately separated.
Architecture and interfaces are supported by source code. Experimental
performance is supported only by measured run artifacts. There is no full-test
MARL-MDS result or comparative baseline result; the one-example BART smoke is not
a benchmark.
"""


def section_files() -> dict[str, str]:
    return {
        "abstract.md": """# Abstract

This manuscript describes MARL-MDS, an integrated architecture for
multi-document abstractive summarization with a Hamilton Packing Agent,
a cross-document aggregation Agent and a Faithful Generator Agent.
The repository implements deterministic evidence packing, exact entity
alignment, cross-document attention, fallback generation, PPO/REINFORCE
actor-critic interfaces, reward components and data gates. NewsSumm is a
single-document dataset without verified event clusters. Separate prepared
Multi-News JSONL files contain 41,417 train, 5,240 validation and 5,262 test
rows and pass structural and exact-overlap checks; however, their upstream
source files are absent, so provenance was not independently reverified.
No production SFT/RL training or full-test comparison was run. One BART
test-example smoke prediction and ROUGE scores are saved, but are not a
benchmark. No claim of improved quality, factuality or efficiency is made.
The work is an architecture and integrity-gate prototype, not an
experimentally established MARL-MDS system.

**Keywords:** multi-document summarization; reinforcement learning;
multi-agent learning; factual consistency; evidence alignment;
abstractive summarization""",
        "introduction.md": """# 1. Introduction

## 1.1 Background

Automatic summarization condenses source information while preserving
content and readability. Multi-document summarization adds the need to
select evidence across articles, reconcile shared and conflicting claims,
retain provenance and produce a coherent abstractive summary.

## 1.2 Evidence from this repository

NewsSumm is suitable for article-summary experimentation only as released.
It contains no verified event identifiers or cluster-level reference
summaries. Separate prepared Multi-News JSONL files pass the local
multi-document schema and exact-overlap gates, but upstream source files
are absent and provenance was not independently reverified. Neither dataset
status is treated as evidence of trained-model quality.

## 1.3 Research objectives

The architecture was implemented as an explicit sequential pipeline.
It is designed to permit future verified MDS training, not to claim that
training or evaluation has occurred. The research objective is to provide
a scientifically bounded framework for evidence selection, cross-document
fusion, faithful generation and cooperative policy optimization.

## 1.4 Contributions

The implemented contributions are:

1. a structural multi-document eligibility and split-contamination gate;
2. deterministic, provenance-preserving A1 packing;
3. exact cross-document entity and temporal alignment;
4. optional generator fallback with explicit limitations;
5. PPO, GAE, REINFORCE, actor-critic, KL and checkpoint interfaces;
6. a missing-component reward policy that refuses fabricated scores;
7. a benchmark execution gate and split-contamination detector; and
8. reproducible evidence manifests, tables and human-evaluation protocol.

No experimental contribution is claimed because no training or model
comparison was executed.""",
        "related_work.md": """# 2. Related Work

Encoder-decoder summarization systems provide important baselines. BART
uses denoising sequence-to-sequence pretraining [Lewis2020]; PEGASUS uses
gap-sentence generation [Zhang2020]; T5 formulates language tasks as text
generation [Raffel2020]. LED and BigBird address long-document context
through more efficient attention [Beltagy2020,Zaheer2020]. PRIMERA provides
multi-document pretraining by entity-based sentence masking [Xiao2022].
Multi-News is a verified multi-document dataset with explicit source groups
[Fabbri2019], unlike the released NewsSumm schema.

PPO is a clipped policy-gradient method for stable language or control
optimization [Schulman2017]. However, the repository implements PPO
interfaces only; it does not include a completed training run. The
contribution therefore is architectural and methodological rather than an
established empirical advance.""",
        "problem_formulation.md": """# 3. Problem Formulation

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
        "proposed_architecture.md": """# 4. Proposed MARL-MDS Architecture

## 4.1 A1 Hamilton Packing

A1 segments sentences, estimates salience, filters redundancy and
applies a budget-aware greedy policy. The deterministic policy is in
`src/agents/hamilton_packing/selection_policy.py`.

## 4.2 A2 Cross-Document Aggregation

A2 aligns normalized entity surface forms, preserves publication-date
features and computes cross-document attention. Numeric disagreements
and different dates are retained as unresolved candidates.

## 4.3 A3 Faithful Generator

A3 optionally loads an encoder-decoder checkpoint and generates a
summary. If no model runtime is available, it uses an explicitly labeled
extractive fallback. The pilot output is not RL training or abstractive
model performance.""",
        "reinforcement_learning.md": """# 5. Reinforcement Learning Framework

The Agent 3 module implements PPO, REINFORCE, actor-critic, GAE,
discounted returns, action masking, checkpoint/RNG recovery and
shared/local reward mixing. The PPO configuration sets
`clip_epsilon=0.2`, `value_coefficient=0.5`,
`entropy_coefficient=0.01`, `kl_coefficient=0.02`, and
`max_gradient_norm=0.5`.

The reward interface defines weights of 0.30 ROUGE, 0.20 semantic,
0.25 factuality, 0.15 coverage, 0.05 redundancy and 0.05 length.
It refuses to compute a combined reward if a required component is missing.
Thus no weight combination is presented as an observed experimental result.

No RL checkpoint exists, no epoch or episode was completed, and the
training gate has not led to training. Prepared Multi-News data passes
structural checks, but source provenance is not independently verified.""",
        "experimental_setup.md": """# 6. Experimental Setup

## 6.1 NewsSumm

NewsSumm contains 348,766 workbook rows and no verified event clusters.
Its records are single-document; it is not used as MDS data.

## 6.2 Prepared Multi-News files

The checked-in prepared files contain 41,417 train, 5,240 validation and
5,262 test rows. All train and validation rows pass the MDS schema gate;
exact overlap counts are zero for train/validation, train/test and
validation/test. The manifest identifies Hugging Face
`alexfabbri/multi_news`, but upstream files needed to reproduce this
preparation are absent. Provenance has not been independently reverified.
No training was run.

## 6.3 Baselines

Candidate baselines are BART, PEGASUS, T5, LED, PRIMERA and
BigBird-Pegasus. Checkpoint names and context limits are recorded in
`outputs/tables/model_configurations.csv`. A single BART smoke prediction
was measured; no full-test comparison was run and full-test score cells
remain `NOT RUN`.

## 6.4 Hardware

Python 3.12.10, PyTorch 2.15.0+cpu and Transformers were available.
CUDA was unavailable and execution used CPU; GPU memory and GPU throughput
were not measured.""",
        "evaluation_metrics.md": """# 7. Evaluation Metrics

ROUGE-n precision, recall and F1 and ROUGE-L are implemented over
case-folded word tokens. BERTScore and embedding similarity are optional
and were not measured in the current run. The BERTScore package is installed,
but no BERTScore evaluation was executed.
Factuality, entity, event, key-fact and numerical-fact coverage require
validated evaluator implementations. Coherence, redundancy, repetition,
compression ratio and readability are clearly defined proxies and are not
evidence of human judgment.

Statistical utilities implement paired percentile bootstrap, paired
permutation testing, Holm-Bonferroni correction and paired Cohen's dz.
No p-value or confidence interval is reported without aligned predictions.""",
        "results.md": """# 8. Results

No full-test model benchmark was executed. One BART test-example smoke
prediction is recorded separately and must not be interpreted as a
comparative result.

| Item | Result |
|---|---|
| Prepared Multi-News rows (train/validation/test) | 41,417 / 5,240 / 5,262 |
| Multi-News schema gate | Eligible; upstream provenance not independently reverified |
| Exact train/validation, train/test, validation/test overlap | 0 / 0 / 0 |
| Production SFT/RL training and checkpoints | NOT RUN / none |
| BART smoke, N=1, ROUGE-1/2/L F1 | 0.2315 / 0.0583 / 0.1158 |
| BART smoke latency / input truncated | 25.13 s / yes |
| Full-test baseline comparison, BERTScore, factuality, ablations and significance | NOT RUN |

The pilot prediction is saved in `reports/multinews/predictions/bart.jsonl`;
its source is `reports/multinews/benchmark_report.json`. No quality or
generalization claim should be inferred from this one example.""",
        "ablation_study.md": """# 9. Ablation Study

Ablation configurations for A1, A2, A3, RL, factuality, coverage,
redundancy, KL and independent agents are specified, but no controlled
retraining was performed. All ablations are `NOT RUN`; no performance
values are reported.""",
        "statistical_analysis.md": """# 10. Statistical Analysis

Paired bootstrap, permutation, Holm-Bonferroni and paired Cohen's dz
implementations exist. They cannot be applied to a performance comparison
until every model produces predictions on exactly the same valid test
examples.""",
        "qualitative_analysis.md": """# 11. Qualitative Analysis

One BART test-example prediction is saved as a smoke artifact; there is no
full prediction set or multi-model qualitative comparison. The repository
does not present this example as a benchmark.""",
        "discussion.md": """# 12. Discussion

The strongest defensible result is that a mature-looking MDS pipeline
cannot be treated as experimentally established on NewsSumm. The
architecture separation of packing, aggregation and generation is
engineered and testable, but no cooperative-RL benefit was demonstrated.

The current prepared Multi-News scan found zero exact overlap across split
pairs, while independent upstream provenance and near-duplicate leakage
remain unverified. Historical NewsSumm overlap findings apply only to that
single-document dataset.""",
        "limitations.md": """# 13. Limitations

- The NewsSumm release lacks verified MDS clusters.
- Agent 3 has no trained checkpoint.
- PyTorch, Transformers and GPU tooling are unavailable.
- External datasets were not independently licensed or split-verified.
- Factuality evaluators are absent.
- The exact contamination detector reports normalized source-text and
  example-ID overlap but does not detect all semantic near-duplicates.
- Human evaluation remains pending.
- Baseline parameter counts and loadability were not verified.
- No claim of publication to a named journal can be made until journal
  author guidelines are selected.""",
        "conclusion.md": """# 14. Conclusion

MARL-MDS currently constitutes a reproducible architectural and
training-interface framework, not a validated multi-document
summarization model. Future work must begin with a verified MDS dataset,
train and checkpoint all components, validate all baselines in a common
environment, isolate held-out test data and run paired statistical
analysis before claiming experimental improvement.""",
        "data_availability.md": """# 15. Data and Code Availability

NewsSumm is sourced from Zenodo record 17670865, version 1.0.0,
under CC BY 4.0. The repository retains the original workbook unchanged.
Implementation and report paths are listed in the evidence manifest.
No trained model checkpoint is available.""",
        "ethics.md": """# 16. Ethical Considerations

The project does not treat source provenance as a guaranteed factuality
guarantee. Summaries require source attribution, factual review and
responsible presentation. Dataset licensing and news-source rights must
be respected. Human annotation requires informed consent and safe data
handling if the protocol is conducted.""",
        "declarations.md": """# 17. Declarations

Author affiliations, funding, conflicts of interest and individual
contributions were not supplied and are therefore not asserted.
Generative-AI assistance does not replace author responsibility for
scientific review.""",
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
"""


def table_rows() -> list[dict[str, str]]:
    return [
        {"number": 1, "title": "Dataset characteristics", "status": "measured",
         "source": "reports/benchmark_report.json"},
        {"number": 2, "title": "Dataset preprocessing and split statistics", "status": "measured",
         "source": "reports/data_audit.md"},
        {"number": 3, "title": "Existing summarization approaches", "status": "literature_only",
         "source": "docs/evaluation.md"},
        {"number": 4, "title": "Six baseline architectures", "status": "configuration_only",
         "source": "outputs/tables/model_configurations.csv"},
        {"number": 5, "title": "Proposed MARL-MDS architecture specifications", "status": "implemented",
         "source": "docs/architecture.md"},
        {"number": 6, "title": "Agent-specific specifications", "status": "implemented",
         "source": "docs/mathematical_formulation.md"},
        {"number": 7, "title": "Model hyperparameters", "status": "configured_not_trained",
         "source": "configs/training_marl.yaml"},
        {"number": 8, "title": "RL configuration", "status": "implemented_not_executed",
         "source": "src/reinforcement_learning/ppo.py"},
        {"number": 9, "title": "Reward weights", "status": "implemented_not_measured",
         "source": "src/rewards/combined_reward.py"},
        {"number": 10, "title": "Training configuration", "status": "blocked",
         "source": "reports/training_gate.md"},
        {"number": 11, "title": "Main ROUGE comparison", "status": "blocked",
         "source": "reports/benchmark_report.json"},
        {"number": 12, "title": "Semantic comparison", "status": "blocked",
         "source": "reports/benchmark_report.json"},
        {"number": 13, "title": "Factual consistency", "status": "blocked",
         "source": "reports/benchmark_report.json"},
        {"number": 14, "title": "Content coverage", "status": "blocked",
         "source": "reports/benchmark_report.json"},
        {"number": 15, "title": "Coherence and redundancy", "status": "blocked",
         "source": "reports/benchmark_report.json"},
        {"number": 16, "title": "Computational efficiency", "status": "blocked",
         "source": "reports/reproducibility_report.json"},
        {"number": 17, "title": "Dataset-wise comparison", "status": "blocked",
         "source": "reports/benchmark_report.json"},
        {"number": 18, "title": "Ablation study", "status": "blocked",
         "source": "reports/ablation_report.json"},
        {"number": 19, "title": "Statistical significance", "status": "blocked",
         "source": "reports/statistical_analysis.md"},
        {"number": 20, "title": "Human evaluation", "status": "pending",
         "source": "src/evaluation/human_evaluation/annotation_protocol.md"},
        {"number": 21, "title": "Qualitative examples", "status": "blocked",
         "source": "reports/qualitative_analysis.md"},
        {"number": 22, "title": "Failure analysis", "status": "blocked",
         "source": "reports/benchmark_report.json"},
        {"number": 23, "title": "Reproducibility configuration", "status": "measured",
         "source": "reports/reproducibility_report.json"},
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

    latex_body = "\n\n".join(
        _markdown_to_latex(sections[name])
        for name in ("abstract.md", "introduction.md", "related_work.md",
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
\usepackage{geometry}
\geometry{margin=1in}
\title{MARL-MDS: A Multi-Agent Reinforcement Learning Framework for Factual, Coherent and Coverage-Aware Multi-Document Abstractive Summarization}
\author{Manuscript assembled from reproducible repository evidence}
\date{}
\begin{abstract}
This manuscript describes an implemented architecture and training-interface framework, while explicitly withholding experimental claims until verified MDS data and trained checkpoints exist.
\end{abstract}
\begin{document}
\maketitle
"""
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
        "MARL-MDS: A Multi-Agent Reinforcement Learning Framework for "
        "Factual, Coherent and Coverage-Aware Multi-Document Abstractive Summarization",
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
- ROUGE: Lin 2004, Text Summarization Branches Out.

Repository-local references are preferred over uncited performance claims.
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
- [ ] PyTorch/Transformers runtime installed
- [ ] GPU/CUDA hardware measured
- [ ] Model checkpoints verified
- [ ] Predictions saved for every model
- [ ] Statistical tests run on measured pairs
- [ ] Human evaluation completed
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

Experimental figures for training curves, ROUGE, semantic similarity,
factuality, coverage, efficiency, ablations and confidence intervals are
not generated because measured result arrays do not exist.
""")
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
