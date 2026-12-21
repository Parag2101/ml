# 1. Introduction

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
comparison was executed.