# 4. Experimental Protocol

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
row counts, and SHA-256 values. Upstream files and authoritative license
evidence are absent; event-cluster semantics and cluster-gold linkage are
unverified. Therefore it fails the full provenance gate.

## 4.3 Baselines

The requested matrix is PEGASUS, BART, T5, PRIMERA, LED, BigBird-Pegasus,
and MARL-MDS. Full-test runs are `Not Run`. Pretrained model checkpoints
must pass local/network, license, adaptation, and hardware preflight before
loading; MARL-MDS has no trained checkpoint.

## 4.4 Hardware

Python 3.12.10 and PyTorch 2.15.0+cpu were observed. CUDA is unavailable,
GPU count is zero, and GPU VRAM is `N/A`; the execution mode is CPU-only.
Full SFT/RL and comparable baseline runs were not executed.