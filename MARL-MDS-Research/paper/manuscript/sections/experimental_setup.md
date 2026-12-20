# 6. Experimental Setup

## 6.1 NewsSumm

The workbook contains 348,766 rows and has no verified event clusters.
Its records are single-document and are not used as MDS data.

## 6.2 Prepared Multi-News files

The checked-in prepared files contain 41,417 train, 5,240 validation and
5,262 test rows. All train and validation rows pass the MDS schema gate;
the exact train/validation, train/test and validation/test overlap counts
are zero. The manifest identifies Hugging Face `alexfabbri/multi_news` as
the source, but the upstream files needed to reproduce this preparation
are absent from the workspace. Source authenticity has therefore not
been independently reverified. No training was run.

## 6.3 Baselines

Candidate baselines are BART, PEGASUS, T5, LED, PRIMERA and
BigBird-Pegasus. Checkpoint names and context limits are recorded in
`outputs/tables/model_configurations.csv`. A single BART smoke prediction
was measured; no full-test comparison was run, and all baseline score
cells remain `NOT RUN`.

## 6.4 Hardware

Python 3.12.10, PyTorch 2.15.0+cpu and Transformers were available.
CUDA was unavailable and execution used CPU; GPU memory and GPU throughput
were not measured.