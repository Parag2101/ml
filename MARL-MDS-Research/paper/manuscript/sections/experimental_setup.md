# 6. Experimental Setup

## 6.1 NewsSumm

Agent 1 found 348,766 workbook rows and no verified event clusters.
Agent 4 measured 34,553 test rows, one document per row, 343.065551
average source words and 98.245681 average reference words. Exact
train/test overlap is 13 and validation/test overlap is 2.

## 6.2 External datasets

CNN/DailyMail, Newsroom and Multi-News were not locally available as
verified official splits. Their status remains `not_accessed`.

## 6.3 Baselines

Candidate baselines are BART, PEGASUS, T5, LED, PRIMERA and
BigBird-Pegasus. Checkpoint names and context limits are recorded in
`outputs/tables/model_configurations.csv`, but parameter counts and loads
remain unverified.

## 6.4 Hardware

Python 3.12.10 was used. PyTorch and Transformers were not installed,
and no NVIDIA GPU was detected. No fair inference benchmark can be
claimed under these conditions.