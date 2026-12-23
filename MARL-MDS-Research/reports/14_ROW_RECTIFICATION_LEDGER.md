# Roadmap 3 Resolution Ledger

Audit date: 2026-12-21. The Roadmap 3 PDF was not present in the workspace; exact
roadmap subsection-by-subsection verification is therefore unavailable. This
ledger tracks the 14 requested discrepancies in five groups. `Pass` means the
workspace check completed; it does not imply a dataset-backed result unless
explicitly stated.

| Group / row | Files changed or checked | Verification | Status and remaining blocker |
|---|---|---|---|
| 1.1 Dataset roles | `configs/datasets.yaml`, `README.md`, `SUBMISSION_OVERVIEW.md`, generated manuscript | Dataset configuration and manuscript review | **Pass** — NewsSumm is identified as roadmap-primary; prepared Multi-News is separate; CNN/DailyMail and Newsroom are optional single-document checks and `Not Run`. |
| 1.2 Source, cluster, and gold provenance | `src/training/provenance.py`, `src/evaluation/inference.py`, `tests/test_provenance_gate.py`, dataset manifests, active gates | `pytest -q tests/test_provenance_gate.py tests/test_evaluation_pipeline.py`; `python src/training/train_sft.py --config configs/training_sft.yaml` | **Partial** — hard gate fails closed; upstream Multi-News source files, authoritative license evidence, native event-cluster validation, and cluster-level gold linkage are unavailable. NewsSumm workbook cluster/gold linkage is also unverified. |
| 1.3 Split counts and checksums | `data/multinews/dataset_manifest.json`, `data/raw/download_manifest.json` | Manifest SHA-256/count/size entries; split contamination gate | **Pass for local bytes** — train 41,417 / 533,950,494 bytes; validation 5,240 / 70,160,959 bytes; test 5,262 / 67,542,136 bytes. The reported 134-byte ZIP listing is not reproducible: no ZIP is present. Hashes prove local integrity, not upstream authenticity. |
| 2.1 Model identity | `README.md`, `SUBMISSION_OVERVIEW.md`, `docs/architecture.md`, `src/publication/build_publication.py`, paper outputs | Search and generated manuscript review | **Pass** — MARL-MDS is current identity; SAGE-MDS RL and CoheraText-RL appear only as lineage aliases. |
| 2.2 Repository layout and roadmap map | `docs/architecture.md`, `docs/module_to_roadmap.md`, README directory map | `python -m compileall -q src tests`; docs review | **Pass** — documentation reflects the nested `src/` layout and feature gates. |
| 2.3 A1/A2/A3 and trainer wiring | `src/agents/hamilton_packing/agent.py`, `src/agents/cross_document/`, `src/agents/faithful_generator/`, `src/coordination/orchestrator.py`, `src/training/smoke_test.py`, tests | Focused agent/integration tests and deterministic fixture smoke | **Partial** — A1 compression telemetry and A2 tensor/text flow are tested. Production cooperative-policy training, KL/SFT anchoring, PD-RoPE, and self-healing decoding remain unimplemented or gated; no trained MARL-MDS checkpoint exists. |
| 3.1 Seven-model evaluation | `src/evaluation/run_evaluation.py`, `src/evaluation/model_loader.py`, current benchmark report and model matrix | Current benchmark-gate command and report | **Not Run** — all comparable full-test runs are blocked by unverified dataset provenance; five external checkpoints are unavailable offline, BART has only a pilot artifact, and MARL-MDS has no checkpoint. |
| 3.2 A0–A7, sensitivity, statistics, and human evaluation | `src/evaluation/ablation/run_ablation.py`, `src/evaluation/analyze_saved_predictions.py`, `src/evaluation/human_evaluation/` | Focused analyzer tests; ablation status report | **Partial** — saved JSONL/CSV input and paired bootstrap/permutation/Holm analysis are wired behind provenance gates. A0–A7, sweeps, corrected model comparisons, and blinded human evaluation remain `Not Run`. |
| 3.3 Metrics breadth | `src/evaluation/analyze_saved_predictions.py`, `src/evaluation/metrics/` | Saved-prediction analyzer tests and emitted metric metadata | **Partial** — ROUGE-1/2/L/Lsum, deterministic lexical/coverage/redundancy/compression proxies, and available latency/throughput fields are implemented. BERTScore/NLI are `Not Run`/`N/A`; unsupported/contradiction rates, GPU-hours, peak VRAM, and human metrics have no measured values. |
| 4.1 Compute/checkpoint preflight | `reports/environment.json`, `src/training/environment_info.py`, active SFT and benchmark gates | SFT preflight and environment report | **Pass for fail-closed behavior** — Python 3.12.10, PyTorch 2.15.0+cpu, CPU-only, CUDA unavailable, zero GPUs, VRAM `N/A`; SFT is blocked by data provenance and full training is not attempted. |
| 4.2 Active schedule and dates | Active README, submission overview, docs, and generated paper | Search active files for obsolete sprint deadlines | **Pass** — no speculative deadlines are introduced; milestones are gate-dependent. Historical audit dates remain in archived evidence. |
| 4.3 Python/Node packaging | `docs/reproducible_environment.md`, README, `requirements*.txt`, parent repository layout | Requirements and manifest-location inspection | **Pass** — Python requirements are documented as ranges, not a tested lock; Node manifests are isolated in parent `ml/`, not the MARL-MDS project. |
| 5.1 Manuscript, tables, figures, PDF | `src/publication/build_publication.py`, `paper/`, `MARL-MDS_manuscript.pdf`, PDF build report | Publication builder; Edge fallback output inspection | **Partial** — ten major sections and eight design illustrations; empirical results remain `Not Run`; LaTeX toolchain and roadmap PDF are unavailable. |
| 5.2 Citations, authorship, ethics | `paper/manuscript/references.bib`, generated declarations, citation/evidence notes | Citation-key and generated declaration checks | **Partial** — NewsSumm and prior IndoSumm/CoheraText references are separated from MARL-MDS results. Authors, affiliations, CMU relationship, funding, COI, and AI-usage declaration remain `[AUTHOR TO CONFIRM]`. |

## Exact verification commands

| Command | Result |
|---|---|
| `python src\training\train_sft.py --config configs\training_sft.yaml` | Exit 2 as intended; `training_started=false`. Refreshed blocker reports PyTorch 2.15.0+cpu / Transformers installed, CPU-only, and lists missing upstream source, license, event-cluster, and cluster-gold evidence. The stale blocker was preserved at `reports\blocker_history\training_blocked_pre_audit.json` (SHA-256 `91b144dcdbb1451a23311a70c7bd987eb093de80d9adc309af41feb493689a47`). |
| `python src\training\check_training_data.py --train data\multinews\train.jsonl --validation data\multinews\validation.jsonl --test data\multinews\test.jsonl --manifest data\multinews\dataset_manifest.json --output-dir reports\multinews` | Exit 2; top-level `status=blocked`; train/validation/test contamination counts are 0; structural rows 41,417 / 5,240 / 5,262; source provenance remains unverified. |
| `python src\evaluation\run_evaluation.py --output-dir reports\multinews\roadmap3_audit --tables-dir reports\multinews\roadmap3_audit\tables` | Exit 2; current report is blocked, checkpoint probes and inference did not run, all seven models and benchmark metrics are `Not Run`, NLI is `N/A`, and no empirical charts/results were generated. |
| `python src\evaluation\ablation\run_ablation.py --output reports\multinews\roadmap3_audit\ablation_report.json` | Exit 2; A0–A7 and sensitivity sweeps are explicitly `Not Run`. |
| `python src\training\smoke_test.py --synthetic-fixture --output-dir reports\multinews\roadmap3_audit\smoke --seed 13` | Exit 0; deterministic engineering smoke passed using temporary verified synthetic data; `benchmark_eligible=false`, `training_started=false`, and `smoke_artifacts_retained=false`. |
| `python src\evaluation\generate_charts.py --results reports\multinews\roadmap3_audit\benchmark_report.json --output-dir reports\multinews\roadmap3_audit\figures` | Exit 2 as intended; zero charts generated because current measured-result flag is false. |
| `python src\publication\build_publication.py` | Exit 0; 18 manuscript section files, 10 major sections, 23 tables, eight design figures, DOCX generated. |
| `python src\publication\build_pdf_fallback.py` | Exit 0; PDF signature PASS, 13 pages, zero broken images and unresolved citation keys. `latexmk`, `pdflatex`, `bibtex`, and `tectonic` are unavailable; Edge/Chromium fallback used. Renderer returned 0 but emitted nonfatal Chromium stderr warnings. |
| `Get-FileHash 'data\raw\NewsSumm Dataset.xlsx' -Algorithm MD5` | `1b55e77a5e22a1d82d744a71dcf86fc3`, matching the Zenodo manifest checksum. |
| `$files = @('data\multinews\train.jsonl','data\multinews\validation.jsonl','data\multinews\test.jsonl'); foreach ($file in $files) { $item = Get-Item $file; $hash = Get-FileHash $file -Algorithm SHA256; [PSCustomObject]@{Path=$file;Bytes=$item.Length;SHA256=$hash.Hash} }` | Matches all three byte counts and hashes recorded in `data/multinews/dataset_manifest.json`; zero invalid JSON rows. |
| `rg -n -i 'Oct 28|Nov 3|Nov 15|October 28|November 3|November 15' README.md SUBMISSION_OVERVIEW.md docs paper reports --glob '!reports/archive/**' --glob '!reports/14_ROW_RECTIFICATION_LEDGER.md'` | No stale active deadline matches outside this ledger's audit command. |
| `pytest -q tests/test_saved_prediction_analysis.py` | 3 passed in 3.90 seconds after fixing the CSV reader's closed-stream bug. |
| `pytest -q tests/test_evaluation_pipeline.py tests/test_publication.py` | 20 passed in 2.59 seconds after the final evaluation and publication-source changes. |
| `python -m pytest -q --junitxml=reports/roadmap3_pytest.xml` | 72 passed in 644.08 seconds; exit 0. |
| `python -m py_compile src\agents\hamilton_packing\agent.py src\evaluation\analyze_saved_predictions.py src\evaluation\ablation\run_ablation.py src\evaluation\run_evaluation.py src\training\smoke_test.py src\training\check_training_data.py src\training\provenance.py src\publication\build_publication.py src\publication\build_pdf_fallback.py tests\test_agent_a1.py tests\test_integration.py tests\test_saved_prediction_analysis.py` | Exit 0. |
| `python -m compileall -q src tests` | Exit 0. |

The first focused run exposed a CSV iterator lifetime error in the saved-prediction
analyzer; the reader now materializes rows before its file context closes. The
final suite passed after the fix. `Not Run` is an explicit result, not a missing
value.

## Remaining external blockers

- The Roadmap 3 PDF itself was not found in the workspace; exact subsection and
  deadline reconciliation against that document is not verified.
- The Multi-News upstream source files and authoritative license evidence are
  absent. Existing aggregate exclusion counts are preserved in the manifest, but
  identities/reasons for each previously excluded row cannot be reconstructed
  without those source files. The prepared `cluster_ground_truth` row flags do
  not verify native clusters or cluster-level gold references.
- The NewsSumm workbook's local MD5 matches Zenodo's recorded checksum, but the
  workbook does not establish event-cluster membership or cluster-level gold
  linkage.
- No CUDA/GPU is available. Five baseline checkpoints were unavailable offline,
  BART has only a pilot-only result, and MARL-MDS has no trained checkpoint.
- Author identity/affiliations, any CMU relationship, funding, COI, and whether
  and how GPT-5.3 or other AI was used remain `[AUTHOR TO CONFIRM]`.
