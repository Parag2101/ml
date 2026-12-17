# Agent 1 audit: dataset acquisition

**Status: verified acquisition and integrity; MDS suitability rejected.**

- Zenodo record 17670865 publishes version 1.0.0 under CC BY 4.0.
- Single file: `NewsSumm Dataset.xlsx`, 372,450,330 bytes.
- Published MD5 `1b55e77a5e22a1d82d744a71dcf86fc3`; local verification succeeded.
- Workbook opens; 348,766 data rows. No published expected row count was
  available for comparison.
- Observed non-empty summaries: 348,760. Explicit event/cluster identifier
  fields: none. Verified event clusters: zero.
- Audit reports 3,234 invalid records, 17 empty article bodies, 6 empty
  summaries, 23,168 distinct exact article texts with 40,190 excess rows, and
  11,749 distinct exact summaries with 23,512 excess rows.
- Observed publication years span 1838–2042; anomalies and replacement
  characters are detailed in `reports/data_audit.md`.

The dataset can support article-summary (single-document) experiments after
quality controls, but the release does not support verified MDS. See the
integrity, schema, cluster, and statistical reports for field-level evidence.
