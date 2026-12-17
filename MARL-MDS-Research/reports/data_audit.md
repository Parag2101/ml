# NewsSumm dataset audit

- Zenodo release: https://zenodo.org/records/17670865 (version 1.0.0; CC BY 4.0; creator Manish Motghare)
- Workbook rows: **348,766**; non-empty article bodies: **348,749**
- Non-empty reference summaries: **348,760**
- Unique source values: **3,721**; category values: **5,074**
- Publication-year range: **[1838, 2042]**
- Article words (mean / median / maximum): **343.26 / 281.0 / 5513**
- Summary words (mean / median / maximum): **97.81 / 95.0 / 5191**
- Invalid records: **3,234**; entirely empty rows: **0**
- Exact duplicated article text: **23,168 distinct texts; 40,190 excess rows**
- Exact duplicated summaries: **11,749 distinct texts; 23,512 excess rows**
- Verified event clusters: **0**; explicit ID fields: **none**

## Missing values

| Field | Missing |
|---|---:|
| `newspaper_name` | 5 |
| `published_date` | 4 |
| `headline` | 2 |
| `article_text` | 17 |
| `human_summary` | 6 |
| `news_category` | 5 |

## MDS suitability

The release supports article-summary pair experiments only. It does **not** provide explicit event/cluster identifiers, multiple documents assigned to an event, or one reference summary aligned to a verified document cluster. Therefore it is not valid as released for gold-standard multi-document summarization. Cluster size, source diversity per cluster, temporal consistency within clusters, and duplicate rates within clusters are not measurable; no artificial clusters were counted.

## Data-quality notes

- Dates missing or without a recoverable four-digit year: 1,352.
- Publication years later than the audit year (2026): 17; the observed raw year range is retained above and these rows are treated as invalid.
- Rows containing Unicode replacement character U+FFFD: 1,849.
- Duplicate counts use exact normalized-text hashes; near-duplicate detection was not performed.
- Source/category cardinalities are raw distinct values and may reflect inconsistent naming or labeling.
- The Zenodo metadata does not publish an expected row count, so no advertised count comparison is possible.

Full counts and word-length summaries are in `data_audit.json` and `outputs/tables/`.
