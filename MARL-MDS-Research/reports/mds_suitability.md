# NewsSumm multi-document suitability

## Determination

**Not suitable as released for verified multi-document summarization.** The workbook contains article-summary rows, but no explicit event or cluster identifier. No cluster-to-summary alignment can therefore be established from the release itself.

## Evidence from the release

- Workbook records: 348,766; non-empty article bodies: 348,749.
- Non-empty reference summaries: 348,760.
- Event/cluster identifier columns: none.
- Verified event clusters: 0.
- Articles-per-cluster, source diversity, within-cluster date coherence, and within-cluster duplication: not measurable.
- `human_summary` is a summary field in the schema, but whether it summarizes multiple articles cannot be inferred or asserted from a single article-summary row.

## Use recommendation

The release can support single-document article-summary experiments, with the missing values, exact duplicates, encoding replacement characters, and date anomalies documented in the audit. Do not treat generated similarity groups as gold event clusters. A legitimate MDS extension requires explicit event grouping and human review of summary coverage and inter-document coherence.
