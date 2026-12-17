# NewsSumm observed schema

Source: `NewsSumm Dataset.xlsx`, sheet `Form Responses 1`; populated header cells were inspected.
Only non-empty header names are listed; no identifier or event grouping is inferred.

| Field | Observed type | Meaning |
|---|---|---|
| `newspaper_name` | string | Newspaper/source name |
| `published_date` | date/string | Publication date |
| `headline` | string | Article headline |
| `article_text` | string | Article body |
| `human_summary` | string | Reference summary |
| `news_category` | string | News category |

## Requested-field mapping

- Article ID: **not present**.
- Headline: `headline`.
- Article body: `article_text`.
- Newspaper/source: `newspaper_name`.
- Publication date: `published_date`.
- Category: `news_category`.
- Event ID / cluster ID: **not present**.
- Human-summary column: `human_summary` (the release labels it as human-written; annotation quality and cluster alignment are not independently verifiable from this file).
