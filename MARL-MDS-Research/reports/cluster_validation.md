# Cluster validation

The downloaded NewsSumm workbook contains 348,766 article-summary rows and the
columns `newspaper_name, published_date, headline, article_text, human_summary, news_category`. It contains no cluster, event, topic, or document-group
identifier. Consequently, cluster size, source diversity, temporal consistency, and
summary-to-cluster alignment cannot be measured as gold-standard properties.

These are **article-summary pairs**, not verified multi-document examples. Any future
candidate clusters must be generated using date-constrained semantic similarity and
named-entity overlap, then manually validated by at least two annotators. Candidate
clusters must not be used as gold labels until inter-annotator agreement and summary
coverage are reported.
