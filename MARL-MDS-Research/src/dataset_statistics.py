"""Stream the complete release, write audit tables, and plot measured statistics."""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import FIELDS, clean_text, digest, iter_records, raw_path, words

FIELD_DESCRIPTIONS = {
    "newspaper_name": ("string", "Newspaper/source name"),
    "published_date": ("date/string", "Publication date"),
    "headline": ("string", "Article headline"),
    "article_text": ("string", "Article body"),
    "human_summary": ("string", "Reference summary"),
    "news_category": ("string", "News category"),
}


def publication_year(value: object) -> Optional[int]:
    text = clean_text(value)
    if not text:
        return None
    candidates = re.findall(r"(?<!\d)(\d{4})(?!\d)", text)
    for candidate in candidates:
        year = int(candidate)
        if 1800 <= year <= 2100:
            return year
    return None


def stats_for(values: list[int]) -> Dict[str, float | int]:
    if not values:
        return {"count": 0, "min": 0, "max": 0, "mean": 0, "median": 0}
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": round(statistics.fmean(values), 2),
        "median": statistics.median(values),
    }


def write_csv(path: Path, header: Iterable[str], rows: Iterable[Iterable[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def save_bar(counter: Counter, title: str, xlabel: str, ylabel: str, path: Path,
             top: Optional[int] = None) -> None:
    values = counter.most_common(top) if top else sorted(counter.items(), key=lambda item: item[0])
    fig, axis = plt.subplots(figsize=(12, 6))
    labels = [str(item[0]) for item in values]
    counts = [item[1] for item in values]
    axis.bar(labels, counts, color="#326891")
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.tick_params(axis="x", labelrotation=55)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_hist(values: list[int], title: str, xlabel: str, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(9, 6))
    axis.hist(values, bins=60, color="#326891", edgecolor="white")
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Records")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(root: Path) -> Dict[str, object]:
    table_dir = root / "outputs" / "tables"
    figure_dir = root / "outputs" / "figures"
    report_dir = root / "reports"
    for directory in (table_dir, figure_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)

    total = 0
    missing = Counter()
    sources, categories, years = Counter(), Counter(), Counter()
    article_hashes, summary_hashes = Counter(), Counter()
    article_lengths, summary_lengths = [], []
    empty_records = invalid_records = invalid_dates = encoding_rows = 0
    future_date_rows = 0
    current_year = datetime.now(timezone.utc).year

    for record in iter_records(raw_path(root)):
        total += 1
        texts = {field: clean_text(record[field]) for field in FIELDS}
        for field, text in texts.items():
            if not text:
                missing[field] += 1
        article, summary = texts["article_text"], texts["human_summary"]
        article_lengths.append(words(article))
        summary_lengths.append(words(summary))
        if article:
            article_hashes[digest(article)] += 1
        if summary:
            summary_hashes[digest(summary)] += 1
        if texts["newspaper_name"]:
            sources[texts["newspaper_name"]] += 1
        if texts["news_category"]:
            categories[texts["news_category"]] += 1
        year = publication_year(record["published_date"])
        if year is None:
            if texts["published_date"]:
                invalid_dates += 1
        else:
            years[year] += 1
            if year > current_year:
                future_date_rows += 1
        has_encoding_replacement = any("\ufffd" in text for text in texts.values())
        if has_encoding_replacement:
            encoding_rows += 1
        if not any(texts.values()):
            empty_records += 1
        if (not article or not summary or year is None or year > current_year
                or has_encoding_replacement):
            invalid_records += 1
        # The inspected release has no identifier column; do not synthesize document IDs.

    article_duplicates = {key: count for key, count in article_hashes.items() if count > 1}
    summary_duplicates = {key: count for key, count in summary_hashes.items() if count > 1}
    article_duplicate_excess = sum(count - 1 for count in article_duplicates.values())
    summary_duplicate_excess = sum(count - 1 for count in summary_duplicates.values())
    article_length_stats, summary_length_stats = stats_for(article_lengths), stats_for(summary_lengths)
    year_range = [min(years), max(years)] if years else None
    cluster_columns = []
    audit: Dict[str, object] = {
        "dataset": "NewsSumm",
        "record_url": "https://zenodo.org/records/17670865",
        "doi": "10.5281/zenodo.17670865",
        "version": "1.0.0",
        "license": "CC BY 4.0",
        "creator": "Manish Motghare",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_records": total,
        "total_articles": total - missing["article_text"],
        "total_reference_summaries": total - missing["human_summary"],
        "unique_sources": len(sources),
        "unique_categories": len(categories),
        "publication_year_range": year_range,
        "publication_year_counts": dict(sorted(years.items())),
        "missing_values": {field: missing[field] for field in FIELDS},
        "duplicate_articles_distinct_texts": len(article_duplicates),
        "duplicate_article_excess_records": article_duplicate_excess,
        "duplicate_summaries_distinct_texts": len(summary_duplicates),
        "duplicate_summary_excess_records": summary_duplicate_excess,
        "article_word_count": article_length_stats,
        "summary_word_count": summary_length_stats,
        "empty_records": empty_records,
        "invalid_records": invalid_records,
        "invalid_or_missing_dates": invalid_dates + missing["published_date"],
        "future_publication_year_rows": future_date_rows,
        "publication_year_audit_cutoff": current_year,
        "rows_with_unicode_replacement_character": encoding_rows,
        "unique_document_identifiers": None,
        "event_identifier_columns": cluster_columns,
        "cluster_identifier_columns": cluster_columns,
        "verified_event_clusters": 0,
        "cluster_statistics": {
            "average_articles_per_cluster": None,
            "median_articles_per_cluster": None,
            "maximum_articles_per_cluster": None,
            "percentage_clusters_with_multiple_sources": None,
            "percentage_clusters_with_valid_reference_summaries": None,
            "reason_unavailable": "No event or cluster identifier exists in the observed release schema.",
        },
        "mds_suitability": "not_supported_as_released",
        "single_document_summarization": "supported as article-summary pairs, subject to quality review",
        "multi_document_summarization": "not supported as verified gold data: no event/cluster IDs or cluster-aligned summaries",
        "duplicate_definition": "Exact SHA-256 match after Unicode NFKC normalization and whitespace collapse; no near-duplicate claim.",
    }

    stats_rows = [
        ("total_records", total), ("total_articles", audit["total_articles"]),
        ("total_reference_summaries", audit["total_reference_summaries"]),
        ("unique_sources", len(sources)), ("unique_categories", len(categories)),
        ("publication_year_min", year_range[0] if year_range else ""),
        ("publication_year_max", year_range[1] if year_range else ""),
        ("invalid_records", invalid_records), ("empty_records", empty_records),
        ("invalid_or_missing_dates", audit["invalid_or_missing_dates"]),
        ("future_publication_year_rows", future_date_rows),
        ("rows_with_unicode_replacement_character", encoding_rows),
        ("duplicate_article_distinct_texts", len(article_duplicates)),
        ("duplicate_article_excess_records", article_duplicate_excess),
        ("duplicate_summary_distinct_texts", len(summary_duplicates)),
        ("duplicate_summary_excess_records", summary_duplicate_excess),
        ("verified_event_clusters", 0), ("unique_document_identifiers", "not present"),
    ]
    for field, value in missing.items():
        stats_rows.append((f"missing_{field}", value))
    for name, result in (("article", article_length_stats), ("summary", summary_length_stats)):
        for statistic in ("mean", "median", "max", "min"):
            stats_rows.append((f"{name}_word_count_{statistic}", result[statistic]))
    write_csv(table_dir / "dataset_statistics.csv", ("statistic", "value"), stats_rows)
    write_csv(table_dir / "missing_values.csv", ("field", "missing_count", "total_records", "missing_percent"),
              ((field, missing[field], total, round(100 * missing[field] / total, 4) if total else 0)
               for field in FIELDS))
    duplicate_rows = []
    duplicate_rows.extend(("article_text", key, count, count - 1) for key, count in article_duplicates.items())
    duplicate_rows.extend(("human_summary", key, count, count - 1) for key, count in summary_duplicates.items())
    write_csv(table_dir / "duplicate_records.csv",
              ("record_type", "normalized_text_sha256", "copies", "duplicate_excess_records"),
              duplicate_rows)
    write_csv(table_dir / "schema_report.csv",
              ("field", "observed_type", "description", "missing_count", "unique_values"),
              ((field, FIELD_DESCRIPTIONS[field][0], FIELD_DESCRIPTIONS[field][1], missing[field],
                len(sources) if field == "newspaper_name" else
                len(categories) if field == "news_category" else "")
               for field in FIELDS))

    save_bar(Counter(years), "NewsSumm articles by publication year", "Publication year", "Articles",
             figure_dir / "articles_by_publication_year.png")
    save_bar(sources, "Top NewsSumm newspaper/source values", "Source", "Articles",
             figure_dir / "articles_by_newspaper.png", top=20)
    save_bar(categories, "Top NewsSumm category values", "Category", "Articles",
             figure_dir / "articles_by_category.png", top=20)
    save_hist(article_lengths, "NewsSumm article length distribution", "Words per article",
              figure_dir / "article_length_distribution.png")
    save_hist(summary_lengths, "NewsSumm reference-summary length distribution", "Words per summary",
              figure_dir / "summary_length_distribution.png")
    save_bar(Counter({field: missing[field] for field in FIELDS}),
             "Missing values by field", "Field", "Missing records",
             figure_dir / "missing_value_distribution.png")
    save_bar(Counter({"Duplicate article text": article_duplicate_excess,
                      "Duplicate reference summary": summary_duplicate_excess}),
             "Exact duplicate-record excess counts", "Record type", "Duplicate excess records",
             figure_dir / "duplicate_record_distribution.png")

    schema_rows = [
        "| Field | Observed type | Meaning |",
        "|---|---|---|",
    ]
    schema_rows.extend(f"| `{field}` | {kind} | {meaning} |"
                       for field, (kind, meaning) in FIELD_DESCRIPTIONS.items())
    schema = [
        "# NewsSumm observed schema", "",
        "Source: `NewsSumm Dataset.xlsx`, sheet `Form Responses 1`; populated header cells were inspected.",
        "Only non-empty header names are listed; no identifier or event grouping is inferred.", "",
        *schema_rows, "",
        "## Requested-field mapping", "",
        "- Article ID: **not present**.",
        "- Headline: `headline`.",
        "- Article body: `article_text`.",
        "- Newspaper/source: `newspaper_name`.",
        "- Publication date: `published_date`.",
        "- Category: `news_category`.",
        "- Event ID / cluster ID: **not present**.",
        "- Human-summary column: `human_summary` (the release labels it as human-written; annotation quality and cluster alignment are not independently verifiable from this file).",
        "",
    ]
    (report_dir / "schema_report.md").write_text("\n".join(schema), encoding="utf-8")
    audit_json = report_dir / "data_audit.json"
    audit_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# NewsSumm dataset audit", "",
        f"- Zenodo release: https://zenodo.org/records/17670865 (version 1.0.0; CC BY 4.0; creator Manish Motghare)",
        f"- Workbook rows: **{total:,}**; non-empty article bodies: **{audit['total_articles']:,}**",
        f"- Non-empty reference summaries: **{audit['total_reference_summaries']:,}**",
        f"- Unique source values: **{len(sources):,}**; category values: **{len(categories):,}**",
        f"- Publication-year range: **{year_range if year_range else 'not available'}**",
        f"- Article words (mean / median / maximum): **{article_length_stats['mean']} / {article_length_stats['median']} / {article_length_stats['max']}**",
        f"- Summary words (mean / median / maximum): **{summary_length_stats['mean']} / {summary_length_stats['median']} / {summary_length_stats['max']}**",
        f"- Invalid records: **{invalid_records:,}**; entirely empty rows: **{empty_records:,}**",
        f"- Exact duplicated article text: **{len(article_duplicates):,} distinct texts; {article_duplicate_excess:,} excess rows**",
        f"- Exact duplicated summaries: **{len(summary_duplicates):,} distinct texts; {summary_duplicate_excess:,} excess rows**",
        f"- Verified event clusters: **0**; explicit ID fields: **none**",
        "",
        "## Missing values", "",
        "| Field | Missing |",
        "|---|---:|",
    ]
    lines.extend(f"| `{field}` | {missing[field]:,} |" for field in FIELDS)
    lines.extend([
        "",
        "## MDS suitability", "",
        "The release supports article-summary pair experiments only. It does **not** provide explicit event/cluster identifiers, multiple documents assigned to an event, or one reference summary aligned to a verified document cluster. Therefore it is not valid as released for gold-standard multi-document summarization. Cluster size, source diversity per cluster, temporal consistency within clusters, and duplicate rates within clusters are not measurable; no artificial clusters were counted.",
        "",
        "## Data-quality notes", "",
        f"- Dates missing or without a recoverable four-digit year: {audit['invalid_or_missing_dates']:,}.",
        f"- Publication years later than the audit year ({current_year}): {future_date_rows:,}; the observed raw year range is retained above and these rows are treated as invalid.",
        f"- Rows containing Unicode replacement character U+FFFD: {encoding_rows:,}.",
        "- Duplicate counts use exact normalized-text hashes; near-duplicate detection was not performed.",
        "- Source/category cardinalities are raw distinct values and may reflect inconsistent naming or labeling.",
        "- The Zenodo metadata does not publish an expected row count, so no advertised count comparison is possible.",
        "",
        "Full counts and word-length summaries are in `data_audit.json` and `outputs/tables/`.",
        "",
    ])
    (report_dir / "data_audit.md").write_text("\n".join(lines), encoding="utf-8")
    suitability = [
        "# NewsSumm multi-document suitability", "",
        "## Determination", "",
        "**Not suitable as released for verified multi-document summarization.** The workbook contains article-summary rows, but no explicit event or cluster identifier. No cluster-to-summary alignment can therefore be established from the release itself.", "",
        "## Evidence from the release", "",
        f"- Workbook records: {total:,}; non-empty article bodies: {audit['total_articles']:,}.",
        f"- Non-empty reference summaries: {audit['total_reference_summaries']:,}.",
        "- Event/cluster identifier columns: none.",
        "- Verified event clusters: 0.",
        "- Articles-per-cluster, source diversity, within-cluster date coherence, and within-cluster duplication: not measurable.",
        "- `human_summary` is a summary field in the schema, but whether it summarizes multiple articles cannot be inferred or asserted from a single article-summary row.",
        "",
        "## Use recommendation", "",
        "The release can support single-document article-summary experiments, with the missing values, exact duplicates, encoding replacement characters, and date anomalies documented in the audit. Do not treat generated similarity groups as gold event clusters. A legitimate MDS extension requires explicit event grouping and human review of summary coverage and inter-document coherence.", "",
    ]
    (report_dir / "mds_suitability.md").write_text("\n".join(suitability), encoding="utf-8")
    cluster_report = [
        "# NewsSumm cluster validation", "",
        "## Result", "",
        "**No verified event-level document clusters are available in the published file.** The workbook contains article-summary pairs, but no event, cluster, topic-group, or document-group identifier.", "",
        "## Cluster-level measures", "",
        "| Measure | Result |",
        "|---|---|",
        "| Verified clusters | 0 |",
        "| Mean / median / maximum documents per cluster | Not measurable |",
        "| Clusters containing multiple sources | Not measurable |",
        "| Clusters with valid aligned reference summaries | Not measurable |",
        "| Temporal consistency within clusters | Not measurable |",
        "| Duplicate articles within clusters | Not measurable |",
        "",
        "The reference-summary field is present per row, but no evidence in this release links a summary to multiple documents. No candidate clusters are promoted as gold data. Any future candidate groups need date-constrained semantic retrieval, entity-overlap checks, and independent human review of event membership and summary coverage.", "",
    ]
    (report_dir / "cluster_validation.md").write_text("\n".join(cluster_report), encoding="utf-8")
    (report_dir / "cluster_validation.json").write_text(json.dumps({
        "verified_clusters": 0,
        "mean_documents_per_cluster": None,
        "median_documents_per_cluster": None,
        "maximum_documents_per_cluster": None,
        "clusters_with_multiple_sources_percent": None,
        "clusters_with_valid_reference_summaries_percent": None,
        "status": "not_available",
        "reason": "No cluster/event identifier in the release schema",
    }, indent=2), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[1])
    args = parser.parse_args()
    result = run(args.root)
    print(f"Audited {result['total_records']:,} rows; verified event clusters: 0.")


if __name__ == "__main__":
    main()
