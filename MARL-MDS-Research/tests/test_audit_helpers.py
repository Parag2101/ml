import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from dataset_statistics import publication_year, stats_for
from dataset_split import article_group_key
from download_dataset import parse_checksum


def test_publication_year_handles_iso_and_slash_dates():
    assert publication_year("2024-02-15 00:00:00") == 2024
    assert publication_year("15/02/2024") == 2024
    assert publication_year("not a date") is None


def test_parse_checksum_uses_metadata_algorithm():
    assert parse_checksum("md5:abc123") == ("md5", "abc123")


def test_word_statistics_are_measured():
    assert stats_for([2, 4, 6]) == {
        "count": 3, "min": 2, "max": 6, "mean": 4.0, "median": 4
    }


def test_split_group_key_normalizes_case_markup_and_whitespace():
    assert article_group_key("A <b>story</b>\n now") == article_group_key("a story now")


def test_split_group_key_handles_missing_scalar_values():
    import pandas as pd

    assert article_group_key(pd.NA) == article_group_key(float("nan"))


def test_split_group_key_reuses_clean_text_normalization():
    assert article_group_key("Ａ <b>Story</b>\n now") == article_group_key("a story now")
