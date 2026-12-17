import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from common import clean_text, digest, words


def test_clean_text_normalizes_markup_and_whitespace():
    assert clean_text("  A&nbsp;<b>test</b>\nvalue ") == "A&nbsp; test value"


def test_digest_is_deterministic():
    assert digest("News") == digest("News")
    assert digest("News") != digest("news")


def test_words_counts_words():
    assert words("Two Indian words") == 3
