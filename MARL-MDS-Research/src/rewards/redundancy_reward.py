"""Repeated-token and repeated-bigram penalty."""
from __future__ import annotations

import re
from collections import Counter


class RedundancyReward:
    name = "redundancy_penalty"
    raw_range = (0.0, 1.0)

    def compute(self, summary: str) -> dict[str, float]:
        tokens = re.findall(r"\w+", summary.casefold(), flags=re.UNICODE)
        repeated_tokens = 1.0 - len(set(tokens)) / max(len(tokens), 1)
        bigrams = Counter(zip(tokens, tokens[1:]))
        repeated_bigrams = sum(count - 1 for count in bigrams.values() if count > 1)
        return {
            "repeated_token_fraction": repeated_tokens,
            "repeated_bigram_fraction": repeated_bigrams / max(len(tokens) - 1, 1),
        }
