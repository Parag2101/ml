"""Bounded summary-length penalty, with an explicit preferred interval."""
from __future__ import annotations

import re


class LengthReward:
    name = "length_penalty"
    raw_range = (0.0, 1.0)

    def __init__(self, minimum_words: int = 40, maximum_words: int = 160) -> None:
        if minimum_words <= 0 or maximum_words < minimum_words:
            raise ValueError("Invalid minimum/maximum summary length.")
        self.minimum, self.maximum = minimum_words, maximum_words

    def compute(self, summary: str) -> float:
        count = len(re.findall(r"\w+", summary, flags=re.UNICODE))
        if self.minimum <= count <= self.maximum:
            return 0.0
        return min(1.0, (self.minimum - count) / self.minimum if count < self.minimum
                   else (count - self.maximum) / self.maximum)
