"""Lightweight API usage tracker for OpenAI calls in the v7_8 pipeline.

Singleton accumulator. Hooked into the two GPT-call helpers:
  - mapping.semantic_edges._gpt_query
  - mapping.classify_objects_v7_7._query_single_object_vision_v7_7

After each successful call, ``record(model, prompt_tokens, completion_tokens,
label)`` adds to per-(model, label) buckets. ``summary_lines()`` returns a
formatted table for terminal display at end of pipeline.

All recording is wrapped in try/except at the call sites so a tracker error
never breaks inference. Pricing is best-effort using publicly published
rates; unknown models report tokens only, no $ estimate.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple


# Public input/output rates per 1M tokens (USD). Add new models as needed.
_PRICE_PER_1M_USD: Dict[str, Tuple[float, float]] = {
    "gpt-4o":           (2.50, 10.00),
    "gpt-4o-2024-08-06": (2.50, 10.00),
    "gpt-4o-mini":      (0.15, 0.60),
    "gpt-4-turbo":      (10.00, 30.00),
    "gpt-4-turbo-2024-04-09": (10.00, 30.00),
    "gpt-4":            (30.00, 60.00),
}


class _Accumulator:
    """Per-(model, label) call/token accumulator."""

    def __init__(self) -> None:
        self._calls:  Dict[Tuple[str, str], int] = defaultdict(int)
        self._prompt: Dict[Tuple[str, str], int] = defaultdict(int)
        self._compl:  Dict[Tuple[str, str], int] = defaultdict(int)
        self._errors: int = 0

    def record(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        label: str = "uncategorized",
    ) -> None:
        try:
            key = (str(model), str(label))
            self._calls[key] += 1
            self._prompt[key] += int(prompt_tokens or 0)
            self._compl[key]  += int(completion_tokens or 0)
        except Exception:
            self._errors += 1

    def reset(self) -> None:
        self._calls.clear()
        self._prompt.clear()
        self._compl.clear()
        self._errors = 0

    def summary_lines(self) -> List[str]:
        if not self._calls:
            return ["[api_usage] no API calls recorded"]
        rows: List[Tuple[str, str, int, int, int, float]] = []
        total_calls = total_pt = total_ct = 0
        total_cost = 0.0
        for key in sorted(self._calls.keys(), key=lambda k: (k[0], k[1])):
            model, label = key
            calls = self._calls[key]
            pt = self._prompt[key]
            ct = self._compl[key]
            cost = self._cost(model, pt, ct)
            rows.append((model, label, calls, pt, ct, cost))
            total_calls += calls
            total_pt += pt
            total_ct += ct
            total_cost += (cost if cost >= 0 else 0)

        # Layout
        h = ("model", "label", "calls", "prompt", "compl", "cost USD")
        widths = (
            max(len(h[0]), max(len(r[0]) for r in rows)),
            max(len(h[1]), max(len(r[1]) for r in rows)),
            max(len(h[2]), max(len(f"{r[2]:,}") for r in rows)),
            max(len(h[3]), max(len(f"{r[3]:,}") for r in rows)),
            max(len(h[4]), max(len(f"{r[4]:,}") for r in rows)),
            max(len(h[5]), max(len(self._fmt_cost(r[5])) for r in rows)),
        )
        sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

        def _row(cells: Tuple[str, str, str, str, str, str]) -> str:
            return "| " + " | ".join(
                c.ljust(widths[i]) if i < 2 else c.rjust(widths[i])
                for i, c in enumerate(cells)
            ) + " |"

        lines: List[str] = []
        lines.append("=" * 60)
        lines.append("API usage summary (this run)")
        lines.append("=" * 60)
        lines.append(sep)
        lines.append(_row(h))
        lines.append(sep)
        for r in rows:
            lines.append(_row((
                r[0], r[1], f"{r[2]:,}", f"{r[3]:,}", f"{r[4]:,}",
                self._fmt_cost(r[5]),
            )))
        lines.append(sep)
        lines.append(_row((
            "TOTAL", "—", f"{total_calls:,}", f"{total_pt:,}", f"{total_ct:,}",
            self._fmt_cost(total_cost),
        )))
        lines.append(sep)
        if self._errors:
            lines.append(f"  [warn] {self._errors} usage record errors")
        return lines

    @staticmethod
    def _cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
        rate = _PRICE_PER_1M_USD.get(str(model))
        if rate is None:
            return -1.0    # unknown
        in_rate, out_rate = rate
        return (
            prompt_tokens * in_rate / 1_000_000.0
            + completion_tokens * out_rate / 1_000_000.0
        )

    @staticmethod
    def _fmt_cost(c: float) -> str:
        if c < 0:
            return "n/a"
        return f"${c:.4f}"


# Module-level singleton
_TRACKER = _Accumulator()


def record(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    label: str = "uncategorized",
) -> None:
    """Record one API call's token usage. Never raises."""
    _TRACKER.record(model, prompt_tokens, completion_tokens, label)


def reset() -> None:
    _TRACKER.reset()


def summary_lines() -> List[str]:
    return _TRACKER.summary_lines()


def print_summary() -> None:
    """Print the summary via builtin print (so it shows even without logger)."""
    for line in summary_lines():
        print(line)
