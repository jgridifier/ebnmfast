"""Judging layer: Check, Report dataclasses, diagnostics and null_test helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Check:
    """Single diagnostic or test outcome."""

    name: str
    verdict: Literal["pass", "warn", "fail"]
    value: float | str | None
    threshold: float | str | None
    reason: str


_VERDICT_RANK = {"pass": 0, "warn": 1, "fail": 2}


@dataclass
class Report:
    """Collection of Checks with an aggregate verdict."""

    checks: list[Check]

    @property
    def verdict(self) -> Literal["pass", "warn", "fail"]:
        if not self.checks:
            return "pass"
        worst = max(self.checks, key=lambda c: _VERDICT_RANK[c.verdict])
        return worst.verdict

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "checks": [
                {
                    "name": c.name,
                    "verdict": c.verdict,
                    "value": c.value,
                    "threshold": c.threshold,
                    "reason": c.reason,
                }
                for c in self.checks
            ],
        }

    def __str__(self) -> str:
        lines = [f"verdict: {self.verdict}"]
        for c in self.checks:
            val = f"{c.value}" if c.value is not None else "—"
            thr = f" (threshold {c.threshold})" if c.threshold is not None else ""
            lines.append(f"  [{c.verdict.upper():4s}] {c.name}: {c.reason} (value={val}{thr})")
        return "\n".join(lines)
