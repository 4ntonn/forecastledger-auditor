"""Scoring rules and the raw-vs-clean classification.

The headline idea: score the ledger twice.  The *raw* score is what
the file claims; the *clean* score drops leaked, duplicated and
conflicting records.  A gap between the two is evidence about the
record-keeping, not about forecasting skill.
"""

from __future__ import annotations

import math
from collections import defaultdict

from .models import Issue, Record

DEFAULT_EPSILON = 1e-15
DEFAULT_BUCKETS = 10


def classify(records: list[Record]):
    """Split valid records into (clean_resolved, raw_resolved, issues, counts).

    Clean means: resolved, resolved_at present, forecast strictly
    before resolution, and the id is neither duplicated nor in
    conflict.  Raw means every valid resolved record as presented.
    """
    issues: list[Issue] = []
    by_id: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_id[record.record_id].append(record)

    duplicate_lines: set[int] = set()
    conflict_ids: set[str] = set()
    for record_id in sorted(by_id):
        group = sorted(by_id[record_id], key=lambda r: r.line)
        if len(group) == 1:
            continue
        if len({r.identity() for r in group}) == 1:
            # Exact copies: keep the earliest line, flag the rest.
            for extra in group[1:]:
                duplicate_lines.add(extra.line)
                issues.append(Issue(
                    "duplicate", extra.line,
                    f"exact duplicate of line {group[0].line}; "
                    "counted once in the clean score",
                    record_id))
        else:
            conflict_ids.add(record_id)
            lines = ", ".join(str(r.line) for r in group)
            for record in group:
                issues.append(Issue(
                    "conflict", record.line,
                    f"id {record_id!r} has conflicting rows on lines "
                    f"{lines}; all copies excluded from the clean score",
                    record_id))

    clean: list[Record] = []
    raw: list[Record] = []
    leaked = 0
    for record in records:
        if record.leaked:
            leaked += 1
            issues.append(Issue(
                "leakage", record.line,
                "forecast_at is not before resolved_at "
                f"({record.forecast_at.isoformat()} >= "
                f"{record.resolved_at.isoformat()}); "
                "excluded from the clean score",
                record.record_id, "forecast_at"))
        if not record.resolved:
            continue
        raw.append(record)
        if (
            record.resolved_at is not None
            and not record.leaked
            and record.line not in duplicate_lines
            and record.record_id not in conflict_ids
        ):
            clean.append(record)

    counts = {
        "unresolved": sum(1 for r in records if not r.resolved),
        "leakage": leaked,
        "duplicates": len(duplicate_lines),
        "conflicting_ids": len(conflict_ids),
        "raw_resolved": len(raw),
        "clean_resolved": len(clean),
    }
    # Canonical order makes every aggregate independent of input order.
    key = lambda r: (r.record_id, r.line)  # noqa: E731
    return sorted(clean, key=key), sorted(raw, key=key), issues, counts


def _clip(p: float, epsilon: float) -> float:
    return min(max(p, epsilon), 1.0 - epsilon)


def score(records: list[Record], epsilon: float = DEFAULT_EPSILON,
          buckets: int = DEFAULT_BUCKETS) -> dict:
    """Proper scores for resolved records; nulls when there are none.

    Log loss clips probabilities to [epsilon, 1-epsilon] so a single
    confident miss is heavily punished but stays finite and comparable.
    Accuracy predicts 1 when p >= 0.5 (the tie is documented, not
    left to floating-point luck).
    """
    n = len(records)
    if n == 0:
        return {
            "n": 0, "brier": None, "log_loss": None, "accuracy": None,
            "base_rate": None, "mean_probability": None,
            "brier_skill_vs_base_rate": None,
            "brier_decomposition": None, "calibration": [],
        }
    brier = sum((r.probability - r.outcome) ** 2 for r in records) / n
    # Clip p and 1-p separately: in floating point 1-(1-1e-15) is not
    # 1e-15, and a confident miss must cost exactly -log(epsilon).
    log_loss = -sum(
        r.outcome * math.log(_clip(r.probability, epsilon))
        + (1 - r.outcome) * math.log(_clip(1.0 - r.probability, epsilon))
        for r in records
    ) / n
    accuracy = sum(
        1 for r in records if (r.probability >= 0.5) == bool(r.outcome)
    ) / n
    base_rate = sum(r.outcome for r in records) / n
    mean_p = sum(r.probability for r in records) / n
    climatology = base_rate * (1.0 - base_rate)
    skill = None if climatology == 0 else 1.0 - brier / climatology
    return {
        "n": n,
        "brier": brier,
        "log_loss": log_loss,
        "accuracy": accuracy,
        "base_rate": base_rate,
        "mean_probability": mean_p,
        "brier_skill_vs_base_rate": skill,
        "brier_decomposition": _decomposition(records, base_rate),
        "calibration": _calibration(records, buckets),
    }


def _decomposition(records: list[Record], base_rate: float) -> dict:
    """Murphy decomposition grouped by exact probability value.

    brier = reliability - resolution + uncertainty, exactly (up to
    floating-point rounding).  Reliability is the part a forecaster
    can fix by recalibrating; resolution rewards telling events apart.
    """
    groups: dict[float, list[Record]] = defaultdict(list)
    for record in records:
        groups[record.probability].append(record)
    n = len(records)
    reliability = 0.0
    resolution = 0.0
    for p in sorted(groups):
        group = groups[p]
        observed = sum(r.outcome for r in group) / len(group)
        weight = len(group) / n
        reliability += weight * (p - observed) ** 2
        resolution += weight * (observed - base_rate) ** 2
    return {
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": base_rate * (1.0 - base_rate),
    }


def _calibration(records: list[Record], buckets: int) -> list[dict]:
    """Equal-width buckets [lo, hi); the last bucket also includes 1.0."""
    table = []
    for i in range(buckets):
        lo, hi = i / buckets, (i + 1) / buckets
        members = [
            r for r in records
            if lo <= r.probability < hi
            or (i == buckets - 1 and r.probability == 1.0)
        ]
        if members:
            mean_p = sum(r.probability for r in members) / len(members)
            observed = sum(r.outcome for r in members) / len(members)
            table.append({
                "bucket": [lo, hi],
                "n": len(members),
                "mean_probability": mean_p,
                "observed_rate": observed,
                "gap": observed - mean_p,
            })
        else:
            table.append({
                "bucket": [lo, hi], "n": 0,
                "mean_probability": None, "observed_rate": None, "gap": None,
            })
    return table


def breakdown(records: list[Record], attribute: str,
              epsilon: float = DEFAULT_EPSILON) -> list[dict]:
    """Clean-score summary per category/forecaster, sorted by name."""
    groups: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        name = getattr(record, attribute)
        if name is not None:
            groups[name].append(record)
    rows = []
    for name in sorted(groups):
        s = score(groups[name], epsilon=epsilon, buckets=1)
        rows.append({
            "name": name, "n": s["n"], "brier": s["brier"],
            "log_loss": s["log_loss"], "accuracy": s["accuracy"],
            "base_rate": s["base_rate"],
        })
    return rows
