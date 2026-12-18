"""Data model for one forecast-ledger audit.

Everything here is a plain immutable value.  Parsing produces these,
scoring and reporting only read them, so each layer can be tested
against hand-built values without touching the filesystem.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class Record:
    """One structurally valid forecast row."""

    record_id: str
    probability: float
    outcome: int | None  # 0, 1, or None when not yet resolved
    forecast_at: datetime  # always timezone-aware
    resolved_at: datetime | None  # timezone-aware when present
    category: str | None
    forecaster: str | None
    line: int  # 1-based source line (CSV) or element index (JSON)

    @property
    def resolved(self) -> bool:
        return self.outcome is not None

    @property
    def leaked(self) -> bool:
        """True when the forecast was not made strictly before resolution.

        Equality counts as leakage: a forecast timestamped at the exact
        resolution instant cannot be shown to precede the outcome.
        """
        return (
            self.resolved_at is not None
            and self.forecast_at >= self.resolved_at
        )

    def identity(self) -> tuple:
        """Fields that must agree for two rows with one id to be duplicates."""
        return (
            self.probability,
            self.outcome,
            self.forecast_at,
            self.resolved_at,
            self.category,
            self.forecaster,
        )


@dataclass(frozen=True)
class Issue:
    """One problem found in the input, always tied to a location."""

    code: str
    line: int
    message: str
    record_id: str | None = None
    field: str | None = None

    def sort_key(self) -> tuple:
        # Deterministic regardless of the order rows were read in.
        return (self.code, self.record_id or "", self.line, self.field or "")

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "line": self.line,
            "record_id": self.record_id,
            "field": self.field,
            "message": self.message,
        }


@dataclass
class ParseResult:
    records: list[Record] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    total_rows: int = 0
    invalid_rows: int = 0


class StructuralError(Exception):
    """The file cannot be audited at all (bad header, broken JSON, ...).

    Distinct from a row-level Issue: a structural error means there is
    no trustworthy way to read the remaining rows, so the CLI stops
    with a clear message instead of guessing.
    """
