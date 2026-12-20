"""Strict parsing and per-row validation of CSV and JSON ledgers.

Design rule: never guess.  A value that is ambiguous ("73%", a naive
timestamp, a boolean where a probability belongs) is reported with its
line and field, and the row is excluded from scoring.  Silently
"fixing" such a value is exactly how a ledger gets manipulated.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from datetime import datetime

from .models import Issue, ParseResult, Record, StructuralError

REQUIRED_FIELDS = ("id", "probability", "forecast_at")
OPTIONAL_FIELDS = ("outcome", "resolved_at", "category", "forecaster")
KNOWN_FIELDS = frozenset(REQUIRED_FIELDS + OPTIONAL_FIELDS)
MAX_TEXT = 200
DEFAULT_MAX_ROWS = 1_000_000

# A plain decimal or scientific-notation number.  This rejects the
# spellings float() would otherwise accept: "1_0", "nan", "inf",
# hex, thousands separators and percent signs.
_NUMBER_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")


def parse_text(text: str, fmt: str, max_rows: int = DEFAULT_MAX_ROWS) -> ParseResult:
    """Parse ledger text in format ``csv`` or ``json``."""
    if fmt == "csv":
        return _parse_csv(text, max_rows)
    if fmt == "json":
        return _parse_json(text, max_rows)
    raise StructuralError(f"unknown format {fmt!r}; expected 'csv' or 'json'")


def detect_format(filename: str, text: str) -> str:
    """Pick a format from the file name, falling back to the content."""
    lower = filename.lower()
    if lower.endswith(".csv"):
        return "csv"
    if lower.endswith((".json", ".jsonl")):
        return "json"
    stripped = text.lstrip("\ufeff \t\r\n")
    if stripped.startswith(("[", "{")):
        return "json"
    return "csv"


# --------------------------------------------------------------------------
# Field validators.  Each returns (value, error_message); exactly one is set,
# except that a legitimately absent optional value is (None, None).
# --------------------------------------------------------------------------

def _clean_text(value, field_name):
    if value is None:
        return None, f"{field_name} is required"
    if isinstance(value, bool) or not isinstance(value, str):
        return None, f"{field_name} must be a string, got {type(value).__name__}"
    cleaned = value.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return None, f"{field_name} must not contain control characters"
    if not cleaned:
        return None, f"{field_name} must not be empty"
    if len(cleaned) > MAX_TEXT:
        return None, f"{field_name} is longer than {MAX_TEXT} characters"
    return cleaned, None


def _optional_text(value, field_name):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, None
    return _clean_text(value, field_name)


def parse_probability(value):
    """Return a float in [0, 1] or an error message.  Never coerces %."""
    if isinstance(value, bool):
        return None, "probability must be a number, not a boolean"
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None, "probability is required"
        if text.endswith("%"):
            return None, (
                f"probability {text!r} looks like a percent; "
                "write a fraction in [0, 1] instead"
            )
        if not _NUMBER_RE.match(text):
            return None, f"probability {text!r} is not a plain number"
        number = float(text)
    else:
        return None, f"probability must be a number, got {type(value).__name__}"
    if math.isnan(number) or math.isinf(number):
        return None, "probability must be finite, not NaN or Infinity"
    if number < 0.0 or number > 1.0:
        return None, f"probability {number!r} is outside [0, 1]"
    # Normalise -0.0 so reports and duplicate checks see one zero.
    return number + 0.0, None


def parse_outcome(value):
    """Return 0, 1, or None (unresolved); reject everything else."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, None
    if isinstance(value, bool):
        return (1 if value else 0), None
    if isinstance(value, int) and value in (0, 1):
        return value, None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("0", "false"):
            return 0, None
        if text in ("1", "true"):
            return 1, None
    return None, f"outcome {value!r} is not one of 0, 1, true, false, or empty"


def parse_timestamp(value, field_name):
    """Return an aware datetime; naive or impossible times are errors."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, None
    if not isinstance(value, str):
        return None, f"{field_name} must be an ISO 8601 string"
    text = value.strip()
    candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        moment = datetime.fromisoformat(candidate)
    except ValueError:
        return None, f"{field_name} {text!r} is not a valid ISO 8601 timestamp"
    if moment.tzinfo is None or moment.utcoffset() is None:
        return None, (
            f"{field_name} {text!r} has no timezone; "
            "leakage cannot be checked without one"
        )
    return moment, None


def _validate_row(raw: dict, line: int, result: ParseResult) -> None:
    """Validate one raw mapping; append a Record or the issues found."""
    issues: list[Issue] = []
    record_id, err = _clean_text(raw.get("id"), "id")
    if err:
        issues.append(Issue("invalid_id", line, err, field="id"))
    probability, err = parse_probability(raw.get("probability"))
    if err:
        issues.append(Issue("invalid_probability", line, err, record_id, "probability"))
    outcome, err = parse_outcome(raw.get("outcome"))
    if err:
        issues.append(Issue("invalid_outcome", line, err, record_id, "outcome"))
    forecast_at, err = parse_timestamp(raw.get("forecast_at"), "forecast_at")
    if err:
        issues.append(Issue("invalid_timestamp", line, err, record_id, "forecast_at"))
    elif forecast_at is None:
        issues.append(
            Issue("invalid_timestamp", line, "forecast_at is required",
                  record_id, "forecast_at")
        )
    resolved_at, err = parse_timestamp(raw.get("resolved_at"), "resolved_at")
    if err:
        issues.append(Issue("invalid_timestamp", line, err, record_id, "resolved_at"))
    category, err = _optional_text(raw.get("category"), "category")
    if err:
        issues.append(Issue("invalid_category", line, err, record_id, "category"))
    forecaster, err = _optional_text(raw.get("forecaster"), "forecaster")
    if err:
        issues.append(Issue("invalid_forecaster", line, err, record_id, "forecaster"))

    if issues:
        result.issues.extend(issues)
        result.invalid_rows += 1
        return

    record = Record(
        record_id=record_id,
        probability=probability,
        outcome=outcome,
        forecast_at=forecast_at,
        resolved_at=resolved_at,
        category=category,
        forecaster=forecaster,
        line=line,
    )
    result.records.append(record)
    # Consistency findings: the row is readable, but it cannot be
    # trusted in the clean score until these are explained.
    if outcome is not None and resolved_at is None:
        result.issues.append(Issue(
            "missing_resolved_at", line,
            "outcome is present but resolved_at is empty, so leakage "
            "cannot be ruled out; excluded from the clean score",
            record_id, "resolved_at"))
    if outcome is None and resolved_at is not None:
        result.issues.append(Issue(
            "unresolved_with_resolved_at", line,
            "resolved_at is present but outcome is empty; "
            "counted as unresolved",
            record_id, "outcome"))


# --------------------------------------------------------------------------
# CSV
# --------------------------------------------------------------------------

def _parse_csv(text: str, max_rows: int) -> ParseResult:
    if not text.strip():
        raise StructuralError("file is empty; expected a CSV header row")
    csv.field_size_limit(1_000_000)
    reader = csv.reader(io.StringIO(text), strict=True)
    try:
        rows = list(reader)
    except csv.Error as exc:
        raise StructuralError(f"malformed CSV: {exc}") from None
    if not rows:
        raise StructuralError("file is empty; expected a CSV header row")

    header = [name.strip().lstrip("\ufeff") for name in rows[0]]
    if len(set(header)) != len(header):
        dupes = sorted({h for h in header if header.count(h) > 1})
        raise StructuralError(f"duplicate column name(s) in header: {', '.join(dupes)}")
    missing = [f for f in REQUIRED_FIELDS if f not in header]
    if missing:
        raise StructuralError(
            "missing required column(s): " + ", ".join(missing)
            + "; expected a comma-separated header containing "
            + ", ".join(REQUIRED_FIELDS)
        )

    result = ParseResult()
    unknown = [h for h in header if h not in KNOWN_FIELDS]
    for name in unknown:
        result.issues.append(Issue(
            "unknown_column", 1,
            f"column {name!r} is not a known field and was ignored",
            field=name))

    for index, row in enumerate(rows[1:], start=2):
        if not row or all(not cell.strip() for cell in row):
            continue  # blank lines carry no forecast; skip, do not count
        result.total_rows += 1
        if result.total_rows > max_rows:
            raise StructuralError(f"more than {max_rows} rows; refusing to audit")
        if len(row) != len(header):
            result.issues.append(Issue(
                "wrong_field_count", index,
                f"row has {len(row)} field(s), header has {len(header)}"))
            result.invalid_rows += 1
            continue
        _validate_row(dict(zip(header, row)), index, result)
    return result


# --------------------------------------------------------------------------
# JSON
# --------------------------------------------------------------------------

class _DuplicateKey(Exception):
    def __init__(self, key):
        self.key = key


def _object_no_dupes(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKey(key)
        obj[key] = value
    return obj


def _reject_constant(name):
    raise StructuralError(
        f"JSON constant {name} is not a valid forecast value; "
        "use a finite number in [0, 1]"
    )


def _parse_json(text: str, max_rows: int) -> ParseResult:
    if not text.strip():
        raise StructuralError("file is empty; expected a JSON array of forecasts")
    try:
        data = json.loads(
            text,
            object_pairs_hook=_object_no_dupes,
            parse_constant=_reject_constant,
        )
    except _DuplicateKey as exc:
        raise StructuralError(
            f"duplicate JSON key {exc.key!r}; later values must not "
            "silently overwrite earlier ones"
        ) from None
    except StructuralError:
        raise
    except json.JSONDecodeError as exc:
        raise StructuralError(
            f"malformed JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from None

    if isinstance(data, dict) and isinstance(data.get("forecasts"), list):
        items = data["forecasts"]
    elif isinstance(data, list):
        items = data
    else:
        raise StructuralError(
            "top level must be a JSON array of forecast objects "
            "(or an object with a 'forecasts' array)"
        )
    if len(items) > max_rows:
        raise StructuralError(f"more than {max_rows} rows; refusing to audit")

    result = ParseResult(total_rows=len(items))
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            result.issues.append(Issue(
                "row_not_object", index,
                f"element {index} is a {type(item).__name__}, not an object"))
            result.invalid_rows += 1
            continue
        for key in sorted(item):
            if key not in KNOWN_FIELDS:
                result.issues.append(Issue(
                    "unknown_field", index,
                    f"field {key!r} is not a known field and was ignored",
                    field=key))
        _validate_row(item, index, result)
    return result
