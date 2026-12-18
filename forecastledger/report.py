"""Assemble the audit report and render it as text, JSON or Markdown.

One dict is the single source of truth; the three renderers only
format it.  Numbers are rounded for display only -- the JSON report
carries full precision so another tool can re-check every figure.
"""

from __future__ import annotations

import json

from . import __version__
from .models import ParseResult
from .scoring import breakdown, classify, score


def build_report(result: ParseResult, source: str, fmt: str,
                 epsilon: float, buckets: int) -> dict:
    clean, raw, findings, counts = classify(result.records)
    issues = sorted(result.issues + findings, key=lambda i: i.sort_key())
    return {
        "tool": "forecastledger-auditor",
        "version": __version__,
        "schema_version": 1,
        "source": source,
        "format": fmt,
        "parameters": {"log_loss_epsilon": epsilon, "calibration_buckets": buckets},
        "counts": {
            "total_rows": result.total_rows,
            "valid_rows": len(result.records),
            "invalid_rows": result.invalid_rows,
            **counts,
        },
        "clean": score(clean, epsilon, buckets),
        "raw": score(raw, epsilon, buckets),
        "by_category": breakdown(clean, "category", epsilon),
        "by_forecaster": breakdown(clean, "forecaster", epsilon),
        "issues": [issue.to_dict() for issue in issues],
        "verdict": _verdict(result, counts, issues),
    }


def _verdict(result: ParseResult, counts: dict, issues: list) -> str:
    if counts["clean_resolved"] == 0:
        return "no clean resolved forecasts: nothing here can be scored honestly"
    problems = []
    if result.invalid_rows:
        problems.append(f"{result.invalid_rows} invalid row(s)")
    if counts["leakage"]:
        problems.append(f"{counts['leakage']} leaked forecast(s)")
    if counts["duplicates"]:
        problems.append(f"{counts['duplicates']} duplicate(s)")
    if counts["conflicting_ids"]:
        problems.append(f"{counts['conflicting_ids']} conflicting id(s)")
    if problems:
        return "score with caution: " + ", ".join(problems)
    if issues:
        return "scored, with warnings listed below"
    return "clean ledger: every resolved forecast can be trusted as presented"


def _fmt(value, digits=6):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _score_lines(title: str, s: dict) -> list[str]:
    lines = [
        f"{title} (n={s['n']})",
        f"  Brier score        {_fmt(s['brier'])}   (lower is better)",
        f"  Log loss           {_fmt(s['log_loss'])}   (lower is better)",
        f"  Accuracy @0.5      {_fmt(s['accuracy'])}",
        f"  Base rate          {_fmt(s['base_rate'])}",
        f"  Mean probability   {_fmt(s['mean_probability'])}",
        f"  Brier skill vs base rate  {_fmt(s['brier_skill_vs_base_rate'])}",
    ]
    decomp = s["brier_decomposition"]
    if decomp:
        lines.append(
            "  Brier = reliability - resolution + uncertainty = "
            f"{_fmt(decomp['reliability'])} - {_fmt(decomp['resolution'])}"
            f" + {_fmt(decomp['uncertainty'])}"
        )
    return lines


def render_text(report: dict) -> str:
    c = report["counts"]
    lines = [
        f"ForecastLedger Auditor {report['version']} - {report['source']}",
        f"Verdict: {report['verdict']}",
        "",
        f"Rows: {c['total_rows']} total, {c['valid_rows']} valid, "
        f"{c['invalid_rows']} invalid, {c['unresolved']} unresolved",
        f"Resolved: {c['raw_resolved']} raw, {c['clean_resolved']} clean "
        f"(leakage {c['leakage']}, duplicates {c['duplicates']}, "
        f"conflicting ids {c['conflicting_ids']})",
        "",
    ]
    lines += _score_lines("Clean score (leakage/duplicates/conflicts removed)",
                          report["clean"])
    lines.append("")
    lines += _score_lines("Raw score (as presented)", report["raw"])
    calibration = [b for b in report["clean"]["calibration"] if b["n"]]
    if calibration:
        lines += ["", "Calibration (clean): bucket  n  mean_p  observed  gap"]
        for b in calibration:
            lo, hi = b["bucket"]
            lines.append(
                f"  [{lo:.2f}, {hi:.2f})  {b['n']:>4}  "
                f"{_fmt(b['mean_probability'], 4)}  "
                f"{_fmt(b['observed_rate'], 4)}  {_fmt(b['gap'], 4)}"
            )
    for title, key in (("By category (clean)", "by_category"),
                       ("By forecaster (clean)", "by_forecaster")):
        if report[key]:
            lines += ["", title + ": name  n  brier  log_loss  accuracy"]
            for row in report[key]:
                lines.append(
                    f"  {row['name']}  {row['n']}  {_fmt(row['brier'], 4)}  "
                    f"{_fmt(row['log_loss'], 4)}  {_fmt(row['accuracy'], 4)}"
                )
    if report["issues"]:
        lines += ["", f"Issues ({len(report['issues'])}):"]
        for issue in report["issues"]:
            where = f"line {issue['line']}"
            if issue["record_id"]:
                where += f", id {issue['record_id']!r}"
            if issue["field"]:
                where += f", field {issue['field']}"
            lines.append(f"  [{issue['code']}] {where}: {issue['message']}")
    return "\n".join(lines) + "\n"


def render_markdown(report: dict) -> str:
    c = report["counts"]
    lines = [
        f"# ForecastLedger audit: {report['source']}",
        "",
        f"**Verdict:** {report['verdict']}",
        "",
        f"Rows: {c['total_rows']} total, {c['valid_rows']} valid, "
        f"{c['invalid_rows']} invalid, {c['unresolved']} unresolved. "
        f"Resolved: {c['raw_resolved']} raw, {c['clean_resolved']} clean.",
        "",
        "| Score | n | Brier | Log loss | Accuracy | Base rate |",
        "|---|---|---|---|---|---|",
    ]
    for label, key in (("Clean", "clean"), ("Raw", "raw")):
        s = report[key]
        lines.append(
            f"| {label} | {s['n']} | {_fmt(s['brier'])} | {_fmt(s['log_loss'])} "
            f"| {_fmt(s['accuracy'])} | {_fmt(s['base_rate'])} |"
        )
    if report["issues"]:
        lines += ["", "## Issues", "",
                  "| Code | Line | Id | Field | Message |",
                  "|---|---|---|---|---|"]
        for issue in report["issues"]:
            message = issue["message"].replace("|", "\\|")
            lines.append(
                f"| {issue['code']} | {issue['line']} | "
                f"{issue['record_id'] or ''} | {issue['field'] or ''} | {message} |"
            )
    return "\n".join(lines) + "\n"


def render_json(report: dict) -> str:
    return json.dumps(report, indent=2, sort_keys=False) + "\n"
