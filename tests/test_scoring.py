"""Hand-computed scoring values: these numbers come from the formulas,
not from running the code, so a regression cannot hide behind itself."""

import math
import random
import unittest
from datetime import datetime, timezone

from forecastledger.models import Record
from forecastledger.scoring import classify, score

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
T1 = datetime(2026, 1, 2, tzinfo=timezone.utc)


def rec(rid, p, y, line=1, forecast_at=T0, resolved_at=T1, **kw):
    return Record(rid, p, y, forecast_at, resolved_at,
                  kw.get("category"), kw.get("forecaster"), line)


class TestHandComputedScores(unittest.TestCase):
    def test_perfect_forecasts(self):
        s = score([rec("a", 1.0, 1), rec("b", 0.0, 0)])
        self.assertEqual(s["brier"], 0.0)
        self.assertAlmostEqual(s["log_loss"], -math.log(1 - 1e-15), places=12)
        self.assertEqual(s["accuracy"], 1.0)

    def test_coin_flip(self):
        s = score([rec("a", 0.5, 1), rec("b", 0.5, 0)])
        self.assertEqual(s["brier"], 0.25)
        self.assertAlmostEqual(s["log_loss"], math.log(2), places=15)
        self.assertEqual(s["base_rate"], 0.5)
        self.assertEqual(s["brier_skill_vs_base_rate"], 0.0)

    def test_confident_miss_log_loss_is_clipped_not_infinite(self):
        s = score([rec("a", 1.0, 0)])
        self.assertEqual(s["brier"], 1.0)
        self.assertAlmostEqual(s["log_loss"], -math.log(1e-15), places=9)
        self.assertTrue(math.isfinite(s["log_loss"]))

    def test_custom_epsilon(self):
        s = score([rec("a", 0.0, 1)], epsilon=0.01)
        self.assertAlmostEqual(s["log_loss"], -math.log(0.01), places=12)

    def test_accuracy_tie_predicts_one(self):
        self.assertEqual(score([rec("a", 0.5, 1)])["accuracy"], 1.0)
        self.assertEqual(score([rec("a", 0.5, 0)])["accuracy"], 0.0)

    def test_empty_score_is_null_not_zero(self):
        s = score([])
        self.assertEqual(s["n"], 0)
        self.assertIsNone(s["brier"])
        self.assertIsNone(s["log_loss"])

    def test_all_same_outcome_skill_is_null(self):
        s = score([rec("a", 0.9, 1), rec("b", 0.8, 1)])
        self.assertEqual(s["base_rate"], 1.0)
        self.assertIsNone(s["brier_skill_vs_base_rate"])

    def test_calibration_last_bucket_includes_one(self):
        s = score([rec("a", 1.0, 1), rec("b", 0.95, 0)], buckets=10)
        last = s["calibration"][-1]
        self.assertEqual(last["bucket"], [0.9, 1.0])
        self.assertEqual(last["n"], 2)
        self.assertAlmostEqual(last["mean_probability"], 0.975)
        self.assertEqual(last["observed_rate"], 0.5)

    def test_decomposition_identity(self):
        rng = random.Random(42)
        records = [rec(f"r{i}", rng.random(), rng.randint(0, 1), line=i)
                   for i in range(200)]
        s = score(records)
        d = s["brier_decomposition"]
        self.assertAlmostEqual(
            s["brier"],
            d["reliability"] - d["resolution"] + d["uncertainty"],
            places=12)

    def test_brier_always_in_unit_interval(self):
        rng = random.Random(7)
        for _ in range(50):
            records = [rec(f"r{i}", rng.random(), rng.randint(0, 1), line=i)
                       for i in range(rng.randint(1, 40))]
            self.assertTrue(0.0 <= score(records)["brier"] <= 1.0)


class TestClassify(unittest.TestCase):
    def test_leakage_excluded_from_clean_but_in_raw(self):
        leaked = rec("late", 0.99, 1, forecast_at=T1, resolved_at=T0)
        clean, raw, issues, counts = classify([rec("ok", 0.6, 1), leaked])
        self.assertEqual([r.record_id for r in clean], ["ok"])
        self.assertEqual(len(raw), 2)
        self.assertEqual(counts["leakage"], 1)
        self.assertEqual([i.code for i in issues], ["leakage"])

    def test_forecast_exactly_at_resolution_is_leakage(self):
        clean, _, _, counts = classify(
            [rec("edge", 0.9, 1, forecast_at=T1, resolved_at=T1)])
        self.assertEqual(clean, [])
        self.assertEqual(counts["leakage"], 1)

    def test_adding_leakage_never_changes_clean_score(self):
        base = [rec("a", 0.6, 1, line=1), rec("b", 0.4, 0, line=2)]
        before = score(classify(base)[0])["brier"]
        poisoned = base + [rec("c", 1.0, 1, line=3,
                               forecast_at=T1, resolved_at=T0)]
        after = score(classify(poisoned)[0])["brier"]
        self.assertEqual(before, after)

    def test_exact_duplicate_counted_once(self):
        rows = [rec("a", 0.6, 1, line=1), rec("a", 0.6, 1, line=2)]
        clean, raw, issues, counts = classify(rows)
        self.assertEqual(len(clean), 1)
        self.assertEqual(len(raw), 2)
        self.assertEqual(counts["duplicates"], 1)

    def test_conflict_excludes_all_copies(self):
        rows = [rec("a", 0.6, 1, line=1), rec("a", 0.9, 1, line=2),
                rec("b", 0.5, 0, line=3)]
        clean, _, issues, counts = classify(rows)
        self.assertEqual([r.record_id for r in clean], ["b"])
        self.assertEqual(counts["conflicting_ids"], 1)
        self.assertEqual(len([i for i in issues if i.code == "conflict"]), 2)

    def test_unresolved_never_scored(self):
        rows = [rec("a", 0.6, None, resolved_at=None), rec("b", 0.4, 0, line=2)]
        clean, raw, _, counts = classify(rows)
        self.assertEqual(counts["unresolved"], 1)
        self.assertEqual(len(clean), 1)
        self.assertEqual(len(raw), 1)

    def test_missing_resolved_at_excluded_from_clean(self):
        rows = [rec("a", 0.6, 1, resolved_at=None)]
        clean, raw, _, _ = classify(rows)
        self.assertEqual(clean, [])
        self.assertEqual(len(raw), 1)

    def test_shuffle_does_not_change_scores(self):
        rng = random.Random(99)
        rows = [rec(f"r{i}", rng.random(), rng.randint(0, 1), line=i + 1)
                for i in range(60)]
        rows.append(rec("r0", rows[0].probability, rows[0].outcome, line=100))
        clean1, raw1, _, counts1 = classify(rows)
        shuffled = rows[:]
        rng.shuffle(shuffled)
        clean2, raw2, _, counts2 = classify(shuffled)
        self.assertEqual(score(clean1)["brier"], score(clean2)["brier"])
        self.assertEqual(score(raw1)["brier"], score(raw2)["brier"])
        self.assertEqual(counts1, counts2)


if __name__ == "__main__":
    unittest.main()
