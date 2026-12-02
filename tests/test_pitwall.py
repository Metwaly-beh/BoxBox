"""Unit tests for Person 1 pipeline, pit strategy, and live OpenF1 adapter.

Run with ``python -m unittest discover -s tests -v`` (no network required).
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from pitwall.clean import add_fuel_correction, clean_laps
from pitwall.config import Config
from pitwall.evaluate import bootstrap_cumulative_mae_ci, degradation_slope_mae
from pitwall.features import at_offset, build_features, feature_columns
from pitwall.ingest import REQUIRED_RAW, align_weather, lap_telemetry, to_tidy
from pitwall.live import openf1_to_raw
from pitwall.models import Persistence, make_ridge, masked_mae
from pitwall.pit_loss import circuit_pit_loss, estimate_stop_losses, lookup_pit_loss
from pitwall.splits import apply_split, make_split
from pitwall.strategy import (
    PitScenario,
    plot_recommendation,
    race_time_by_pit_lap,
    recommend,
    worn_curve,
)
from pitwall.synthetic import make_season

CFG = Config()
HAS_XGB = importlib.util.find_spec("xgboost") is not None


class SeasonCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = make_season(n_races=10, seed=3)
        cls.clean, cls.report = clean_laps(cls.raw, CFG)
        cls.data = build_features(cls.clean, CFG)


class TestIngest(unittest.TestCase):
    def test_to_tidy_converts_types_and_flags(self):
        td = pd.to_timedelta
        laps = pd.DataFrame({
            "Driver": ["AAA"] * 3, "Team": "T", "LapNumber": [1.0, 2.0, 3.0], "Stint": [1.0, 1.0, 2.0],
            "Compound": "MEDIUM", "TyreLife": [1.0, 2.0, 1.0],
            "FreshTyre": pd.Series([True, None, False], dtype=object), "Position": [1.0, 1, 1],
            "TrackStatus": ["1", "12", "1"],
            "IsAccurate": pd.Series([True, None, False], dtype=object),
            "Deleted": pd.Series([None, True, False], dtype=object),
            "LapTime": td([95, 90, np.nan], unit="s"), "Time": td([100, 190, 285], unit="s"),
            "PitInTime": pd.to_timedelta([None, None, 280], unit="s"),
            "PitOutTime": pd.to_timedelta([None, None, None], unit="s"),
        })
        out = to_tidy(laps, {"race_id": "2024_01"})
        self.assertEqual(out["lap_time_s"].tolist()[:2], [95.0, 90.0])
        self.assertTrue(np.isnan(out["lap_time_s"].iloc[2]))
        self.assertEqual(out["pit_in"].tolist(), [False, False, True])
        self.assertEqual(out["Deleted"].tolist(), [False, True, False])
        self.assertEqual(out["IsAccurate"].tolist(), [True, True, False])
        self.assertTrue(out["FreshTyre"].isna().iloc[1])
        self.assertEqual(set(out["race_laps"]), {3})

    def test_weather_uses_latest_sample_not_in_the_future(self):
        laps = pd.DataFrame({"Driver": "A", "LapNumber": [1, 2], "t_end_s": [100.0, 175.0]})
        weather = pd.DataFrame({
            "Time": pd.to_timedelta([0, 60, 120, 180], unit="s"),
            "TrackTemp": [30.0, 31, 32, 33], "AirTemp": 20.0, "Humidity": 50.0, "Pressure": 1000.0,
            "Rainfall": [False] * 4, "WindDirection": 0.0, "WindSpeed": 1.0,
        })
        out = align_weather(laps, weather)
        self.assertEqual(out["TrackTemp"].tolist(), [31.0, 32.0])

    def test_weather_preserves_alignment_across_drivers_and_noncontiguous_indices(self):
        laps = pd.DataFrame({
            "Driver": ["A", "A", "B", "B"],
            "LapNumber": [1, 2, 1, 2],
            "t_end_s": [100.0, 200.0, 105.0, np.nan],
        }, index=[10, 20, 30, 40])
        weather = pd.DataFrame({
            "Time": pd.to_timedelta([0, 150], unit="s"),
            "TrackTemp": [30.0, 40.0], "AirTemp": 20.0, "Humidity": 50.0, "Pressure": 1000.0,
            "Rainfall": ["False", "True"], "WindDirection": 0.0, "WindSpeed": 1.0,
        })
        out = align_weather(laps, weather)
        self.assertEqual(out["TrackTemp"].iloc[:3].tolist(), [30.0, 40.0, 30.0])
        self.assertTrue(np.isnan(out["TrackTemp"].iloc[3]))
        self.assertEqual(out["Rainfall"].iloc[:3].tolist(), [0.0, 1.0, 0.0])

    def test_lap_telemetry_fractions(self):
        t = np.arange(0, 20, 0.1)
        car = pd.DataFrame({
            "SessionTime": pd.to_timedelta(t, unit="s"),
            "Throttle": np.where(t < 5, 100.0, 0.0),
            "Brake": (t >= 7.5) & (t < 10),
        })
        laps = pd.DataFrame({
            "LapStartTime": pd.to_timedelta([0, 100, 10], unit="s"),
            "Time": pd.to_timedelta([10, 110, np.nan], unit="s"),
        })
        out = lap_telemetry(car, laps)
        self.assertAlmostEqual(out["full_throttle_frac"].iloc[0], 0.5, places=2)
        self.assertAlmostEqual(out["brake_frac"].iloc[0], 0.25, places=2)
        self.assertAlmostEqual(out["coast_frac"].iloc[0], 0.25, places=2)
        self.assertTrue(out.iloc[1].isna().all())
        self.assertTrue(out.iloc[2].isna().all())

    def test_openf1_adapter_produces_required_raw_schema(self):
        meta = {"session_key": 9999, "year": 2025, "circuit_short_name": "Monza"}
        drivers = [{"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull"}]
        laps = [
            {"driver_number": 1, "lap_number": 1, "lap_duration": 88.0, "date_start": "2025-09-07T13:00:00Z", "is_pit_out_lap": False, "i1_speed": 310, "i2_speed": 320, "st_speed": 340},
            {"driver_number": 1, "lap_number": 2, "lap_duration": 83.2, "date_start": "2025-09-07T13:01:28Z", "is_pit_out_lap": False, "i1_speed": 312, "i2_speed": 321, "st_speed": 342},
            {"driver_number": 1, "lap_number": 3, "lap_duration": 83.4, "date_start": "2025-09-07T13:02:51Z", "is_pit_out_lap": False, "i1_speed": 311, "i2_speed": 320, "st_speed": 341},
        ]
        stints = [{"driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": 3, "compound": "MEDIUM", "tyre_age_at_start": 0}]
        weather = [{"date": "2025-09-07T13:00:10Z", "air_temperature": 25.0, "track_temperature": 40.0, "humidity": 42.0, "pressure": 1012.0, "rainfall": 0, "wind_direction": 180.0, "wind_speed": 2.1}]
        rc = [{"lap_number": 3, "category": "SafetyCar", "flag": None, "scope": "Track", "message": "SAFETY CAR DEPLOYED"}]
        raw = openf1_to_raw(meta, laps, stints, [], drivers, weather, race_control=rc)
        self.assertTrue(set(REQUIRED_RAW).issubset(raw.columns))
        self.assertEqual(raw["Driver"].tolist(), ["VER", "VER", "VER"])
        self.assertEqual(raw["TyreLife"].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(raw["TrackStatus"].tolist(), ["1", "1", "4"])
        self.assertEqual(raw["TrackTemp"].iloc[-1], 40.0)


class TestClean(SeasonCase):
    def test_fuel_correction_removes_the_fuel_trend(self):
        laps = np.arange(1, 51)
        fuel = 110 * (50 - laps + 1) / 50
        df = pd.DataFrame({"LapNumber": laps, "race_laps": 50, "lap_time_s": 90 + 0.03 * fuel})
        self.assertTrue(np.allclose(add_fuel_correction(df, CFG)["pace_fc"], 90.0))

    def test_unrepresentative_laps_are_gone(self):
        c = self.clean
        self.assertFalse((c["pit_in"] | c["pit_out"]).any())
        self.assertFalse((c["LapNumber"] == 1).any())
        self.assertTrue((c["TrackStatus"] == "1").all())
        self.assertFalse(c["Deleted"].any())

    def test_report_accounts_for_every_dropped_lap(self):
        self.assertEqual(len(self.raw) - self.report["dropped"].sum(), len(self.clean))

    def test_injected_slow_laps_are_removed(self):
        raw = self.raw.copy()
        victims = raw[(raw["TrackStatus"] == "1") & ~raw["pit_in"] & ~raw["pit_out"] & (raw["LapNumber"] > 5)
                      & ~raw["Deleted"]].sample(40, random_state=0)
        raw.loc[victims.index, "lap_time_s"] += 6.0
        clean, _ = clean_laps(raw, CFG)
        kept = clean.merge(victims[["race_id", "Driver", "LapNumber"]], on=["race_id", "Driver", "LapNumber"])
        self.assertLessEqual(len(kept), 2)

    def test_clean_handles_duplicate_index_and_string_rain_flags(self):
        sub = self.raw.head(40).copy()
        sub.index = np.zeros(len(sub), dtype=int)
        sub["Rainfall"] = ["True" if i % 2 == 0 else "False" for i in range(len(sub))]
        clean, report = clean_laps(sub, CFG)
        self.assertTrue((clean["Rainfall"].astype(str) != "True").all())
        self.assertEqual(len(sub) - report["dropped"].sum(), len(clean))


class TestFeatures(SeasonCase):
    def test_targets_match_future_pace_and_never_cross_a_stint(self):
        d = self.clean.set_index(["race_id", "Driver", "Stint", "LapNumber"])
        sample = self.data.sample(400, random_state=1)
        for _, r in sample.iterrows():
            for h in (1, 3, 5):
                key = (r["race_id"], r["Driver"], r["Stint"], r["LapNumber"] + h)
                if key in d.index and not np.isnan(r[f"y_{h}"]):
                    self.assertAlmostEqual(r["pace_ref"] + r[f"y_{h}"], d.loc[key, "pace_fc"], places=9)
                if key not in d.index:
                    self.assertTrue(np.isnan(r[f"y_{h}"]))

    def test_gaps_give_nan_not_a_wrong_neighbour(self):
        df = pd.DataFrame({"race_id": "r", "Driver": "A", "Stint": 1, "LapNumber": [2, 3, 4, 6], "x": [1.0, 2, 3, 5]})
        self.assertTrue(np.array_equal(at_offset(df, "x", 1), [2, 3, np.nan, np.nan], equal_nan=True))
        self.assertTrue(np.array_equal(at_offset(df, "x", -1), [np.nan, 1, 2, np.nan], equal_nan=True))

    def test_duplicate_lap_keys_do_not_break_offset_lookup(self):
        df = pd.DataFrame({"race_id": "r", "Driver": "A", "Stint": 1, "LapNumber": [2, 3, 3, 4], "x": [1.0, 2, 2.5, 3]})
        self.assertTrue(np.array_equal(at_offset(df, "x", 1), [2.5, 3, 3, np.nan], equal_nan=True))

    def test_relative_telemetry_is_strictly_causal(self):
        # Perturbing SpeedST on lap 30 must NOT alter SpeedST_rel on lap 10.
        race0 = self.clean["race_id"].iloc[0]
        base = self.clean[self.clean["race_id"] == race0].copy()
        mod = base.copy()
        mod.loc[mod["LapNumber"] >= 25, "SpeedST"] += 500.0
        f_base = build_features(base, CFG)
        f_mod = build_features(mod, CFG)
        early_base = f_base[f_base["LapNumber"] < 25]["SpeedST_rel"].to_numpy()
        early_mod = f_mod[f_mod["LapNumber"] < 25]["SpeedST_rel"].to_numpy()
        np.testing.assert_allclose(early_base, early_mod)

    def test_no_nan_in_core_inputs(self):
        numeric, _ = feature_columns(self.data, CFG)
        for col in ("TyreLife", "lag_delta_0", "deg_so_far", "pace_slope", "fuel_kg", "TrackTemp"):
            self.assertTrue(self.data[col].notna().all(), col)
        self.assertIn("coast_frac_rel", numeric)


class TestSplits(SeasonCase):
    def test_disjoint_exhaustive_and_deterministic(self):
        s1, s2 = make_split(self.data, CFG), make_split(self.data, CFG)
        self.assertEqual(s1, s2)
        groups = [set(s1[k]) for k in ("train", "val", "test")]
        self.assertEqual(set.union(*groups), set(self.data["race_id"]))
        self.assertEqual(sum(len(g) for g in groups), self.data["race_id"].nunique())
        parts = apply_split(self.data, s1)
        self.assertEqual(sum(len(p) for p in parts.values()), len(self.data))

    def test_circuit_split_holds_out_whole_tracks(self):
        s = make_split(self.data, CFG, by="circuit")
        parts = apply_split(self.data, s)
        self.assertFalse(set(parts["train"]["circuit"]) & set(parts["test"]["circuit"]))

    def test_chronological_split_preserves_time_order(self):
        s = make_split(self.data, CFG, chronological=True)
        self.assertLess(max(s["train"]), min(s["val"]))
        self.assertLess(max(s["val"]), min(s["test"]))


class TestPitLoss(SeasonCase):
    def test_estimate_close_to_ground_truth(self):
        stops = estimate_stop_losses(self.raw, CFG)
        est = stops.groupby("race_id")["pit_loss_s"].median()
        truth = self.raw.groupby("race_id")["true_pit_loss"].first()
        self.assertLess((est - truth.loc[est.index]).abs().max(), 2.0)

    def test_lookup_uses_measured_global_median_before_the_hard_default(self):
        table = circuit_pit_loss(estimate_stop_losses(self.raw, CFG))
        known = table["circuit"].iloc[0]
        self.assertNotEqual(lookup_pit_loss(table, known, CFG), CFG.default_pit_loss_s)
        self.assertAlmostEqual(lookup_pit_loss(table, "Nowhere GP", CFG), table["pit_loss_s"].median())

    def test_lookup_returns_hard_default_when_nothing_was_measured(self):
        empty = pd.DataFrame(columns=["circuit", "pit_loss_s", "n_stops"])
        self.assertEqual(lookup_pit_loss(empty, "Nowhere GP", CFG), CFG.default_pit_loss_s)

    def test_lookup_global_median_for_unknown_circuit(self):
        table = pd.DataFrame({"circuit": ["A", "B"], "pit_loss_s": [20.0, 24.0], "n_stops": [10, 10]})
        self.assertAlmostEqual(lookup_pit_loss(table, "C", CFG), 22.0)


class TestModels(SeasonCase):
    def setUp(self):
        self.parts = apply_split(self.data, make_split(self.data, CFG))
        self.numeric, self.cat = feature_columns(self.data, CFG)
        self.feats = [*self.numeric, *self.cat]

    def _xy(self, name):
        p = self.parts[name]
        return p[self.feats], p[CFG.target_cols].to_numpy()

    def test_per_horizon_trains_on_rows_with_targets_only(self):
        X, Y = self._xy("train")
        self.assertTrue(np.isnan(Y).any())
        pred = make_ridge(self.numeric, self.cat, 10.0).fit(X, Y).predict(X)
        self.assertEqual(pred.shape, Y.shape)
        self.assertTrue(np.isfinite(pred).all())

    def test_ridge_beats_persistence_on_held_out_races(self):
        X_tr, Y_tr = self._xy("train")
        X_te, Y_te = self._xy("test")
        ridge = make_ridge(self.numeric, self.cat, 10.0).fit(X_tr, Y_tr)
        naive = Persistence(CFG.horizon).predict(X_te)
        self.assertLess(masked_mae(Y_te, ridge.predict(X_te)), masked_mae(Y_te, naive))

    @unittest.skipUnless(HAS_XGB, "xgboost not installed")
    def test_xgboost_runs_and_beats_persistence(self):
        from pitwall.models import make_xgb

        X_tr, Y_tr = self._xy("train")
        X_te, Y_te = self._xy("test")
        xgb = make_xgb(self.numeric, self.cat, 3, 100).fit(X_tr, Y_tr)
        self.assertLess(masked_mae(Y_te, xgb.predict(X_te)), masked_mae(Y_te, Persistence(CFG.horizon).predict(X_te)))

    def test_ridge_grid_works_without_xgboost(self):
        from pitwall import models

        with mock.patch.object(models, "xgboost_available", return_value=False):
            grids = models.candidates(self.numeric, self.cat, CFG.seed)
        self.assertEqual(list(grids), ["ridge"])
        X_tr, Y_tr = self._xy("train")
        self.assertEqual(make_ridge(self.numeric, self.cat, 10.0).fit(X_tr, Y_tr).predict(X_tr).shape, Y_tr.shape)

    def test_bootstrap_ci_and_slope_metrics(self):
        Y = np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.0, 0.1, 0.2, 0.3, 0.4], [0.2, 0.4, 0.6, 0.8, 1.0]])
        P = Y + 0.05
        pt, lo, hi = bootstrap_cumulative_mae_ci(Y, P, n_boot=200, seed=0)
        self.assertAlmostEqual(pt, 0.25, places=6)
        self.assertLessEqual(lo, pt)
        self.assertGreaterEqual(hi, pt)
        self.assertAlmostEqual(degradation_slope_mae(Y, P), 0.0, places=9)


def scenario(**kw):
    base = dict(lap=20, total_laps=60, forecast=np.array([85.0, 85.1, 85.2, 85.3, 85.4]),
                fresh_pace=83.0, fresh_deg=0.05, pit_loss=22.0)
    return PitScenario(**{**base, **kw})


class TestStrategy(unittest.TestCase):
    def test_closed_form_matches_brute_force(self):
        worn = np.linspace(85, 90, 12)
        fresh = np.linspace(83, 84, 12)
        got = race_time_by_pit_lap(worn, fresh, 22.0)
        want = [worn[:k].sum() + 22.0 + fresh[:12 - k].sum() for k in range(1, 12)]
        np.testing.assert_allclose(got, want)

    def test_extrapolation_continues_the_forecast_slope_and_never_improves(self):
        f = np.array([85.0, 85.1, 85.2, 85.3, 85.4])
        np.testing.assert_allclose(worn_curve(f, 8)[5:], [85.5, 85.6, 85.7], atol=1e-9)
        flat_down = worn_curve(f[::-1], 8)
        self.assertTrue(np.all(np.diff(flat_down[4:]) >= -1e-12))

    def test_no_wear_means_never_stop_when_not_compulsory(self):
        s = scenario(forecast=np.full(5, 83.0), fresh_deg=0.0, must_stop=False)
        rec = recommend(s)
        self.assertEqual((rec.action, rec.pit_lap), ("STAY_OUT", None))

    def test_heavy_wear_boxes_inside_the_forecast_window(self):
        s = scenario(forecast=np.array([85.0, 86.0, 87.0, 88.0, 89.0]), fresh_pace=83.0)
        rec = recommend(s)
        self.assertEqual(rec.action, "BOX")
        self.assertTrue(s.lap < rec.pit_lap <= s.lap + 5)
        self.assertGreater(rec.gain_vs_no_stop, 0)
        self.assertLessEqual(rec.window[0], rec.pit_lap)
        self.assertGreaterEqual(rec.window[1], rec.pit_lap)

    def test_bigger_pit_loss_never_pulls_the_stop_earlier(self):
        laps = [recommend(scenario(pit_loss=p)).pit_lap for p in (18, 22, 26, 30)]
        self.assertEqual(laps, sorted(laps))

    def test_compulsory_stop_is_always_scheduled(self):
        s = scenario(forecast=np.full(5, 83.0), fresh_deg=0.0, must_stop=True)
        self.assertIsNotNone(recommend(s).pit_lap)

    def test_payback_is_first_lap_cumulative_loss_exceeds_pit_loss(self):
        s = scenario(forecast=np.full(5, 85.0), fresh_pace=83.0, fresh_deg=0.0, pit_loss=22.0)
        self.assertEqual(recommend(s).payback_laps, 11)

    def test_last_lap_has_nothing_to_decide(self):
        self.assertIsNone(recommend(scenario(lap=59)).pit_lap)

    def test_last_lap_chart_still_writes(self):
        s = scenario(lap=59)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "last_lap.png"
            plot_recommendation(s, recommend(s), out, "last lap")
            self.assertTrue(out.exists())


class TestEndToEnd(unittest.TestCase):
    def test_demo_pipeline_produces_all_artifacts(self):
        from pitwall.demo import run_demo

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(root=Path(tmp))
            run_demo(cfg, include_nn=True, include_dl=True, nn_epochs=15, dl_epochs=10)
            for p in (
                cfg.dataset_path,
                cfg.splits_path,
                cfg.pit_loss_path,
                cfg.model_path,
                cfg.filter_report_path,
                cfg.reports_dir / "metrics.csv",
                cfg.reports_dir / "error_analysis.png",
                cfg.reports_dir / "model_comparison.png",
                cfg.reports_dir / "training_curves.png",
            ):
                self.assertTrue(p.exists(), p)
            self.assertTrue(list(cfg.reports_dir.glob("pit_*.png")))


if __name__ == "__main__":
    unittest.main()
