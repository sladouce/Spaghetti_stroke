from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from meal_single_case.features import build_spatial_gaze_features  # noqa: E402
from meal_single_case.preprocessing import object_laterality_audit_rows  # noqa: E402
from meal_single_case.spatial_visualizations import (  # noqa: E402
    normalized_heatmap,
    smoothed_horizontal_density,
)
from meal_single_case.statistics import (  # noqa: E402
    _case_laterality,
    benjamini_hochberg,
    crawford_howell,
)
from meal_single_case.sensitivity import (  # noqa: E402
    build_spatial_gaze_features_for_scenario,
    patient_leave_one_reference_out_results,
    reference_pseudocase_results,
)


class StatisticsTests(unittest.TestCase):
    def test_benjamini_hochberg_known_values(self) -> None:
        p = pd.Series([0.01, 0.02, 0.20, 0.50])
        observed = benjamini_hochberg(p).to_numpy()
        expected = np.array([0.04, 0.04, 0.20 * 4 / 3, 0.50])
        np.testing.assert_allclose(observed, expected)

    def test_crawford_howell_matches_formula(self) -> None:
        controls = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        case = 8.0
        t_value, p_value = crawford_howell(case, controls)
        expected = (case - controls.mean()) / (
            controls.std(ddof=1) * np.sqrt((len(controls) + 1) / len(controls))
        )
        self.assertAlmostEqual(t_value, expected)
        self.assertGreater(p_value, 0)
        self.assertLess(p_value, 1)


class FeatureTests(unittest.TestCase):
    def test_spatial_region_boundaries(self) -> None:
        gaze = pd.DataFrame(
            {
                "participant": ["C01"] * 5,
                "group": ["comparison"] * 5,
                "gaze_laterality_deg": [-20.0, -10.0, 0.0, 10.0, 20.0],
            }
        )
        features, _ = build_spatial_gaze_features(gaze, 47.5, 10.0)
        values = features.set_index("feature")["value"]
        self.assertAlmostEqual(values["gaze_prop_left"], 0.2)
        self.assertAlmostEqual(values["gaze_prop_center"], 0.6)
        self.assertAlmostEqual(values["gaze_prop_right"], 0.2)
        self.assertAlmostEqual(values["gaze_left_minus_right"], 0.0)

    def test_object_laterality_audit_uses_plate_relative_x_sign(self) -> None:
        timeline = pd.DataFrame(
            {
                "Frame": [1, 2, 3, 4],
                "Fixated Object": ["grinder", "grinder", "glass", "glass"],
            }
        )
        gaze = pd.DataFrame(
            {
                "Frame": [1, 2, 3, 4],
                "Relative X": [-220.0, -180.0, 160.0, 240.0],
            }
        )
        audit = pd.DataFrame(
            object_laterality_audit_rows(
                "C01",
                "comparison",
                timeline,
                gaze,
                {"left": "grinder", "right": "glass"},
            )
        ).set_index("object")
        self.assertEqual(audit.loc["grinder", "empirical_side_from_median"], "left")
        self.assertEqual(audit.loc["glass", "empirical_side_from_median"], "right")
        self.assertTrue(bool(audit["matches_configured_side"].all()))

    def test_heatmap_is_within_participant_normalized(self) -> None:
        heatmap, _, _, count = normalized_heatmap(
            np.array([-20.0, 0.0, 20.0, 80.0]),
            np.array([-100.0, 0.0, 100.0, 0.0]),
            x_limit_deg=47.5,
            y_min_px=-1200,
            y_max_px=1000,
            bins_x=20,
            bins_y=20,
            sigma_bins=1.0,
        )
        self.assertEqual(count, 3)
        self.assertAlmostEqual(float(heatmap.sum()), 1.0)

    def test_density_integrates_to_one(self) -> None:
        x, density, count = smoothed_horizontal_density(
            np.array([-20.0, -10.0, 0.0, 10.0, 20.0, 90.0]),
            x_limit_deg=47.5,
            bins=60,
            sigma_bins=1.0,
        )
        integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        self.assertEqual(count, 5)
        self.assertAlmostEqual(float(integrate(density, x)), 1.0, places=6)

    def test_directional_labels_match_confirmed_object_layout(self) -> None:
        self.assertEqual(
            _case_laterality("proportion_grinder_minus_glass", 0.1), "leftward"
        )
        self.assertEqual(
            _case_laterality("proportion_grinder_minus_glass", -0.1), "rightward"
        )
        self.assertEqual(_case_laterality("gaze_mean_deg", -2.0), "leftward")
        self.assertEqual(_case_laterality("gaze_mean_deg", 2.0), "rightward")


class SensitivityTests(unittest.TestCase):
    @staticmethod
    def _single_feature_table() -> pd.DataFrame:
        values = [0.0, 1.0, 2.0, 3.0, 10.0, 8.0]
        participants = ["C1", "C2", "C3", "C4", "C5", "Patient 1"]
        groups = ["comparison"] * 5 + ["patient"]
        return pd.DataFrame(
            {
                "participant": participants,
                "group": groups,
                "domain": "gaze",
                "family": "toy_family",
                "feature": "gaze_mean_deg",
                "label": "Toy gaze mean",
                "unit": "degrees",
                "value": values,
                "description": "Synthetic test feature.",
                "directional_interpretation": "Negative = left; positive = right.",
                "primary": True,
            }
        )

    def test_reference_pseudocase_removes_the_tested_control(self) -> None:
        results = reference_pseudocase_results(
            self._single_feature_table(), "comparison", 0.05
        )
        self.assertEqual(len(results), 5)
        extreme = results[results["pseudo_case"].eq("C5")].iloc[0]
        self.assertEqual(extreme["n_reference_remaining"], 4)
        self.assertAlmostEqual(extreme["reference_mean"], 1.5)
        self.assertTrue(bool(extreme["significant_nominal"]))
        self.assertAlmostEqual(
            extreme["crawford_howell_p"],
            extreme["p_fdr_within_pseudocase_family"],
        )

    def test_patient_leave_one_reference_out_runs_every_omission(self) -> None:
        baseline, leave_one_out, summary = patient_leave_one_reference_out_results(
            self._single_feature_table(),
            "comparison",
            "patient",
            ["Patient 1"],
            0.05,
        )
        self.assertEqual(len(baseline), 1)
        self.assertEqual(len(leave_one_out), 5)
        self.assertEqual(summary.loc[0, "n_reference_omissions"], 5)
        self.assertSetEqual(
            set(leave_one_out["omitted_reference"]),
            {"C1", "C2", "C3", "C4", "C5"},
        )

    def test_boundary_assignment_is_explicit_and_exhaustive(self) -> None:
        gaze = pd.DataFrame(
            {
                "participant": ["C1"] * 5,
                "group": ["comparison"] * 5,
                "gaze_laterality_px": [-47.5, -10.0, 0.0, 10.0, 47.5],
            }
        )
        inclusive, inclusive_qc = build_spatial_gaze_features_for_scenario(
            gaze,
            pixels_to_degrees=1.0,
            gaze_limit_degrees=47.5,
            central_half_width_degrees=10.0,
            include_outer_boundary=True,
            include_central_boundary=True,
        )
        strict, strict_qc = build_spatial_gaze_features_for_scenario(
            gaze,
            pixels_to_degrees=1.0,
            gaze_limit_degrees=47.5,
            central_half_width_degrees=10.0,
            include_outer_boundary=False,
            include_central_boundary=False,
        )
        inclusive_values = inclusive.set_index("feature")["value"]
        strict_values = strict.set_index("feature")["value"]
        self.assertAlmostEqual(inclusive_values["gaze_prop_center"], 3 / 5)
        self.assertAlmostEqual(strict_values["gaze_prop_center"], 1 / 3)
        self.assertAlmostEqual(strict_values["gaze_prop_left"], 1 / 3)
        self.assertAlmostEqual(strict_values["gaze_prop_right"], 1 / 3)
        self.assertEqual(inclusive_qc.loc[0, "n_samples_in_window"], 5)
        self.assertEqual(strict_qc.loc[0, "n_samples_in_window"], 3)
        self.assertEqual(
            inclusive_qc.loc[0, "samples_exactly_on_outer_boundary"], 2
        )
        self.assertEqual(
            inclusive_qc.loc[0, "samples_exactly_on_central_boundary"], 2
        )


class ReadGazeTests(unittest.TestCase):
    def test_gaze_laterality_is_eye_in_head_plus_head_direction(self) -> None:
        from meal_single_case.config import read_gaze

        frame = pd.DataFrame({"participant": ["C01"] * 3, "group": ["comparison"] * 3, "time_s": [0.0, 0.04, 0.08],
                              "gaze_x_px": [-225, 40, 300], "gaze_y_px": [304, 0, -20],
                              "plate_x_px": [133, -60, 120], "plate_y_px": [325, 10, 5],
                              "plate_centre_unchanged_s": [0.0, 0.04, 0.04],
                              "object_under_gaze": ["plate", "plate", "glass"]})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gaze_frames.csv"
            frame.to_csv(path, index=False)
            gaze = read_gaze(path, {"pixels_to_degrees": 0.0587})
        np.testing.assert_array_equal(gaze["gaze_laterality_px"], [-358, 100, 180])
        np.testing.assert_array_equal(gaze["gaze_vertical_px"], [-21, -10, -25])
        np.testing.assert_allclose(gaze["gaze_laterality_deg"], [-21.0146, 5.87, 10.566])
        np.testing.assert_allclose(gaze["eye_in_head_deg"] + gaze["head_direction_deg"],
                                   gaze["gaze_laterality_px"] * 0.0587)
        self.assertGreater(gaze["head_direction_deg"].iloc[1], 0)   # plate left of centre: head right of plate


if __name__ == "__main__":
    unittest.main()
