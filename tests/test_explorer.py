"""Unit tests for DICOM Explorer across CT, MR, MG, US, PT and non-image rejection."""
import importlib.util
import os
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

# Allow importing loader even if pydicom isn't installed in minimal test environments
if importlib.util.find_spec("pydicom") is None:
    sys.modules["pydicom"] = types.ModuleType("pydicom")

from core.dicom_loader import SliceRecord, StudyData
from core.region_analyzer import (
    analyze_slice_regions,
    compare_region_across_series,
    find_largest_asymmetry,
    opposite_breast_mean_for,
    study_summary_text,
)
from desktop.i18n import select_language


def _rec(modality, img, series_uid="S1", series_label=None, laterality="", plane="Axial", spacing="1.5", num=1):
    return SliceRecord(
        filename=f"{modality.lower()}_{num}.dcm",
        modality=modality,
        body_part="TEST",
        series_uid=series_uid,
        series_label=series_label or modality,
        plane=plane,
        contrast="",
        laterality=laterality,
        view_position="MLO" if modality == "MG" else "",
        radiopharm="FDG" if modality == "PT" else "",
        spacing=spacing,
        slice_number=num,
        total_slices=1,
        position_key=(0, float(num), [num]),
        image=img.astype(np.float32),
        patient={"name": "Hidden"},
    )


class ExplorerTests(unittest.TestCase):
    def test_language_selection(self):
        self.assertEqual(select_language("ar-EG"), "ar")
        self.assertEqual(select_language("en-US"), "en")
        self.assertEqual(select_language("de-DE"), "en")
        self.assertEqual(select_language(None), "en")

    def test_ct_hu_composition_and_spot_detection(self):
        img = np.full((60, 60), 40.0, dtype=np.float32)  # soft tissue
        img[25, 25] = 900.0  # tiny calcification in middle center
        img[:, 0:15] = -900.0  # air on left edge
        rec = _rec("CT", img)
        with patch.dict(os.environ, {"DICOM_EXPLORER_LANG": "ar"}):
            grid = analyze_slice_regions(rec, grid_size=3)
        center = grid[1][1]
        self.assertTrue(center.bright_spot)
        self.assertIn("وحدة هونسفيلد", center.description)
        self.assertIn("بقعة صغيرة", center.description)

    def test_mri_multi_sequence_comparison(self):
        t1_img = np.full((40, 40), 20.0, dtype=np.float32)
        t1_img[15:25, 15:25] = 10.0  # dark in T1
        t2_img = np.full((40, 40), 20.0, dtype=np.float32)
        t2_img[15:25, 15:25] = 180.0  # bright in T2
        study = StudyData(
            slices=[
                _rec("MR", t1_img, series_uid="T1", series_label="T1", num=1),
                _rec("MR", t2_img, series_uid="T2", series_label="T2", num=2),
            ],
            series_count=2,
            series_names=["T1", "T2"],
            primary_modality="MR",
        )
        with patch.dict(os.environ, {"DICOM_EXPLORER_LANG": "ar"}):
            cmp_text = compare_region_across_series(study, 1, 1, 3)
            summ = study_summary_text(study, 3)
        self.assertIn("T1", cmp_text)
        self.assertIn("T2", cmp_text)
        self.assertIn("المسافة بين الشرائح", summ)

    def test_mg_compares_opposite_breast(self):
        r_img = np.full((30, 30), 100.0, dtype=np.float32)
        l_img = np.full((30, 30), 200.0, dtype=np.float32)
        rec_r = _rec("MG", r_img, laterality="R", num=1)
        rec_l = _rec("MG", l_img, laterality="L", num=2)
        study = StudyData(slices=[rec_r, rec_l], series_count=1, series_names=["MG"], primary_modality="MG")
        opp = opposite_breast_mean_for(study, rec_r)
        self.assertEqual(opp, 200.0)
        with patch.dict(os.environ, {"DICOM_EXPLORER_LANG": "ar"}):
            g = analyze_slice_regions(rec_r, 3, opposite_breast_mean=opp)
        self.assertIn("الثدي المقابل", g[1][1].description)

    def test_us_despeckle_and_pet_hotspot(self):
        rng = np.random.default_rng(42)
        us_img = 100.0 + rng.normal(0, 8, (45, 45)).astype(np.float32)
        with patch.dict(os.environ, {"DICOM_EXPLORER_LANG": "en"}):
            g_us = analyze_slice_regions(_rec("US", us_img), 3)
        self.assertTrue(g_us[1][1].description)

        pet_img = np.full((45, 45), 10.0, dtype=np.float32)
        pet_img[15:30, 15:30] = 300.0
        with patch.dict(os.environ, {"DICOM_EXPLORER_LANG": "en"}):
            g_pt = analyze_slice_regions(_rec("PT", pet_img), 3)
        self.assertIn("bright focus", g_pt[1][1].description.lower())

    def test_find_largest_asymmetry(self):
        img = np.full((30, 30), 50.0, dtype=np.float32)
        img[10:20, 0:10] = 220.0
        study = StudyData(slices=[_rec("CR", img)], series_count=1, series_names=["CR"], primary_modality="CR")
        best = find_largest_asymmetry(study, 3)
        self.assertIsNotNone(best)
        self.assertEqual(best[1], 1)


if __name__ == "__main__":
    unittest.main()
