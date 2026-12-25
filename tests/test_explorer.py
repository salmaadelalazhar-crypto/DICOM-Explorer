"""Comprehensive unit tests for DICOM Explorer (NumPy + SciPy Focus Lens engine)."""
import importlib.util
import os
import re
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

if importlib.util.find_spec("pydicom") is None:
    sys.modules["pydicom"] = types.ModuleType("pydicom")

from core.dicom_loader import SliceRecord, StudyData
from core.region_analyzer import (
    analyze_focus,
    compare_region_across_series,
    find_largest_asymmetry,
    lens_axis_bounds,
    lens_steps,
    opposite_breast_mean_for,
    quick_context_text,
    study_summary_text,
)
from desktop.i18n import select_language


def _rec(
    modality,
    img,
    series_uid="S1",
    series_label=None,
    laterality="",
    plane="Axial",
    spacing="2.0",
    num=1,
    ps=(1.0, 1.0),
    hu_calibrated=True,
    contrast="",
):
    return SliceRecord(
        filename=f"{modality.lower()}_{num}.dcm",
        modality=modality,
        body_part="TEST",
        series_uid=series_uid,
        series_label=series_label or modality,
        plane=plane,
        contrast=contrast,
        laterality=laterality,
        view_position="MLO" if modality == "MG" else "",
        radiopharm="FDG" if modality == "PT" else "",
        spacing=spacing,
        slice_number=num,
        total_slices=1,
        position_key=(0, float(num), [num]),
        image=img.astype(np.float32),
        patient={"name": "Hidden"},
        pixel_spacing_mm=ps,
        slice_thickness_mm=2.0,
        hu_calibrated=hu_calibrated,
    )


class ExplorerTests(unittest.TestCase):
    def test_language_selection(self):
        self.assertEqual(select_language("ar-EG"), "ar")
        self.assertEqual(select_language("en-US"), "en")
        self.assertEqual(select_language("de-DE"), "en")
        self.assertEqual(select_language(None), "en")

    def test_overlapping_focus_lens_covers_border(self):
        self.assertEqual(lens_steps(3), 5)
        b0 = lens_axis_bounds(120, 3, 0)
        b1 = lens_axis_bounds(120, 3, 1)
        # Position 1 overlaps position 0 and cleanly centers around 40 (the old rigid 3x3 seam)
        self.assertLess(b1[0], b0[1])
        self.assertLess(b1[0], 40)
        self.assertGreater(b1[1], 40)

    def test_ct_7_tissues_and_dominant_majority(self):
        img = np.full((60, 60), -750.0, dtype=np.float32)  # lung tissue (not free air!)
        img[:, 30:] = 45.0  # soft tissue
        img[26:34, 32:38] = 650.0  # dense bone cluster
        rec = _rec("CT", img, ps=(0.8, 0.8))
        with patch.dict(os.environ, {"DICOM_EXPLORER_LANG": "ar"}):
            reg = analyze_focus(rec, 3, 2, 2)
        self.assertIn("نسيج رئة", reg.description)
        self.assertIn("أنسجة رخوة", reg.description)
        self.assertIn("ملم", reg.description)
        self.assertTrue(reg.bright_spot)

    def test_bone_cleft_and_exception_warnings(self):
        img = np.full((60, 60), 600.0, dtype=np.float32)  # dense bone
        img[28:30, 12:48] = -100.0  # thin linear low-density cleft
        rec = _rec("CT", img, ps=None, hu_calibrated=False, contrast="IV")
        with patch.dict(os.environ, {"DICOM_EXPLORER_LANG": "ar"}):
            reg = analyze_focus(rec, 3, 2, 2)
            ctx = quick_context_text(rec)
        self.assertIn("شق خطي", reg.description)
        self.assertIn("المعايرة", reg.description)
        self.assertIn("صبغة", ctx)
        self.assertIn("بالبكسل", ctx)

    def test_3d_slice_span_and_small_subtle_focus(self):
        slices = []
        for idx in range(5):
            arr = np.full((64, 64), 45.0, dtype=np.float32)
            if 1 <= idx <= 3:
                arr[28:36, 28:36] = 220.0
            slices.append(_rec("CT", arr, num=idx + 1))
        study = StudyData(slices=slices, series_count=1, series_names=["CT"], primary_modality="CT")
        with patch.dict(os.environ, {"DICOM_EXPLORER_LANG": "ar"}):
            reg = analyze_focus(slices[2], 3, 2, 2, prev_rec=slices[1], study=study, slice_idx=2)
        self.assertIn("جزء", reg.description)
        self.assertIn("الشريحة", reg.description)

    def test_mri_multi_sequence_and_zero_arabic_in_english(self):
        t1 = np.full((48, 48), 20.0, dtype=np.float32)
        t1[18:30, 18:30] = 10.0
        t2 = np.full((48, 48), 20.0, dtype=np.float32)
        t2[18:30, 18:30] = 180.0
        study = StudyData(
            slices=[
                _rec("MR", t1, series_uid="T1", series_label="T1", num=1),
                _rec("MR", t2, series_uid="T2", series_label="T2", num=2),
            ],
            series_count=2,
            series_names=["T1", "T2"],
            primary_modality="MR",
        )
        ar_re = re.compile(r"[\u0600-\u06FF]")
        with patch.dict(os.environ, {"DICOM_EXPLORER_LANG": "en"}):
            reg = analyze_focus(study.slices[1], 3, 2, 2, study=study, slice_idx=1)
            cmp_text = compare_region_across_series(study, 2, 2, 3)
            summ = study_summary_text(study, 3)
            ctx = quick_context_text(study.slices[0])
        for text in (reg.description, cmp_text, summ, ctx):
            self.assertIsNone(ar_re.search(text), f"Leaked Arabic in EN mode: {text}")
        self.assertIn("T1", cmp_text)
        self.assertIn("T2", cmp_text)

    def test_mg_us_pet_and_asymmetry(self):
        rec_r = _rec("MG", np.full((36, 36), 100.0, dtype=np.float32), laterality="R", num=1)
        rec_l = _rec("MG", np.full((36, 36), 200.0, dtype=np.float32), laterality="L", num=2)
        mg_study = StudyData(slices=[rec_r, rec_l], series_count=1, series_names=["MG"], primary_modality="MG")
        opp = opposite_breast_mean_for(mg_study, rec_r)
        self.assertEqual(opp, 200.0)
        with patch.dict(os.environ, {"DICOM_EXPLORER_LANG": "ar"}):
            g_mg = analyze_focus(rec_r, 3, 2, 2, opposite_breast_mean=opp)
        self.assertIn("الثدي المقابل", g_mg.description)

        rng = np.random.default_rng(42)
        us_img = 100.0 + rng.normal(0, 8, (48, 48)).astype(np.float32)
        with patch.dict(os.environ, {"DICOM_EXPLORER_LANG": "en"}):
            g_us = analyze_focus(_rec("US", us_img), 3, 2, 2)
        self.assertTrue(g_us.description)

        pet_img = np.full((48, 48), 10.0, dtype=np.float32)
        pet_img[16:32, 16:32] = 300.0
        with patch.dict(os.environ, {"DICOM_EXPLORER_LANG": "en"}):
            g_pt = analyze_focus(_rec("PT", pet_img), 3, 2, 2)
        self.assertIn("high-activity focus", g_pt.description.lower())

        asym_img = np.full((36, 36), 50.0, dtype=np.float32)
        asym_img[12:24, 0:12] = 240.0
        asym_study = StudyData(slices=[_rec("CR", asym_img)], series_count=1, series_names=["CR"], primary_modality="CR")
        best = find_largest_asymmetry(asym_study, 3)
        self.assertIsNotNone(best)


if __name__ == "__main__":
    unittest.main()
