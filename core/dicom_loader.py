"""Load image DICOM files (single, multi-frame, or ZIP) and minimal spatial context."""
from __future__ import annotations

import io
import os
import re
import zipfile
from dataclasses import dataclass

import numpy as np
import pydicom

from desktop.i18n import tr

MAX_MB = 200
MAX_BYTES = MAX_MB * 1024 * 1024


class DicomLoadError(Exception):
    """User-facing error while loading a DICOM file or archive."""


@dataclass
class SliceRecord:
    filename: str
    modality: str
    body_part: str
    series_uid: str
    series_label: str
    plane: str
    contrast: str
    laterality: str
    view_position: str
    radiopharm: str
    spacing: str
    slice_number: int
    total_slices: int
    position_key: tuple
    image: np.ndarray  # 2D float32 array (HU for CT, raw/relative for others)
    patient: dict[str, str]
    pixel_spacing_mm: tuple[float, float] | None = None
    slice_thickness_mm: float | None = None
    hu_calibrated: bool = True
    orientation_labels: tuple[str, str] | None = None  # (right_edge_code, bottom_edge_code)


@dataclass
class StudyData:
    slices: list[SliceRecord]
    series_count: int
    series_names: list[str]
    primary_modality: str
    skipped: int = 0


def check_size(nbytes: int) -> None:
    if nbytes > MAX_BYTES:
        raise DicomLoadError(tr("حجم الملف يتجاوز الحد المسموح (200 ميغابايت)."))


def _clean(ds, tag: str) -> str:
    val = getattr(ds, tag, None)
    if val is None:
        return ""
    text = str(val).strip()
    return text if text and text.lower() != "none" else ""


def _num(val, default: float) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _axis_code_from_vec(vec) -> str:
    """Map a 3D LPS direction cosine vector to the dominant patient axis code (R/L/A/P/H/F)."""
    try:
        vals = [float(vec[0]), float(vec[1]), float(vec[2])]
    except Exception:
        return ""
    abs_vals = [abs(v) for v in vals]
    idx = int(np.argmax(abs_vals))
    if abs_vals[idx] < 0.5:
        return ""
    if idx == 0:
        return "L" if vals[0] > 0 else "R"
    if idx == 1:
        return "P" if vals[1] > 0 else "A"
    return "H" if vals[2] > 0 else "F"


def _extract_orientation_labels(ds) -> tuple[str, str] | None:
    """Return (right_edge_code, bottom_edge_code) using ImageOrientationPatient or PatientOrientation."""
    iop = getattr(ds, "ImageOrientationPatient", None)
    if iop is not None:
        try:
            vals = [float(x) for x in iop]
            if len(vals) == 6:
                r_code = _axis_code_from_vec(vals[:3])
                b_code = _axis_code_from_vec(vals[3:])
                if r_code and b_code:
                    return (r_code, b_code)
        except Exception:
            pass
    po = getattr(ds, "PatientOrientation", None)
    if po is not None:
        try:
            if len(po) >= 2:
                r_raw = str(po[0]).strip().upper()[:1]
                b_raw = str(po[1]).strip().upper()[:1]
                valid = {"R", "L", "A", "P", "H", "F"}
                if r_raw in valid and b_raw in valid:
                    return (r_raw, b_raw)
        except Exception:
            pass
    return None


def _infer_plane(ds) -> str:
    iop = getattr(ds, "ImageOrientationPatient", None)
    if iop is None:
        return ""
    try:
        vals = [float(x) for x in iop]
        if len(vals) != 6:
            return ""
        normal = np.abs(np.cross(np.asarray(vals[:3], dtype=np.float32), np.asarray(vals[3:], dtype=np.float32)))
        axis = int(np.argmax(normal))
        return ("Sagittal", "Coronal", "Axial")[axis] if normal[axis] >= 0.7 else ""
    except Exception:
        return ""


def _laterality_label(code: str) -> str:
    c = (code or "").strip().upper()
    if c == "R":
        return "R"
    if c == "L":
        return "L"
    if c == "B":
        return "B"
    return c


def _position_key(ds, fallback: list) -> tuple:
    try:
        ori = [float(x) for x in ds.ImageOrientationPatient]
        pos = [float(x) for x in ds.ImagePositionPatient]
        normal = np.cross(ori[:3], ori[3:])
        return (0, float(np.dot(normal, pos)), fallback)
    except Exception:
        pass
    try:
        return (1, float(ds.InstanceNumber), fallback)
    except Exception:
        return (2, 0.0, fallback)


def _natural(name: str) -> list:
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def _extract_patient(ds) -> dict[str, str]:
    return {
        "name": _clean(ds, "PatientName"),
        "id": _clean(ds, "PatientID"),
        "age": _clean(ds, "PatientAge"),
        "sex": _clean(ds, "PatientSex"),
    }


def _read_single_bytes(name: str, raw: bytes) -> list[SliceRecord]:
    with io.BytesIO(raw) as buf:
        ds = pydicom.dcmread(buf, force=True)
    if not hasattr(ds, "PixelData") and not hasattr(ds, "FloatPixelData") and not hasattr(ds, "DoubleFloatPixelData"):
        raise DicomLoadError(tr("هذا الملف من نوع DICOM بدون صورة (لا يحتوي على بيانات صورة)."))
    try:
        arr = ds.pixel_array.astype(np.float32)
    except Exception as exc:
        raise DicomLoadError(tr("تعذّر فتح الملف أو قراءة بيانات DICOM.")) from exc

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    samples = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    if samples > 1 and arr.ndim >= 3 and arr.shape[-1] == samples:
        arr = arr[..., :3].mean(axis=-1).astype(np.float32)

    modality = (_clean(ds, "Modality") or "OT").upper()
    hu_calibrated = True
    if modality == "CT":
        raw_slope = getattr(ds, "RescaleSlope", None)
        raw_intercept = getattr(ds, "RescaleIntercept", None)
        hu_calibrated = (raw_slope is not None) or (raw_intercept is not None)
        slope = _num(raw_slope, 1.0)
        intercept = _num(raw_intercept, 0.0)
        arr = arr * np.float32(slope) + np.float32(intercept)

    frames = []
    if arr.ndim == 2:
        frames = [arr]
    elif arr.ndim == 3:
        frames = [arr[i] for i in range(arr.shape[0])]
    elif arr.ndim == 4:
        frames = [arr[0, i] for i in range(arr.shape[1])] if arr.shape[1] > 1 else [arr[i, 0] for i in range(arr.shape[0])]
    else:
        frames = [arr.reshape((arr.shape[-2], arr.shape[-1]))]

    body_part = _clean(ds, "BodyPartExamined")
    series_uid = _clean(ds, "SeriesInstanceUID") or modality
    series_label = _clean(ds, "SeriesDescription") or _clean(ds, "ProtocolName") or modality
    plane = _infer_plane(ds)
    orientation_labels = _extract_orientation_labels(ds)
    contrast = _clean(ds, "ContrastBolusAgent")
    laterality = _laterality_label(_clean(ds, "ImageLaterality") or _clean(ds, "Laterality"))
    view_position = _clean(ds, "ViewPosition")
    spacing = _clean(ds, "SpacingBetweenSlices")
    pixel_spacing_mm = None
    raw_ps = getattr(ds, "PixelSpacing", None) or getattr(ds, "ImagerPixelSpacing", None)
    if raw_ps is not None:
        try:
            vals = [float(x) for x in raw_ps]
            if len(vals) >= 2 and vals[0] > 0 and vals[1] > 0:
                pixel_spacing_mm = (vals[0], vals[1])
        except Exception:
            pixel_spacing_mm = None
    raw_st = getattr(ds, "SliceThickness", None)
    slice_thickness_mm = None
    if raw_st is not None:
        try:
            st_val = float(raw_st)
            if st_val > 0:
                slice_thickness_mm = st_val
        except Exception:
            slice_thickness_mm = None
    if not spacing and slice_thickness_mm is not None:
        spacing = f"{slice_thickness_mm:g}"
    radiopharm = ""
    rp_seq = getattr(ds, "RadiopharmaceuticalInformationSequence", None)
    if rp_seq:
        radiopharm = _clean(rp_seq[0], "Radiopharmaceutical")
    patient = _extract_patient(ds)
    base_pos = _position_key(ds, _natural(name))

    out: list[SliceRecord] = []
    for idx, frame in enumerate(frames):
        pos = (base_pos[0], base_pos[1], base_pos[2], idx)
        out.append(SliceRecord(
            filename=name,
            modality=modality,
            body_part=body_part,
            series_uid=series_uid,
            series_label=series_label,
            plane=plane,
            contrast=contrast,
            laterality=laterality,
            view_position=view_position,
            radiopharm=radiopharm,
            spacing=spacing,
            slice_number=idx + 1,
            total_slices=len(frames),
            position_key=pos,
            image=frame.astype(np.float32),
            patient=patient,
            pixel_spacing_mm=pixel_spacing_mm,
            slice_thickness_mm=slice_thickness_mm,
            hu_calibrated=hu_calibrated,
            orientation_labels=orientation_labels,
        ))
    return out


def _finalize_study(records: list[SliceRecord], skipped: int = 0) -> StudyData:
    if not records:
        raise DicomLoadError(tr("لم يُعثر على أي ملف DICOM صوري داخل الملف المضغوط."))
    records.sort(key=lambda r: (r.series_uid, r.position_key))
    total = len(records)
    for idx, rec in enumerate(records, start=1):
        rec.slice_number = idx
        rec.total_slices = total
    seen_series: list[str] = []
    seen_uids: set[str] = set()
    for rec in records:
        if rec.series_uid not in seen_uids:
            seen_uids.add(rec.series_uid)
            if rec.series_label not in seen_series:
                seen_series.append(rec.series_label)
    return StudyData(
        slices=records,
        series_count=len(seen_uids),
        series_names=seen_series,
        primary_modality=records[0].modality,
        skipped=skipped,
    )


def load_study(path: str) -> StudyData:
    if not os.path.isfile(path):
        raise DicomLoadError(tr("تعذّر فتح الملف أو قراءة بيانات DICOM."))
    check_size(os.path.getsize(path))
    with open(path, "rb") as handle:
        raw = handle.read()
    name = os.path.basename(path)
    if name.lower().endswith(".zip"):
        try:
            zf = zipfile.ZipFile(io.BytesIO(raw), "r")
        except zipfile.BadZipFile as exc:
            raise DicomLoadError(tr("الملف المضغوط تالف أو غير صالح.")) from exc
        records: list[SliceRecord] = []
        skipped = 0
        with zf:
            members = [info for info in zf.infolist() if not info.is_dir()]
            check_size(sum(info.file_size for info in members))
            for info in members:
                if info.filename.startswith("__MACOSX/") or "/__MACOSX/" in info.filename:
                    continue
                base = info.filename.rsplit("/", 1)[-1]
                if base.startswith(".") or not base:
                    continue
                data = zf.read(info.filename)
                if len(data) < 132:
                    skipped += 1
                    continue
                if data[128:132] != b"DICM" and not base.lower().endswith((".dcm", ".dicom", ".ima")):
                    skipped += 1
                    continue
                try:
                    records.extend(_read_single_bytes(base, data))
                except DicomLoadError:
                    skipped += 1
        return _finalize_study(records, skipped=skipped)

    return _finalize_study(_read_single_bytes(name, raw), skipped=0)
