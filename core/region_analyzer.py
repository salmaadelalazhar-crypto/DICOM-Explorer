"""Deterministic spatial region analysis for ALL image DICOM modalities (NumPy only)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.dicom_loader import SliceRecord, StudyData
from desktop.i18n import is_arabic, tr

GRID_LEVELS = (3, 5, 8)  # 9, 25, 64 zones

_MODALITY_KEYS = {
    "CT": "أشعة مقطعية (CT)",
    "MR": "رنين مغناطيسي (MRI)",
    "CR": "أشعة سينية (CR)",
    "DX": "أشعة سينية رقمية (DX)",
    "US": "موجات فوق صوتية (US)",
    "MG": "تصوير الثدي (MG)",
    "PT": "تصوير بوزيتروني (PET)",
    "NM": "طب نووي (NM)",
    "XA": "تصوير الأوعية (XA)",
}

_CT_EDGES = np.array([-700.0, -400.0, -30.0, 25.0, 150.0, 500.0])
_CT_NAMES = (
    "هواء",
    "رئة",
    "دهون",
    "سوائل",
    "أنسجة رخوة",
    "عظم إسفنجي",
    "عظم كثيف",
)


@dataclass
class RegionInfo:
    row: int
    col: int
    grid_size: int
    label: str
    mean_val: float
    min_val: float
    max_val: float
    percentile_rank: float
    homogeneity: str  # "smooth" | "moderate" | "mixed"
    asymmetry_pct: float
    asymmetry_dir: int  # 1 higher, -1 lower, 0 similar
    distinct_from_neighbors: bool
    bright_spot: bool
    dark_spot: bool
    has_edge: bool
    description: str


def modality_label(code: str) -> str:
    return tr(_MODALITY_KEYS[code]) if code in _MODALITY_KEYS else code


def grid_level_label(grid_size: int) -> str:
    if grid_size == 3:
        return tr("نظرة عامة (9 مناطق)")
    if grid_size == 5:
        return tr("تفصيل متوسط (25 منطقة)")
    return tr("تفصيل دقيق (64 منطقة)")


def region_name(row: int, col: int, grid_size: int) -> str:
    if grid_size == 3:
        if row == 1 and col == 1:
            return tr("المنتصف")
        v = (tr("أعلى"), tr("وسط"), tr("أسفل"))[row]
        h = (tr("يمين"), tr("المركز"), tr("يسار"))[col]
        return f"{v} {h}"
    v_idx = 0 if row < grid_size / 3 else (2 if row >= 2 * grid_size / 3 else 1)
    h_idx = 0 if col < grid_size / 3 else (2 if col >= 2 * grid_size / 3 else 1)
    v = (tr("أعلى"), tr("وسط"), tr("أسفل"))[v_idx]
    h = (tr("يمين"), tr("المركز"), tr("يسار"))[h_idx]
    return f"{v} {h} — {tr('صف {v0} عمود {v1}', v0=row + 1, v1=col + 1)}"


def _median3x3(img: np.ndarray) -> np.ndarray:
    """Fast vectorized 3x3 median despeckle filter (used for ultrasound speckle reduction)."""
    if img.shape[0] < 3 or img.shape[1] < 3:
        return img
    p = np.pad(img, 1, mode="edge")
    neighbors = [
        p[dy : dy + img.shape[0], dx : dx + img.shape[1]]
        for dy in range(3)
        for dx in range(3)
    ]
    return np.median(np.stack(neighbors, axis=0), axis=0).astype(np.float32)


def _sobel_strength(img: np.ndarray) -> np.ndarray:
    """Gradient magnitude using 3x3 Sobel kernels (pure NumPy)."""
    if img.shape[0] < 3 or img.shape[1] < 3:
        return np.zeros_like(img)
    p = np.pad(img, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2 * p[1:-1, :-2] + 2 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]
    )
    return np.hypot(gx, gy).astype(np.float32)


def _bounds(length: int, count: int, idx: int) -> tuple[int, int]:
    if length <= 0:
        return 0, 0
    start = min(int(round(idx * length / count)), length - 1)
    end = max(start + 1, min(length, int(round((idx + 1) * length / count))))
    return start, end


def _intensity_word(pct: float) -> str:
    if pct < 15:
        return tr("منخفضة جداً")
    if pct < 35:
        return tr("منخفضة")
    if pct < 65:
        return tr("متوسطة")
    if pct < 85:
        return tr("مرتفعة")
    return tr("شديدة الارتفاع")


def _ct_tissue_word(hu: float) -> str:
    idx = int(np.searchsorted(_CT_EDGES, hu, side="right"))
    return tr(_CT_NAMES[idx])


def _ct_tissue_parts(patch: np.ndarray) -> list[tuple[str, float]]:
    total = float(patch.size) or 1.0
    return [
        (tr("هواء"), float(np.sum(patch < -200)) * 100.0 / total),
        (tr("دهون"), float(np.sum((patch >= -200) & (patch < -20))) * 100.0 / total),
        (tr("أنسجة رخوة"), float(np.sum((patch >= -20) & (patch < 100))) * 100.0 / total),
        (tr("عظم"), float(np.sum(patch >= 100)) * 100.0 / total),
    ]


def _ct_dominant_tissue(patch: np.ndarray) -> str:
    parts = _ct_tissue_parts(patch)
    return max(parts, key=lambda item: item[1])[0]


def _ct_composition_text(patch: np.ndarray) -> str:
    parts = _ct_tissue_parts(patch)
    kept = [f"{pct:.0f}% {name}" for name, pct in parts if pct >= 3.0]
    sep = "، " if is_arabic() else ", "
    return sep.join(kept) if kept else f"100% {_ct_dominant_tissue(patch)}"


def _prepare_slice(rec: SliceRecord) -> tuple[np.ndarray, np.ndarray]:
    img = rec.image.astype(np.float32)
    # Ultrasound carries strong speckle noise: apply light 3x3 despeckle filter for stability
    if rec.modality == "US":
        img = _median3x3(img)
    edges = _sobel_strength(img)
    return img, edges


def analyze_slice_regions(
    rec: SliceRecord,
    grid_size: int = 3,
    prev_rec: SliceRecord | None = None,
    opposite_breast_mean: float | None = None,
) -> list[list[RegionInfo]]:
    img, edges = _prepare_slice(rec)
    h, w = img.shape
    global_min = float(np.percentile(img, 1))
    global_max = float(np.percentile(img, 99))
    global_span = max(global_max - global_min, 1e-5)
    global_edge_ref = max(float(np.percentile(edges, 85)), 1e-5)

    means = np.zeros((grid_size, grid_size), dtype=np.float32)
    patches: list[list[np.ndarray]] = []
    edge_means = np.zeros((grid_size, grid_size), dtype=np.float32)
    for r in range(grid_size):
        row_p = []
        r0, r1 = _bounds(h, grid_size, r)
        for c in range(grid_size):
            c0, c1 = _bounds(w, grid_size, c)
            p = img[r0:r1, c0:c1]
            row_p.append(p)
            means[r, c] = float(np.mean(p))
            edge_means[r, c] = float(np.mean(edges[r0:r1, c0:c1]))
        patches.append(row_p)

    prev_img = _prepare_slice(prev_rec)[0] if prev_rec is not None and prev_rec.image.shape == img.shape else None

    grid: list[list[RegionInfo]] = []
    for r in range(grid_size):
        out_row: list[RegionInfo] = []
        for c in range(grid_size):
            p = patches[r][c]
            m = float(means[r, c])
            p_min = float(np.min(p))
            p_max = float(np.max(p))
            p_med = float(np.median(p))
            p_std = float(np.std(p))
            pct_rank = float(np.mean(img <= m) * 100.0)
            i_word = _intensity_word(pct_rank)

            rel_std = p_std / global_span
            if rel_std < 0.08:
                homog_key = "smooth"
                homog_line = tr("المنطقة ملساء ومتجانسة.")
            elif rel_std < 0.18:
                homog_key = "moderate"
                homog_line = tr("المنطقة متجانسة نسبياً.")
            else:
                homog_key = "mixed"
                homog_line = tr("المنطقة مختلطة وغير متجانسة.")

            # Isolated bright / dark spot detection (resistant to flat noise and global bimodality)
            spot_thresh = max(global_span * 0.35, 3.0 * max(p_std, 1.0))
            bright_spot = bool(p.size >= 9 and (p_max - p_med) > spot_thresh)
            dark_spot = bool(p.size >= 9 and (p_med - p_min) > spot_thresh)
            # Ultrasound despeckle keeps edge detection realistic
            edge_thresh = 1.45 if rec.modality == "US" else 1.15
            has_edge = bool(edge_means[r, c] > global_edge_ref * edge_thresh)

            # Mirror comparison (skipped for single-breast MG inside one image)
            mirror_c = grid_size - 1 - c
            asym_pct = 0.0
            asym_dir = 0
            if rec.modality != "MG" and mirror_c != c:
                opp = float(means[r, mirror_c])
                denom = max(abs(opp), global_span * 0.15, 1e-5)
                diff = m - opp
                asym_pct = abs(diff) * 100.0 / denom
                if asym_pct >= 12.0:
                    asym_dir = 1 if diff > 0 else -1

            # Neighbor comparison
            nbr_vals = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < grid_size and 0 <= nc < grid_size:
                        nbr_vals.append(float(means[nr, nc]))
            distinct = bool(nbr_vals and abs(m - float(np.mean(nbr_vals))) > global_span * 0.20)

            lbl = region_name(r, c, grid_size)
            sentences = [f"{lbl}."]

            if rec.modality == "CT":
                sentences.append(tr("كثافة {v0} مقارنة بباقي الشريحة.", v0=i_word))
                sentences.append(tr(
                    "متوسط الكثافة {v0:.0f} وحدة هونسفيلد (يتراوح من {v1:.0f} إلى {v2:.0f}).",
                    v0=m, v1=p_min, v2=p_max,
                ))
                sentences.append(tr("النسيج الغالب: {v0}.", v0=_ct_dominant_tissue(p)))
                sentences.append(tr("التكوين: {v0}.", v0=_ct_composition_text(p)))
            else:
                sentences.append(tr("إشارة {v0} نسبياً (أعلى من {v1:.0f}% من الشريحة).", v0=i_word, v1=pct_rank))
                if rec.modality in ("PT", "NM") and pct_rank >= 85.0:
                    top_pct = max(1.0, 100.0 - pct_rank)
                    sentences.append(tr("بؤرة ساطعة بارزة نسبياً (ضمن أعلى {v0:.0f}% نشاطاً في الشريحة).", v0=top_pct))

            sentences.append(homog_line)
            if bright_spot:
                sentences.append(tr("توجد داخلها بقعة صغيرة أكثر سطوعاً أو كثافة من محيطها."))
            if dark_spot:
                sentences.append(tr("توجد داخلها بقعة صغيرة أغمق أو أقل كثافة من محيطها."))
            if has_edge:
                sentences.append(tr("تمر بها حافة واضحة تفصل بين منطقتين."))

            if rec.modality == "MG" and opposite_breast_mean is not None:
                diff_b = m - opposite_breast_mean
                pct_b = abs(diff_b) * 100.0 / max(abs(opposite_breast_mean), global_span * 0.15, 1e-5)
                if pct_b < 12.0:
                    sentences.append(tr("مقارنة مع الثدي المقابل في الفحص: متقاربة."))
                elif diff_b > 0:
                    sentences.append(tr("مقارنة مع الثدي المقابل في الفحص: أعلى بنسبة {v0:.0f}%.", v0=pct_b))
                else:
                    sentences.append(tr("مقارنة مع الثدي المقابل في الفحص: أقل بنسبة {v0:.0f}%.", v0=pct_b))
            elif rec.modality != "MG" and mirror_c != c:
                if asym_dir == 0:
                    sentences.append(tr("مماثلة للجهة المقابلة."))
                elif asym_dir > 0:
                    sentences.append(tr("أعلى من الجهة المقابلة بنسبة {v0:.0f}%.", v0=asym_pct))
                else:
                    sentences.append(tr("أقل من الجهة المقابلة بنسبة {v0:.0f}%.", v0=asym_pct))

            sentences.append(
                tr("مختلفة بوضوح عن المناطق المجاورة لها.") if distinct else tr("امتداد طبيعي للمناطق المجاورة.")
            )

            if prev_img is not None:
                r0, r1 = _bounds(h, grid_size, r)
                c0, c1 = _bounds(w, grid_size, c)
                prev_m = float(np.mean(prev_img[r0:r1, c0:c1]))
                delta = m - prev_m
                if abs(delta) > global_span * 0.10:
                    sentences.append(
                        tr("مقارنة بالشريحة السابقة: ترتفع الشدة هنا.")
                        if delta > 0
                        else tr("مقارنة بالشريحة السابقة: تنخفض الشدة هنا.")
                    )
                else:
                    sentences.append(tr("مقارنة بالشريحة السابقة: الشدة متقاربة."))

            out_row.append(RegionInfo(
                row=r,
                col=c,
                grid_size=grid_size,
                label=lbl,
                mean_val=m,
                min_val=p_min,
                max_val=p_max,
                percentile_rank=pct_rank,
                homogeneity=homog_key,
                asymmetry_pct=asym_pct,
                asymmetry_dir=asym_dir,
                distinct_from_neighbors=distinct,
                bright_spot=bright_spot,
                dark_spot=dark_spot,
                has_edge=has_edge,
                description=" ".join(sentences),
            ))
        grid.append(out_row)
    return grid


def find_largest_asymmetry(study: StudyData, grid_size: int = 3) -> tuple[int, int, int, str, float] | None:
    best = None
    for s_idx, rec in enumerate(study.slices):
        if rec.modality == "MG":
            continue
        grid = analyze_slice_regions(rec, grid_size=grid_size)
        for row in grid:
            for reg in row:
                if reg.asymmetry_dir != 0:
                    if best is None or reg.asymmetry_pct > best[4]:
                        best = (s_idx, reg.row, reg.col, reg.label, reg.asymmetry_pct)
    return best


def compare_region_across_series(study: StudyData, row: int, col: int, grid_size: int) -> str | None:
    if study.series_count < 2:
        return None
    by_series: dict[str, SliceRecord] = {}
    for rec in study.slices:
        if rec.series_uid not in by_series:
            by_series[rec.series_uid] = rec
    parts = []
    for rec in by_series.values():
        g = analyze_slice_regions(rec, grid_size=grid_size)
        reg = g[min(row, grid_size - 1)][min(col, grid_size - 1)]
        val_word = (
            f"{reg.mean_val:.0f} HU ({_ct_tissue_word(reg.mean_val)})"
            if rec.modality == "CT"
            else _intensity_word(reg.percentile_rank)
        )
        parts.append(tr("في {v0}: {v1}", v0=rec.series_label, v1=val_word))
    sep = "، " if is_arabic() else ", "
    return tr("نفس المنطقة عبر السلاسل: {v0}.", v0=sep.join(parts))


def opposite_breast_mean_for(study: StudyData, rec: SliceRecord) -> float | None:
    if rec.modality != "MG" or rec.laterality not in ("R", "L"):
        return None
    target = "L" if rec.laterality == "R" else "R"
    vals = [float(np.mean(s.image)) for s in study.slices if s.modality == "MG" and s.laterality == target]
    return float(np.mean(vals)) if vals else None


def quick_context_text(rec: SliceRecord) -> str:
    parts = [tr("نوع الفحص: {v0}.", v0=modality_label(rec.modality))]
    if rec.body_part:
        parts.append(tr("الجزء المفحوص: {v0}.", v0=rec.body_part))
    if rec.series_label and rec.series_label != rec.modality:
        parts.append(tr("السلسلة: {v0}.", v0=rec.series_label))
    if rec.laterality:
        lat_map = {"R": tr("أيمن"), "L": tr("أيسر"), "B": tr("ثنائي الجانب")}
        parts.append(tr("الجانب: {v0}.", v0=lat_map.get(rec.laterality, rec.laterality)))
    if rec.plane:
        parts.append(tr("اتجاه المقطع: {v0}.", v0=rec.plane))
    if rec.contrast:
        parts.append(tr("الصبغة: {v0}.", v0=rec.contrast))
    if rec.view_position:
        parts.append(tr("وضعية التصوير: {v0}.", v0=rec.view_position))
    if rec.radiopharm:
        parts.append(tr("المادة المشعّة: {v0}.", v0=rec.radiopharm))
    return " ".join(parts)


def study_summary_text(study: StudyData, grid_size: int = 3) -> str:
    first = study.slices[0]
    lines = [
        tr("نوع الفحص: {v0}.", v0=modality_label(study.primary_modality)),
        tr("عدد الشرائح: {v0}، وعدد السلاسل: {v1}.", v0=len(study.slices), v1=study.series_count),
    ]
    if first.body_part:
        lines.append(tr("الجزء المفحوص: {v0}.", v0=first.body_part))
    if study.series_names and study.series_count > 1:
        sep = "، " if is_arabic() else ", "
        lines.append(tr("السلاسل الموجودة: {v0}.", v0=sep.join(study.series_names[:6])))
    if first.plane:
        lines.append(tr("اتجاه المقطع: {v0}.", v0=first.plane))
    if first.contrast:
        lines.append(tr("الصبغة: {v0}.", v0=first.contrast))
    if len(study.slices) > 1 and first.spacing:
        lines.append(tr("المسافة بين الشرائح: {v0} ملم.", v0=first.spacing))
    best = find_largest_asymmetry(study, grid_size=grid_size)
    if best is not None and len(study.slices) > 1:
        lines.append(tr("أكبر فرق بين الجانبين يظهر في الشريحة {v0} عند {v1} ({v2:.0f}%).", v0=best[0] + 1, v1=best[3], v2=best[4]))
    lines.append(tr("تنبيه طبي: هذا الوصف المكاني آلي للمساعدة فقط، ولا يُغني عن تقييم الطبيب المختص."))
    return " ".join(lines)
