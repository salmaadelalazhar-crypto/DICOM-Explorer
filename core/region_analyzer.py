"""Advanced deterministic spatial & 3D continuity analysis using NumPy + SciPy."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from core.dicom_loader import SliceRecord, StudyData
from desktop.i18n import is_arabic, tr

GRID_LEVELS = (3, 5, 8)  # wide (~1/3), medium (~1/5), fine (~1/8)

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
    bright_spot: bool
    dark_spot: bool
    has_edge: bool
    bounds: tuple[int, int, int, int]  # (y0, x0, y1, x1)
    description: str


def lens_steps(grid_size: int) -> int:
    """Number of overlapping 50%-step positions per axis for a given lens size."""
    return max(1, 2 * grid_size - 1)


def lens_axis_bounds(length: int, grid_size: int, step_idx: int) -> tuple[int, int]:
    """Compute [start, end) for an overlapping Focus Lens along one axis."""
    if length <= 0:
        return 0, 0
    if length <= grid_size:
        return 0, length
    steps = lens_steps(grid_size)
    idx = max(0, min(steps - 1, step_idx))
    win = max(1, int(round(length / grid_size)))
    if steps == 1 or win >= length:
        return 0, length
    start = int(round(idx * (length - win) / (steps - 1)))
    start = max(0, min(length - win, start))
    return start, min(length, start + win)


def lens_bounds(h: int, w: int, grid_size: int, row: int, col: int) -> tuple[int, int, int, int]:
    y0, y1 = lens_axis_bounds(h, grid_size, row)
    x0, x1 = lens_axis_bounds(w, grid_size, col)
    return y0, x0, y1, x1


def modality_label(code: str) -> str:
    return tr(_MODALITY_KEYS[code]) if code in _MODALITY_KEYS else code


def grid_level_label(grid_size: int) -> str:
    if grid_size == 3:
        return tr("نطاق واسع")
    if grid_size == 5:
        return tr("نطاق متوسط")
    return tr("نطاق دقيق")


def _position_words(row: int, col: int, steps: int) -> tuple[str, str]:
    v_idx = 0 if row < steps / 3 else (2 if row >= 2 * steps / 3 else 1)
    h_idx = 0 if col < steps / 3 else (2 if col >= 2 * steps / 3 else 1)
    v = (tr("أعلى"), tr("وسط"), tr("أسفل"))[v_idx]
    h = (tr("يمين"), tr("المركز"), tr("يسار"))[h_idx]
    return v, h


def region_name(row: int, col: int, grid_size: int) -> str:
    steps = lens_steps(grid_size)
    mid = steps // 2
    if row == mid and col == mid:
        return tr("المنتصف")
    v, h = _position_words(row, col, steps)
    return f"{v} {h}"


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


def _ct_tissue_parts(patch: np.ndarray) -> list[tuple[str, float]]:
    total = float(patch.size) or 1.0
    return [
        (tr("هواء حر"), float(np.sum(patch < -900.0)) * 100.0 / total),
        (tr("نسيج رئة"), float(np.sum((patch >= -900.0) & (patch < -400.0))) * 100.0 / total),
        (tr("دهون"), float(np.sum((patch >= -400.0) & (patch < -30.0))) * 100.0 / total),
        (tr("سوائل"), float(np.sum((patch >= -30.0) & (patch < 25.0))) * 100.0 / total),
        (tr("أنسجة رخوة"), float(np.sum((patch >= 25.0) & (patch < 150.0))) * 100.0 / total),
        (tr("عظم إسفنجي أو صبغة"), float(np.sum((patch >= 150.0) & (patch <= 500.0))) * 100.0 / total),
        (tr("عظم كثيف"), float(np.sum(patch > 500.0)) * 100.0 / total),
    ]


def _ct_dominant_tissue(patch: np.ndarray) -> str:
    return max(_ct_tissue_parts(patch), key=lambda item: item[1])[0]


def _ct_composition_text(patch: np.ndarray) -> str:
    parts = sorted(_ct_tissue_parts(patch), key=lambda item: item[1], reverse=True)
    kept = [f"{pct:.0f}% {name}" for name, pct in parts if pct >= 3.0]
    sep = "، " if is_arabic() else ", "
    return sep.join(kept) if kept else f"100% {_ct_dominant_tissue(patch)}"


def _size_text(h_px: int, w_px: int, ps: tuple[float, float] | None) -> str:
    if ps is not None:
        h_mm = h_px * ps[0]
        w_mm = w_px * ps[1]
        return tr("{v0:.0f} في {v1:.0f} ملم", v0=w_mm, v1=h_mm)
    return tr("{v0} في {v1} بكسل", v0=w_px, v1=h_px)


def _prepare_slice(rec: SliceRecord) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    img = rec.image.astype(np.float32)
    if rec.modality == "US" and min(img.shape) >= 3:
        img = ndimage.median_filter(img, size=3).astype(np.float32)
    if min(img.shape) >= 3:
        gx = ndimage.sobel(img, axis=1).astype(np.float32)
        gy = ndimage.sobel(img, axis=0).astype(np.float32)
    else:
        gx = np.zeros_like(img)
        gy = np.zeros_like(img)
    grad = np.hypot(gx, gy).astype(np.float32)
    return img, grad, gx, gy


def _edge_direction_text(gx: np.ndarray, gy: np.ndarray, grad: np.ndarray) -> str:
    mask = grad > float(np.percentile(grad, 75))
    if not np.any(mask):
        return tr("مائل")
    ax = float(np.mean(np.abs(gx[mask])))
    ay = float(np.mean(np.abs(gy[mask])))
    if ay > ax * 1.6:
        return tr("أفقي")
    if ax > ay * 1.6:
        return tr("عمودي")
    return tr("مائل")


def _describe_gradient_layout(patch: np.ndarray, global_span: float) -> str | None:
    ph, pw = patch.shape
    if ph < 6 or pw < 6:
        return None
    top_m = float(np.mean(patch[: ph // 2, :]))
    bot_m = float(np.mean(patch[ph // 2 :, :]))
    left_m = float(np.mean(patch[:, : pw // 2]))
    right_m = float(np.mean(patch[:, pw // 2 :]))
    v_diff = bot_m - top_m
    h_diff = right_m - left_m
    thresh = max(global_span * 0.14, 1e-5)
    if abs(v_diff) >= abs(h_diff) and abs(v_diff) > thresh:
        return tr("يزداد التدرج من الأعلى إلى الأسفل داخل النطاق.") if v_diff > 0 else tr("يتراجع التدرج من الأعلى إلى الأسفل داخل النطاق.")
    if abs(h_diff) > thresh:
        return tr("يزداد التدرج من اليمين إلى اليسار داخل النطاق.") if h_diff > 0 else tr("يزداد التدرج من اليسار إلى اليمين داخل النطاق.")
    return None


def _sub_location_word(cy: float, cx: float, ph: int, pw: int, is_whole_slice: bool = False) -> str:
    vy = cy / max(ph, 1)
    vx = cx / max(pw, 1)
    if 0.33 <= vy <= 0.67 and 0.33 <= vx <= 0.67:
        return tr("المنتصف") if is_whole_slice else tr("منتصف النطاق")
    v = tr("أعلى") if vy < 0.33 else (tr("أسفل") if vy > 0.67 else tr("وسط"))
    h = tr("يمين") if vx < 0.33 else (tr("يسار") if vx > 0.67 else tr("المركز"))
    return f"{v} {h}"


def _analyze_cluster(
    patch: np.ndarray,
    grad: np.ndarray,
    mask: np.ndarray,
    is_bright: bool,
    global_span: float,
    ps: tuple[float, float] | None,
) -> tuple[str | None, tuple[float, float] | None]:
    labeled, count = ndimage.label(mask)
    if count == 0:
        return None, None
    sizes = np.bincount(labeled.ravel())[1:]
    # Scientific minimum size: >= 3 mm equivalent diameter (~7.07 mm^2) when PixelSpacing exists, else >= 4 px
    min_px = 4
    if ps is not None and (ps[0] * ps[1]) > 0:
        min_px = max(4, int(round(7.07 / (ps[0] * ps[1]))))
    valid = [i + 1 for i, sz in enumerate(sizes) if min_px <= sz <= int(patch.size * 0.75)]
    if not valid:
        return None, None
    best_id = max(valid, key=lambda idx: int(sizes[idx - 1]))
    comp = labeled == best_id
    slices = ndimage.find_objects(comp.astype(np.uint8))
    if not slices:
        return None, None
    sy, sx = slices[0]
    bh = sy.stop - sy.start
    bw = sx.stop - sx.start
    area = int(np.sum(comp))
    ph, pw = patch.shape
    cy, cx = ndimage.center_of_mass(comp)

    bbox_area = max(bh * bw, 1)
    fill_ratio = area / float(bbox_area)
    aspect = max(bh, bw) / float(max(min(bh, bw), 1))
    if aspect >= 2.6:
        shape_word = tr("مسار خطي")
        orient_word = tr("أفقي") if bw > bh else tr("عمودي")
    elif fill_ratio < 0.42:
        shape_word = tr("شكل غير منتظم أو متفرّع")
        orient_word = tr("مائل")
    elif aspect <= 1.35:
        shape_word = tr("جزء دائري مدمج")
        orient_word = ""
    else:
        shape_word = tr("جزء بيضاوي")
        orient_word = tr("أفقي") if bw > bh * 1.15 else (tr("عمودي") if bh > bw * 1.15 else tr("مائل"))

    # Border sharpness via morphological erosion/dilation ring
    eroded = ndimage.binary_erosion(comp, iterations=1)
    dilated = ndimage.binary_dilation(comp, iterations=1)
    border_ring = dilated & ~eroded
    border_grad = float(np.mean(grad[border_ring])) if np.any(border_ring) else 0.0
    grad_ref = max(float(np.percentile(grad, 80)), 1e-5)
    sharp_word = tr("حادة واضحة") if border_grad > grad_ref * 1.25 else tr("متدرجة وضبابية")

    # Core vs rim comparison
    core_text = ""
    if int(np.sum(eroded)) >= 4:
        rim = comp & ~eroded
        if np.any(rim):
            core_m = float(np.mean(patch[eroded]))
            rim_m = float(np.mean(patch[rim]))
            diff = core_m - rim_m
            if abs(diff) > global_span * 0.08:
                core_text = tr("وقلبه الداخلي أفتح من أطرافه") if diff > 0 else tr("وقلبه الداخلي أغمق من أطرافه")
            else:
                core_text = tr("ومتجانس من الداخل")

    # Check if cluster extends beyond the lens edge
    dirs = []
    if sy.start == 0:
        dirs.append(tr("الأعلى"))
    if sy.stop == ph:
        dirs.append(tr("الأسفل"))
    if sx.start == 0:
        dirs.append(tr("اليمين"))
    if sx.stop == pw:
        dirs.append(tr("اليسار"))
    sep = "، " if is_arabic() else ", "
    ext_text = tr("، ويمتد خارج النطاق نحو {v0}", v0=sep.join(dirs)) if dirs else ""

    kind_word = tr("أكثر كثافة أو سطوعاً") if is_bright else tr("أقل كثافة أو أغمق")
    loc_word = _sub_location_word(float(cy), float(cx), ph, pw)
    dim_word = _size_text(bh, bw, ps)
    orient_part = tr(" باتجاه {v0}", v0=orient_word) if orient_word else ""
    core_part = f" {core_text}" if core_text else ""

    sentence = tr(
        "في {v0} يبرز {v1} {v2} من محيطه، مقاسه نحو {v3}{v4}، حوافه {v5}{v6}{v7}.",
        v0=loc_word,
        v1=shape_word,
        v2=kind_word,
        v3=dim_word,
        v4=orient_part,
        v5=sharp_word,
        v6=core_part,
        v7=ext_text,
    )
    return sentence, (float(cy), float(cx))


def _detect_bone_cleft(patch: np.ndarray, grad: np.ndarray) -> bool:
    """Detect a thin low-density linear cleft inside a mostly dense bone CT patch."""
    if patch.size < 36:
        return False
    bone_frac = float(np.mean(patch > 250.0))
    if bone_frac < 0.35:
        return False
    bone_med = float(np.median(patch[patch > 250.0]))
    cleft_mask = (patch < bone_med - 180.0) & (patch < 220.0)
    if not np.any(cleft_mask):
        return False
    labeled, count = ndimage.label(cleft_mask)
    if count == 0:
        return False
    for idx in range(1, count + 1):
        comp = labeled == idx
        area = int(np.sum(comp))
        if area < 4 or area > int(patch.size * 0.25):
            continue
        sy, sx = ndimage.find_objects(comp.astype(np.uint8))[0]
        bh, bw = sy.stop - sy.start, sx.stop - sx.start
        aspect = max(bh, bw) / float(max(min(bh, bw), 1))
        if aspect >= 2.8 and float(np.mean(grad[comp])) > float(np.percentile(grad, 70)):
            return True
    return False


def _detect_small_subtle_focus(
    img: np.ndarray,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
    global_span: float,
    ps: tuple[float, float] | None,
) -> tuple[bool, int, int, int]:
    """Multi-scale local contrast (Difference of Gaussians) with smooth-background safety gate."""
    patch = img[y0:y1, x0:x1]
    ph, pw = patch.shape
    if ph < 10 or pw < 10:
        return False, 0, 0, 0
    # Smooth background gate (avoid noisy bone edges / bowel gas chaos)
    p_std = float(np.std(patch))
    if p_std / max(global_span, 1e-5) > 0.22:
        return False, 0, 0, 0
    fine = ndimage.gaussian_filter(patch, sigma=1.0)
    coarse = ndimage.gaussian_filter(patch, sigma=4.0)
    dog = fine - coarse
    # Conservative threshold relative to local patch spread
    thresh = max(global_span * 0.12, 2.6 * float(np.std(dog)), 1e-5)
    mask = np.abs(dog) > thresh
    labeled, count = ndimage.label(mask)
    if count == 0:
        return False, 0, 0, 0
    min_px = 4
    max_px = max(30, int(patch.size * 0.18))
    if ps is not None:
        px_area = ps[0] * ps[1]
        if px_area > 0:
            min_px = max(4, int(round(7.07 / px_area)))  # >= 3 mm equivalent diameter
            max_px = max(min_px + 6, int(round(180.0 / px_area)))  # ~15 mm diameter
    for idx in range(1, count + 1):
        comp = labeled == idx
        area = int(np.sum(comp))
        if min_px <= area <= max_px:
            sy, sx = ndimage.find_objects(comp.astype(np.uint8))[0]
            bh, bw = sy.stop - sy.start, sx.stop - sx.start
            return True, bh, bw, (1 if float(np.mean(dog[comp])) > 0 else -1)
    return False, 0, 0, 0


def _compute_3d_span(
    study: StudyData,
    slice_idx: int,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
    global_span: float,
) -> tuple[int, int] | None:
    """Track whether a notable local density shift persists continuously across adjacent slices."""
    if len(study.slices) < 2:
        return None
    cur = study.slices[slice_idx]
    cur_img = cur.image
    if cur_img.shape[0] < y1 or cur_img.shape[1] < x1:
        return None
    cur_m = float(np.mean(cur_img[y0:y1, x0:x1]))
    # Compare against whole-slice median to know whether this spot stands out
    base_m = float(np.median(cur_img))
    delta_cur = cur_m - base_m
    if abs(delta_cur) < global_span * 0.18:
        return None
    sign = 1 if delta_cur > 0 else -1
    tol = max(global_span * 0.14, 1e-5)

    start_idx = slice_idx
    end_idx = slice_idx
    for step_dir in (-1, 1):
        idx = slice_idx + step_dir
        while 0 <= idx < len(study.slices):
            cand = study.slices[idx]
            if cand.series_uid != cur.series_uid or cand.image.shape != cur_img.shape:
                break
            c_m = float(np.mean(cand.image[y0:y1, x0:x1]))
            c_base = float(np.median(cand.image))
            c_delta = c_m - c_base
            if (1 if c_delta > 0 else -1) == sign and abs(c_delta) >= tol:
                if step_dir < 0:
                    start_idx = idx
                else:
                    end_idx = idx
                idx += step_dir
            else:
                break
    return (start_idx, end_idx) if end_idx > start_idx else None


def analyze_focus(
    rec: SliceRecord,
    grid_size: int,
    row: int,
    col: int,
    prev_rec: SliceRecord | None = None,
    opposite_breast_mean: float | None = None,
    study: StudyData | None = None,
    slice_idx: int = 0,
) -> RegionInfo:
    img, grad, gx, gy = _prepare_slice(rec)
    h, w = img.shape
    y0, x0, y1, x1 = lens_bounds(h, w, grid_size, row, col)
    patch = img[y0:y1, x0:x1]
    p_grad = grad[y0:y1, x0:x1]
    p_gx = gx[y0:y1, x0:x1]
    p_gy = gy[y0:y1, x0:x1]

    global_min = float(np.percentile(img, 1))
    global_max = float(np.percentile(img, 99))
    global_span = max(global_max - global_min, 1e-5)
    global_edge_ref = max(float(np.percentile(grad, 85)), 1e-5)

    m = float(np.mean(patch))
    p_min = float(np.min(patch))
    p_max = float(np.max(patch))
    p_med = float(np.median(patch))
    p_std = float(np.std(patch))
    pct_rank = float(np.mean(img <= m) * 100.0)
    full_span = max(float(np.max(img)) - float(np.min(img)), global_span)
    if abs(m - float(np.median(img))) < full_span * 0.05:
        i_word = tr("متوسطة")
    else:
        i_word = _intensity_word(pct_rank)

    rel_std = p_std / global_span
    if rel_std < 0.08:
        homog_key = "smooth"
        homog_line = tr("ملمس النسيج أملس ومتجانس.")
    elif rel_std < 0.18:
        homog_key = "moderate"
        homog_line = tr("ملمس النسيج متجانس نسبياً.")
    else:
        homog_key = "mixed"
        homog_line = tr("ملمس النسيج مختلط وغير متجانس.")

    # Cluster masks (denser & less dense than surrounding lens median)
    spot_thresh = max(global_span * 0.25, 1.8 * max(p_std, 1.0))
    bright_mask = (patch - p_med) > spot_thresh
    dark_mask = (p_med - patch) > spot_thresh
    bright_spot = bool(patch.size >= 9 and np.sum(bright_mask) >= 4)
    dark_spot = bool(patch.size >= 9 and np.sum(dark_mask) >= 4)

    edge_thresh = 1.45 if rec.modality == "US" else 1.15
    has_edge = bool(float(np.mean(p_grad)) > global_edge_ref * edge_thresh)

    # Mirror comparison (skipped for single-breast MG inside one image)
    steps = lens_steps(grid_size)
    mirror_col = steps - 1 - col
    asym_pct = 0.0
    asym_dir = 0
    if rec.modality != "MG" and mirror_col != col:
        my0, mx0, my1, mx1 = lens_bounds(h, w, grid_size, row, mirror_col)
        opp = float(np.mean(img[my0:my1, mx0:mx1]))
        denom = max(abs(opp), global_span * 0.15, 1e-5)
        diff = m - opp
        asym_pct = abs(diff) * 100.0 / denom
        if asym_pct >= 12.0:
            asym_dir = 1 if diff > 0 else -1

    lbl = region_name(row, col, grid_size)
    dim_text = _size_text(y1 - y0, x1 - x0, rec.pixel_spacing_mm)
    sentences = [tr("أنت الآن في {v0} — نطاق بمقاس نحو {v1}.", v0=lbl, v1=dim_text)]

    is_flat = (float(np.max(img)) - float(np.min(img))) < 1e-4

    # 1. Intrinsic tissue description FIRST
    if rec.modality == "CT":
        if is_flat:
            sentences.append(tr("كثافة متساوية في كل الشريحة، بمتوسط {v0:.0f} وحدة هونسفيلد.", v0=m))
        else:
            sentences.append(tr("كثافة {v0}، بمتوسط {v1:.0f} وحدة هونسفيلد (من {v2:.0f} إلى {v3:.0f}).", v0=i_word, v1=m, v2=p_min, v3=p_max))
        sentences.append(tr("النسيج الغالب: {v0}. التكوين: {v1}.", v0=_ct_dominant_tissue(patch), v1=_ct_composition_text(patch)))
    else:
        if is_flat:
            sentences.append(tr("إشارة متساوية في كل الشريحة."))
        else:
            sentences.append(tr("إشارة {v0} نسبياً (أعلى من {v1:.0f}% من الشريحة).", v0=i_word, v1=pct_rank))
            if rec.modality in ("PT", "NM") and pct_rank >= 85.0:
                top_pct = max(1.0, 100.0 - pct_rank)
                sentences.append(tr("تظهر كمنطقة أعلى نشاطاً ضمن أعلى {v0:.0f}% في الشريحة.", v0=top_pct))

    sentences.append(homog_line)
    grad_layout = _describe_gradient_layout(patch, global_span)
    if grad_layout:
        sentences.append(grad_layout)

    # 2. Cluster geometry (SciPy connected components)
    if bright_spot:
        c_sent, _ = _analyze_cluster(patch, p_grad, bright_mask, True, global_span, rec.pixel_spacing_mm)
        if c_sent:
            sentences.append(c_sent)
    if dark_spot:
        c_sent, _ = _analyze_cluster(patch, p_grad, dark_mask, False, global_span, rec.pixel_spacing_mm)
        if c_sent:
            sentences.append(c_sent)

    # 3. Subtle small focus check (DoG + smooth background + optional 2-slice persistence)
    has_small, sh, sw, s_dir = _detect_small_subtle_focus(img, y0, x0, y1, x1, global_span, rec.pixel_spacing_mm)
    if has_small and not (bright_spot or dark_spot):
        persisted = True
        if study is not None and len(study.slices) > 1:
            adj_hit = False
            for adj_idx in (slice_idx - 1, slice_idx + 1):
                if 0 <= adj_idx < len(study.slices) and study.slices[adj_idx].series_uid == rec.series_uid:
                    a_img = study.slices[adj_idx].image
                    if a_img.shape == img.shape:
                        a_ok, _, _, a_dir = _detect_small_subtle_focus(a_img, y0, x0, y1, x1, global_span, rec.pixel_spacing_mm)
                        if a_ok and a_dir == s_dir:
                            adj_hit = True
                            break
            persisted = adj_hit
        if persisted:
            s_kind = tr("أكثر كثافة قليلاً") if s_dir > 0 else tr("أقل كثافة قليلاً")
            sentences.append(tr(
                "داخل النسيج المتجانس تظهر نقطة صغيرة {v0} من محيطها، مقاسها التقريبي {v1}.",
                v0=s_kind,
                v1=_size_text(sh, sw, rec.pixel_spacing_mm),
            ))

    # 4. Thin low-density linear cleft inside dense CT bone
    if rec.modality == "CT" and _detect_bone_cleft(patch, p_grad):
        sentences.append(tr("يمر شق خطي رفيع أقل كثافة عبر نسيج عظمي كثيف داخل هذا النطاق."))

    # 5. Dividing boundary line direction
    if has_edge:
        dir_w = _edge_direction_text(p_gx, p_gy, p_grad)
        sentences.append(tr("يقطع النطاق خط فاصل {v0} يفصل منطقتين مختلفتين.", v0=dir_w))

    # 6. Physical exceptions on the active patch (only when triggered)
    if rec.modality == "CT" and p_max > 1500.0:
        sentences.append(tr("ملاحظة: توجد قيم شديدة الكثافة قد تعكس معدناً أو شوشرة تصوير."))
    if rec.modality == "CT" and not rec.hu_calibrated:
        sentences.append(tr("ملاحظة: بيانات المعايرة غير صريحة، فالقيم قد لا تمثّل HU مطلقاً."))

    # 7. Comparisons AFTER intrinsic tissue description
    if rec.modality == "MG" and opposite_breast_mean is not None:
        diff_b = m - opposite_breast_mean
        pct_b = abs(diff_b) * 100.0 / max(abs(opposite_breast_mean), global_span * 0.15, 1e-5)
        if pct_b < 12.0:
            sentences.append(tr("مقارنة مع الثدي المقابل في الفحص: متقاربة."))
        elif diff_b > 0:
            sentences.append(tr("مقارنة مع الثدي المقابل في الفحص: أعلى بنسبة {v0:.0f}%.", v0=pct_b))
        else:
            sentences.append(tr("مقارنة مع الثدي المقابل في الفحص: أقل بنسبة {v0:.0f}%.", v0=pct_b))
    elif rec.modality != "MG" and mirror_col != col:
        if asym_dir == 0:
            sentences.append(tr("مماثلة للجهة المقابلة."))
        elif asym_dir > 0:
            sentences.append(tr("أعلى من الجهة المقابلة بنسبة {v0:.0f}%.", v0=asym_pct))
        else:
            sentences.append(tr("أقل من الجهة المقابلة بنسبة {v0:.0f}%.", v0=asym_pct))

    if prev_rec is not None and prev_rec.image.shape == img.shape:
        prev_m = float(np.mean(prev_rec.image[y0:y1, x0:x1]))
        delta = m - prev_m
        if abs(delta) > global_span * 0.10:
            sentences.append(
                tr("مقارنة بالشريحة السابقة: ترتفع الشدة هنا.")
                if delta > 0
                else tr("مقارنة بالشريحة السابقة: تنخفض الشدة هنا.")
            )
        else:
            sentences.append(tr("مقارنة بالشريحة السابقة: الشدة متقاربة."))

    # 8. 3D slice-span continuity (ONLY inside the spot's own description!)
    if study is not None and len(study.slices) > 1:
        span = _compute_3d_span(study, slice_idx, y0, x0, y1, x1, global_span)
        if span is not None:
            sentences.append(tr(
                "ويمتد هذا الجزء تقريباً من الشريحة {v0} إلى الشريحة {v1}.",
                v0=span[0] + 1,
                v1=span[1] + 1,
            ))

    return RegionInfo(
        row=row,
        col=col,
        grid_size=grid_size,
        label=lbl,
        mean_val=m,
        min_val=p_min,
        max_val=p_max,
        percentile_rank=pct_rank,
        homogeneity=homog_key,
        asymmetry_pct=asym_pct,
        asymmetry_dir=asym_dir,
        bright_spot=bright_spot,
        dark_spot=dark_spot,
        has_edge=has_edge,
        bounds=(y0, x0, y1, x1),
        description=" ".join(sentences),
    )


def find_largest_asymmetry(study: StudyData, grid_size: int = 3) -> tuple[int, int, int, str, float] | None:
    best = None
    steps = lens_steps(grid_size)
    for s_idx, rec in enumerate(study.slices):
        if rec.modality == "MG":
            continue
        img = rec.image
        h, w = img.shape
        g_min = float(np.percentile(img, 1))
        g_max = float(np.percentile(img, 99))
        g_span = max(g_max - g_min, 1e-5)
        for r in range(steps):
            for c in range(steps):
                mc = steps - 1 - c
                if mc == c:
                    continue
                y0, x0, y1, x1 = lens_bounds(h, w, grid_size, r, c)
                my0, mx0, my1, mx1 = lens_bounds(h, w, grid_size, r, mc)
                m = float(np.mean(img[y0:y1, x0:x1]))
                opp = float(np.mean(img[my0:my1, mx0:mx1]))
                pct = abs(m - opp) * 100.0 / max(abs(opp), g_span * 0.15, 1e-5)
                if pct >= 12.0 and (best is None or pct > best[4]):
                    best = (s_idx, r, c, region_name(r, c, grid_size), pct)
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
        reg = analyze_focus(rec, grid_size, row, col)
        val_word = (
            f"{reg.mean_val:.0f} HU"
            if rec.modality == "CT"
            else _intensity_word(reg.percentile_rank)
        )
        parts.append(tr("في {v0}: {v1}", v0=rec.series_label, v1=val_word))
    sep = "، " if is_arabic() else ", "
    return tr("نفس الموضع عبر السلاسل: {v0}.", v0=sep.join(parts))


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
        parts.append(tr("ملاحظة: يحتوي الفحص على صبغة قد ترفع كثافة الأوعية وبعض الأنسجة."))
    if rec.view_position:
        parts.append(tr("وضعية التصوير: {v0}.", v0=rec.view_position))
    if rec.radiopharm:
        parts.append(tr("المادة المشعّة: {v0}.", v0=rec.radiopharm))
    if rec.pixel_spacing_mm is None:
        parts.append(tr("المقاسات بالمليمتر غير متوفرة في هذا الملف؛ تُعرض الأبعاد بالبكسل."))
    if rec.modality != "CT":
        parts.append(tr("تنبيه: الشدة في هذا النوع نسبية وليست وحدة فيزيائية مطلقة."))
    return " ".join(parts)


def _whole_slice_symmetry_text(img: np.ndarray, global_span: float) -> str:
    _, w = img.shape
    mid = w // 2
    if mid < 2:
        return tr("لا يمكن تقييم التماثل في هذه الأبعاد.")
    left_m = float(np.mean(img[:, :mid]))
    right_m = float(np.mean(img[:, w - mid :]))
    denom = max(abs(left_m), abs(right_m), global_span * 0.15, 1e-5)
    diff_pct = abs(left_m - right_m) * 100.0 / denom
    if diff_pct < 12.0:
        return tr("الشريحة متماثلة تقريباً بين اليمين واليسار.")
    side = tr("اليمين") if left_m > right_m else tr("اليسار")
    return tr("جهة {v0} أعلى في المتوسط من الجهة المقابلة بنحو {v1:.0f}%.", v0=side, v1=diff_pct)


def _slice_position_in_series_text(rec: SliceRecord, study: StudyData | None) -> str | None:
    """Return relative position (and exact mm from series start when DICOM 3D position tags exist)."""
    if study is None:
        return None
    same = [s for s in study.slices if s.series_uid == rec.series_uid]
    if len(same) < 2:
        return None
    try:
        idx = next(i for i, s in enumerate(same) if s is rec)
    except StopIteration:
        return None
    rel = idx / float(len(same) - 1)
    if rel < 0.34:
        zone = tr("الثلث الأول")
    elif rel < 0.67:
        zone = tr("الثلث الأوسط")
    else:
        zone = tr("الثلث الأخير")
    first_s, last_s = same[0], same[-1]
    if (
        len(rec.position_key) >= 2
        and rec.position_key[0] == 0
        and len(first_s.position_key) >= 2
        and first_s.position_key[0] == 0
        and len(last_s.position_key) >= 2
        and last_s.position_key[0] == 0
    ):
        dist_mm = abs(float(rec.position_key[1]) - float(first_s.position_key[1]))
        span_mm = abs(float(last_s.position_key[1]) - float(first_s.position_key[1]))
        if span_mm > 0:
            return tr(
                "الموقع ضمن السلسلة: {v0}، على بُعد {v1:.0f} ملم من بداية السلسلة (من أصل {v2:.0f} ملم).",
                v0=zone,
                v1=dist_mm,
                v2=span_mm,
            )
    return tr("الموقع ضمن السلسلة: {v0}.", v0=zone)


def _orientation_label_name(code: str) -> str:
    cmap = {
        "R": "يمين المريض",
        "L": "يسار المريض",
        "A": "أمام المريض",
        "P": "خلف المريض",
        "H": "جهة الرأس",
        "F": "جهة القدم",
    }
    return tr(cmap[code]) if code in cmap else code


def _patient_orientation_text(rec: SliceRecord) -> str | None:
    if not rec.orientation_labels or len(rec.orientation_labels) != 2:
        return None
    r_code, b_code = rec.orientation_labels
    if not r_code or not b_code:
        return None
    return tr(
        "اتجاه الصورة: اليمين = {v0}، الأسفل = {v1}.",
        v0=_orientation_label_name(r_code),
        v1=_orientation_label_name(b_code),
    )


def describe_whole_slice(
    rec: SliceRecord,
    opposite_breast_mean: float | None = None,
    study: StudyData | None = None,
    slice_idx: int = 0,
) -> str:
    """Cohesive overview of the entire current slice (modality-aware, neutral wording)."""
    img, _, _, _ = _prepare_slice(rec)
    h, w = img.shape
    g_min = float(np.percentile(img, 1))
    g_max = float(np.percentile(img, 99))
    g_span = max(g_max - g_min, 1e-5)
    is_flat = (float(np.max(img)) - float(np.min(img))) < 1e-4
    full_size = _size_text(h, w, rec.pixel_spacing_mm)
    parts = [tr("نظرة شاملة على الشريحة {v0} — أبعادها نحو {v1}.", v0=slice_idx + 1, v1=full_size)]
    pos_txt = _slice_position_in_series_text(rec, study)
    if pos_txt:
        parts.append(pos_txt)
    ori_txt = _patient_orientation_text(rec)
    if ori_txt:
        parts.append(ori_txt)

    if rec.modality == "CT":
        if is_flat:
            parts.append(tr("كثافة متساوية في كل الشريحة، بمتوسط {v0:.0f} وحدة هونسفيلد.", v0=float(np.mean(img))))
        else:
            parts.append(tr(
                "متوسط كثافة الشريحة {v0:.0f} وحدة هونسفيلد (من {v1:.0f} إلى {v2:.0f}).",
                v0=float(np.mean(img)), v1=float(np.min(img)), v2=float(np.max(img)),
            ))
        parts.append(tr("النسيج الغالب: {v0}. التكوين: {v1}.", v0=_ct_dominant_tissue(img), v1=_ct_composition_text(img)))
    elif rec.modality == "MG":
        if is_flat:
            parts.append(tr("إشارة متساوية في كل الشريحة."))
        else:
            parts.append(tr("كثافة نسبية متوسطة في الثدي ضمن هذه الصورة."))
        if opposite_breast_mean is not None:
            cur_m = float(np.mean(img))
            diff_b = cur_m - opposite_breast_mean
            pct_b = abs(diff_b) * 100.0 / max(abs(opposite_breast_mean), g_span * 0.15, 1e-5)
            if pct_b < 12.0:
                parts.append(tr("مقارنة مع الثدي المقابل في الفحص: متقاربة."))
            elif diff_b > 0:
                parts.append(tr("مقارنة مع الثدي المقابل في الفحص: أعلى بنسبة {v0:.0f}%.", v0=pct_b))
            else:
                parts.append(tr("مقارنة مع الثدي المقابل في الفحص: أقل بنسبة {v0:.0f}%.", v0=pct_b))
    elif rec.modality in ("PT", "NM"):
        if is_flat:
            parts.append(tr("إشارة متساوية في كل الشريحة."))
        else:
            top_thr = float(np.percentile(img, 90))
            hot_mask = img >= top_thr
            if np.any(hot_mask):
                cy, cx = ndimage.center_of_mass(hot_mask.astype(np.uint8))
                parts.append(tr("أعلى نشاط نسبي في الشريحة يتركّز في {v0}.", v0=_sub_location_word(float(cy), float(cx), h, w, is_whole_slice=True)))
    else:
        if is_flat:
            parts.append(tr("إشارة متساوية في كل الشريحة."))
        else:
            rel_std = float(np.std(img)) / g_span
            if rel_std < 0.18:
                parts.append(tr("ملمس النسيج أملس ومتجانس."))
            elif rel_std < 0.30:
                parts.append(tr("ملمس النسيج متجانس نسبياً."))
            else:
                parts.append(tr("ملمس النسيج مختلط وغير متجانس."))

    if rec.modality != "MG" and not is_flat:
        parts.append(_whole_slice_symmetry_text(img, g_span))

    # Highlight up to 2 most prominent coherent regions (no filler if slice is uniform!)
    if not is_flat:
        med = float(np.median(img))
        thr = max(g_span * 0.30, 2.2 * float(np.std(img)))
        min_px = 4
        if rec.pixel_spacing_mm is not None and (rec.pixel_spacing_mm[0] * rec.pixel_spacing_mm[1]) > 0:
            min_px = max(4, int(round(7.07 / (rec.pixel_spacing_mm[0] * rec.pixel_spacing_mm[1]))))
        found_notes = []
        for is_bright, mask in ((True, (img - med) > thr), (False, (med - img) > thr)):
            labeled, count = ndimage.label(mask)
            if count == 0:
                continue
            sizes = np.bincount(labeled.ravel())[1:]
            valid = [i + 1 for i, sz in enumerate(sizes) if min_px <= sz <= int(img.size * 0.35)]
            if not valid:
                continue
            best_id = max(valid, key=lambda idx: int(sizes[idx - 1]))
            comp = labeled == best_id
            sy, sx = ndimage.find_objects(comp.astype(np.uint8))[0]
            cy, cx = ndimage.center_of_mass(comp.astype(np.uint8))
            loc = _sub_location_word(float(cy), float(cx), h, w, is_whole_slice=True)
            dim = _size_text(sy.stop - sy.start, sx.stop - sx.start, rec.pixel_spacing_mm)
            kind = tr("أكثر كثافة أو سطوعاً") if is_bright else tr("أقل كثافة أو أغمق")
            found_notes.append(tr("في {v0} جزء {v1} نحو {v2}", v0=loc, v1=kind, v2=dim))
        if found_notes:
            sep = "، " if is_arabic() else ", "
            parts.append(tr("أبرز ما يختلف داخل الشريحة: {v0}.", v0=sep.join(found_notes[:2])))

    # Subtle small-focus check preserved at whole-slice level (with smooth-background & 2-slice gate)
    if not is_flat:
        s_ok, sh, sw, s_dir = _detect_small_subtle_focus(img, 0, 0, h, w, g_span, rec.pixel_spacing_mm)
        if s_ok:
            persisted = True
            if study is not None and len(study.slices) > 1:
                adj_hit = False
                for adj_idx in (slice_idx - 1, slice_idx + 1):
                    if 0 <= adj_idx < len(study.slices) and study.slices[adj_idx].series_uid == rec.series_uid:
                        a_img = study.slices[adj_idx].image
                        if a_img.shape == img.shape:
                            a_ok, _, _, a_dir = _detect_small_subtle_focus(a_img, 0, 0, h, w, g_span, rec.pixel_spacing_mm)
                            if a_ok and a_dir == s_dir:
                                adj_hit = True
                                break
                persisted = adj_hit
            if persisted:
                s_kind = tr("أكثر كثافة قليلاً") if s_dir > 0 else tr("أقل كثافة قليلاً")
                parts.append(tr(
                    "داخل النسيج المتجانس تظهر نقطة صغيرة {v0} من محيطها، مقاسها التقريبي {v1}.",
                    v0=s_kind,
                    v1=_size_text(sh, sw, rec.pixel_spacing_mm),
                ))

    if rec.modality == "CT" and float(np.max(img)) > 1500.0:
        parts.append(tr("ملاحظة: توجد قيم شديدة الكثافة قد تعكس معدناً أو شوشرة تصوير."))
    if rec.modality == "CT" and not rec.hu_calibrated:
        parts.append(tr("ملاحظة: بيانات المعايرة غير صريحة، فالقيم قد لا تمثّل HU مطلقاً."))
    return " ".join(parts)


def top_highlights(study: StudyData, grid_size: int = 3, max_items: int = 8) -> list[tuple[int, str, float]]:
    """Return ONLY slices/positions passing strict calmness filters (no fixed count)."""
    n = len(study.slices)
    if n < 2:
        return []
    # Smart subsampling for very large stacks (>100 slices) so scanning stays fast
    step = max(1, n // 80) if n > 100 else 1
    indices = list(range(0, n, step))
    steps = lens_steps(grid_size)
    candidates: list[tuple[float, int, str]] = []

    for s_idx in indices:
        rec = study.slices[s_idx]
        if rec.modality == "MG":
            opp_m = opposite_breast_mean_for(study, rec)
            if opp_m is None:
                continue
            img = rec.image
            g_span = max(float(np.percentile(img, 99)) - float(np.percentile(img, 1)), 1e-5)
            pct = abs(float(np.mean(img)) - opp_m) * 100.0 / max(abs(opp_m), g_span * 0.15, 1e-5)
            if pct >= 22.0:
                candidates.append((pct, s_idx, tr("الثدي المقابل")))
            continue

        img, _, _, _ = _prepare_slice(rec)
        h, w = img.shape
        g_min, g_max = float(np.percentile(img, 1)), float(np.percentile(img, 99))
        g_span = max(g_max - g_min, 1e-5)
        if (float(np.max(img)) - float(np.min(img))) < 1e-4:
            continue

        best_pct = 0.0
        best_pos = ""
        best_rc = None
        for r in range(steps):
            for c in range(steps):
                mc = steps - 1 - c
                if mc == c:
                    continue
                y0, x0, y1, x1 = lens_bounds(h, w, grid_size, r, c)
                if (y1 - y0) * (x1 - x0) < 25:
                    continue
                my0, mx0, my1, mx1 = lens_bounds(h, w, grid_size, r, mc)
                m = float(np.mean(img[y0:y1, x0:x1]))
                opp = float(np.mean(img[my0:my1, mx0:mx1]))
                pct = abs(m - opp) * 100.0 / max(abs(opp), g_span * 0.15, 1e-5)
                if pct >= 22.0 and pct > best_pct:
                    best_pct = pct
                    best_pos = region_name(r, c, grid_size)
                    best_rc = (y0, x0, y1, x1)

        if best_rc is None:
            continue
        # Require persistence on at least one neighboring slice (filters single-slice artifacts)
        y0, x0, y1, x1 = best_rc
        persisted = False
        for adj_idx in (s_idx - 1, s_idx + 1):
            if 0 <= adj_idx < n and study.slices[adj_idx].series_uid == rec.series_uid:
                a_img = study.slices[adj_idx].image
                if a_img.shape == img.shape:
                    a_span = max(float(np.percentile(a_img, 99)) - float(np.percentile(a_img, 1)), 1e-5)
                    a_m = float(np.mean(a_img[y0:y1, x0:x1]))
                    a_med = float(np.median(a_img))
                    if abs(a_m - a_med) >= a_span * 0.15:
                        persisted = True
                        break
        if persisted:
            candidates.append((best_pct, s_idx, best_pos))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(s_idx, pos, pct) for pct, s_idx, pos in candidates[:max_items]]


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
    highlights = top_highlights(study, grid_size=grid_size)
    if highlights:
        sep = "، " if is_arabic() else ", "
        items_txt = sep.join(
            tr("شريحة {v0} ({v1}، {v2:.0f}%)", v0=s_idx + 1, v1=pos, v2=pct)
            for s_idx, pos, pct in highlights
        )
        lines.append(tr("أبرز الفروق بين الجانبين: {v0}.", v0=items_txt))
    lines.append(tr("تنبيه طبي: هذا الوصف الفيزيائي والمكاني آلي للمساعدة فقط، ولا يُعدّ تشخيصاً أو بديلاً عن تقييم الطبيب المختص."))
    return " ".join(lines)
