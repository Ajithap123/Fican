"""
Camera-Based Clothing Measurement Estimator (FitScan).

Pipeline:
  1. Silhouette segmentation: MediaPipe Pose + Segmentation (if installed) with
     automatic pure-OpenCV border-color + Lab-distance + morphological fallback.
  2. Independent height calibration (cm/px) for front and side views so camera
     distance differences between shots cancel out automatically.
  3. Anatomical landmark / silhouette-slice measurement:
       - Shoulder width (linear)
       - Chest, Waist, Hip circumferences via Ramanujan's ellipse approximation
         combining front width (2a) and side depth (2b)
       - Inseam (crotch-fork detection inside the hip corridor down to ankle)
  4. Standard apparel size recommender (XS-XXL tops + Waist x Inseam bottoms).
"""

from __future__ import annotations

import base64
import math
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode PNG.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def decode_upload(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Uploaded file could not be decoded as a valid image.")
    return img


def ramanujan_ellipse_perimeter(width_cm: float, depth_cm: float) -> float:
    """Ramanujan's ellipse circumference approximation from front width and side depth."""
    a = max(width_cm / 2.0, 0.1)
    b = max(depth_cm / 2.0, 0.1)
    return math.pi * (3.0 * (a + b) - math.sqrt((3.0 * a + b) * (a + 3.0 * b)))


def _resize_limit(img: np.ndarray, max_dim: int = 1280) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    scale = max_dim / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def _segment_opencv_fallback(img_bgr: np.ndarray) -> np.ndarray:
    """
    Pure-OpenCV foreground silhouette extractor for plain/contrasting backgrounds.
    Samples border strips in CIELAB space, computes robust color distance,
    thresholds with Otsu, and keeps the largest connected component.
    """
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    border = max(8, int(min(h, w) * 0.04))
    bg_samples = np.concatenate(
        [
            lab[:border, :, :].reshape(-1, 3),
            lab[-border:, :, :].reshape(-1, 3),
            lab[:, :border, :].reshape(-1, 3),
            lab[:, -border:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(bg_samples, axis=0)
    bg_mad = np.maximum(np.median(np.abs(bg_samples - bg_med), axis=0), 4.0)

    dist = np.linalg.norm((lab - bg_med) / bg_mad, axis=2)
    dist_u8 = np.clip(dist * 18.0, 0, 255).astype(np.uint8)
    dist_u8 = cv2.GaussianBlur(dist_u8, (5, 5), 0)

    _, mask = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        raise ValueError("Could not isolate a person silhouette. Use a plain, contrasting background.")

    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    clean = np.where(labels == largest_idx, 255, 0).astype(np.uint8)

    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(clean)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _segment_person(img_bgr: np.ndarray) -> Tuple[np.ndarray, Optional[Dict[str, Tuple[int, int]]], str]:
    """
    Segment the person and optionally return key pose landmarks.
    Uses MediaPipe Pose if installed and a pose is detected; otherwise falls back to OpenCV.
    """
    try:
        import mediapipe as mp

        h, w = img_bgr.shape[:2]
        with mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=True,
            min_detection_confidence=0.5,
        ) as pose:
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res.segmentation_mask is not None and res.pose_landmarks is not None:
                mask = (res.segmentation_mask > 0.5).astype(np.uint8) * 255
                lm = res.pose_landmarks.landmark
                pts = {
                    "l_shoulder": (int(lm[11].x * w), int(lm[11].y * h)),
                    "r_shoulder": (int(lm[12].x * w), int(lm[12].y * h)),
                    "l_hip": (int(lm[23].x * w), int(lm[23].y * h)),
                    "r_hip": (int(lm[24].x * w), int(lm[24].y * h)),
                    "l_ankle": (int(lm[27].x * w), int(lm[27].y * h)),
                    "r_ankle": (int(lm[28].x * w), int(lm[28].y * h)),
                }
                return mask, pts, "mediapipe"
    except Exception:
        pass

    mask = _segment_opencv_fallback(img_bgr)
    return mask, None, "opencv"


def _row_runs(mask: np.ndarray, y: int, min_width: int = 4) -> List[Tuple[int, int]]:
    h = mask.shape[0]
    y = int(np.clip(y, 0, h - 1))
    row = mask[y] > 0
    if not np.any(row):
        return []
    padded = np.concatenate(([False], row, [False]))
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s + 1) >= min_width]


def _row_span(mask: np.ndarray, y: int) -> Optional[Tuple[int, int]]:
    """Return (x_left, x_right) of the widest contiguous foreground run on row y (torso-safe)."""
    runs = _row_runs(mask, y, min_width=4)
    if not runs:
        return None
    return max(runs, key=lambda seg: seg[1] - seg[0])


def _row_full_span(mask: np.ndarray, y: int) -> Optional[Tuple[int, int]]:
    h = mask.shape[0]
    y = int(np.clip(y, 0, h - 1))
    xs = np.where(mask[y] > 0)[0]
    if xs.size == 0:
        return None
    return int(xs[0]), int(xs[-1])


def _find_chest_row(mask: np.ndarray, y_top: int, body_h: int) -> int:
    """
    Find the chest scan row just below the armpit separation (26%-33% of height)
    so arms aren't merged into the torso width.
    """
    start_y = y_top + int(body_h * 0.25)
    end_y = y_top + int(body_h * 0.34)
    for y in range(start_y, min(end_y, mask.shape[0])):
        runs = _row_runs(mask, y, min_width=8)
        if len(runs) >= 3:
            # Arms have separated from torso; step 4px lower for a clean chest slice
            return min(y + 4, end_y)
    return y_top + int(body_h * 0.28)


def _find_crotch_row(mask: np.ndarray, y_top: int, y_bot: int, hip_span: Tuple[int, int]) -> int:
    """
    Scan downward from 49% to 62% of body height strictly inside the hip corridor
    to find where the front silhouette splits into two legs.
    """
    body_h = y_bot - y_top
    hx1, hx2 = hip_span
    start_y = y_top + int(body_h * 0.49)
    end_y = y_top + int(body_h * 0.62)
    for y in range(start_y, min(end_y, mask.shape[0])):
        runs = _row_runs(mask, y, min_width=10)
        # Keep only segments whose center falls strictly inside the hip horizontal span
        legs = [seg for seg in runs if hx1 <= (seg[0] + seg[1]) / 2.0 <= hx2]
        if len(legs) >= 2:
            return y
    return y_top + int(body_h * 0.52)


def _recommend_sizes(chest_cm: float, waist_cm: float, hip_cm: float, inseam_cm: float, fit: str) -> Dict:
    """Map measurements to standard Top (XS-XXL) and Bottom (W x L inches) sizes."""
    fit_offset = {"slim": -2.0, "regular": 0.0, "relaxed": 3.0}.get(fit.lower(), 0.0)
    eff_chest = chest_cm + fit_offset

    top_bands = [
        ("XS", 84, 90),
        ("S", 90, 96),
        ("M", 96, 103),
        ("L", 103, 111),
        ("XL", 111, 119),
        ("XXL", 119, 132),
    ]
    top_size = "XXL"
    for label, _lo, hi in top_bands:
        if eff_chest < hi:
            top_size = label
            break

    waist_in = int(round((waist_cm + fit_offset * 0.5) / 2.54))
    inseam_in = int(round(inseam_cm / 2.54))
    std_inseams = [28, 30, 32, 34]
    rec_inseam = min(std_inseams, key=lambda v: abs(v - inseam_in))

    return {
        "top_size": top_size,
        "bottom_size": f"{waist_in}W × {rec_inseam}L",
        "waist_inches": round(waist_cm / 2.54, 1),
        "inseam_inches": round(inseam_cm / 2.54, 1),
        "fit_preference": fit.capitalize(),
    }


def _draw_caliper(
    img: np.ndarray,
    x1: int,
    x2: int,
    y: int,
    label: str,
    color: Tuple[int, int, int],
) -> None:
    cv2.line(img, (x1, y), (x2, y), color, 2, cv2.LINE_AA)
    cv2.line(img, (x1, y - 6), (x1, y + 6), color, 2, cv2.LINE_AA)
    cv2.line(img, (x2, y - 6), (x2, y + 6), color, 2, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    tx = min(max(8, x2 + 8), img.shape[1] - tw - 10)
    ty = max(th + 6, y + th // 2)
    cv2.rectangle(img, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), (14, 18, 26), -1)
    cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)


def estimate_measurements(
    front_bgr: np.ndarray,
    side_bgr: np.ndarray,
    height_cm: float = 175.0,
    fit_preference: str = "regular",
) -> Dict:
    """Run full front + side body measurement estimation."""
    t0 = time.perf_counter()
    if not (120.0 <= height_cm <= 230.0):
        raise ValueError("Height must be between 120 cm and 230 cm.")

    front_bgr = _resize_limit(front_bgr, 1100)
    side_bgr = _resize_limit(side_bgr, 1100)

    f_mask, f_lm, f_backend = _segment_person(front_bgr)
    s_mask, s_lm, s_backend = _segment_person(side_bgr)

    f_ys = np.where(f_mask > 0)[0]
    s_ys = np.where(s_mask > 0)[0]
    if f_ys.size < 500 or s_ys.size < 500:
        raise ValueError("Silhouette too small or missing. Ensure full body (head to feet) is visible.")

    fy_top, fy_bot = int(f_ys[0]), int(f_ys[-1])
    sy_top, sy_bot = int(s_ys[0]), int(s_ys[-1])
    f_px_h = max(fy_bot - fy_top, 1)
    s_px_h = max(sy_bot - sy_top, 1)

    cm_per_px_f = height_cm / f_px_h
    cm_per_px_s = height_cm / s_px_h

    if f_lm is not None:
        y_shoulder_f = int((f_lm["l_shoulder"][1] + f_lm["r_shoulder"][1]) / 2)
        y_hip_f = int((f_lm["l_hip"][1] + f_lm["r_hip"][1]) / 2)
        y_ankle_f = int((f_lm["l_ankle"][1] + f_lm["r_ankle"][1]) / 2)
    else:
        y_shoulder_f = fy_top + int(f_px_h * 0.19)
        y_hip_f = fy_top + int(f_px_h * 0.49)
        y_ankle_f = fy_top + int(f_px_h * 0.945)

    y_chest_f = _find_chest_row(f_mask, fy_top, f_px_h)

    waist_candidates = []
    for y in range(fy_top + int(f_px_h * 0.35), fy_top + int(f_px_h * 0.44)):
        span = _row_span(f_mask, y)
        if span is not None:
            waist_candidates.append((span[1] - span[0], y))
    y_waist_f = min(waist_candidates)[1] if waist_candidates else fy_top + int(f_px_h * 0.39)

    sh_span = _row_full_span(f_mask, y_shoulder_f)
    ch_f_span = _row_span(f_mask, y_chest_f)
    wa_f_span = _row_span(f_mask, y_waist_f)
    hi_f_span = _row_span(f_mask, y_hip_f)

    if any(x is None for x in [sh_span, ch_f_span, wa_f_span, hi_f_span]):
        raise ValueError("Could not sample all front torso slices cleanly. Stand upright in an A-pose.")

    y_crotch_f = _find_crotch_row(f_mask, fy_top, fy_bot, hi_f_span)

    def _to_side_y(y_f: int) -> int:
        frac = (y_f - fy_top) / f_px_h
        return int(np.clip(sy_top + frac * s_px_h, sy_top, sy_bot))

    y_chest_s = _to_side_y(y_chest_f)
    y_waist_s = _to_side_y(y_waist_f)
    y_hip_s = _to_side_y(y_hip_f)

    ch_s_span = _row_span(s_mask, y_chest_s)
    wa_s_span = _row_span(s_mask, y_waist_s)
    hi_s_span = _row_span(s_mask, y_hip_s)

    if any(x is None for x in [ch_s_span, wa_s_span, hi_s_span]):
        raise ValueError("Could not sample all side torso slices cleanly.")

    shoulder_cm = (sh_span[1] - sh_span[0]) * cm_per_px_f
    chest_w_cm = (ch_f_span[1] - ch_f_span[0]) * cm_per_px_f
    chest_d_cm = (ch_s_span[1] - ch_s_span[0]) * cm_per_px_s
    waist_w_cm = (wa_f_span[1] - wa_f_span[0]) * cm_per_px_f
    waist_d_cm = (wa_s_span[1] - wa_s_span[0]) * cm_per_px_s
    hip_w_cm = (hi_f_span[1] - hi_f_span[0]) * cm_per_px_f
    hip_d_cm = (hi_s_span[1] - hi_s_span[0]) * cm_per_px_s

    chest_cm = ramanujan_ellipse_perimeter(chest_w_cm, chest_d_cm)
    waist_cm = ramanujan_ellipse_perimeter(waist_w_cm, waist_d_cm)
    hip_cm = ramanujan_ellipse_perimeter(hip_w_cm, hip_d_cm)
    inseam_cm = max(y_ankle_f - y_crotch_f, 1) * cm_per_px_f
    torso_cm = max(y_hip_f - y_shoulder_f, 1) * cm_per_px_f

    sizes = _recommend_sizes(chest_cm, waist_cm, hip_cm, inseam_cm, fit_preference)

    front_ann = front_bgr.copy()
    side_ann = side_bgr.copy()

    f_cnts, _ = cv2.findContours(f_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    s_cnts, _ = cv2.findContours(s_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(front_ann, f_cnts, -1, (80, 220, 140), 2)
    cv2.drawContours(side_ann, s_cnts, -1, (80, 220, 140), 2)

    _draw_caliper(front_ann, sh_span[0], sh_span[1], y_shoulder_f, f"Shoulder {shoulder_cm:.1f} cm", (248, 189, 56))
    _draw_caliper(front_ann, ch_f_span[0], ch_f_span[1], y_chest_f, f"Chest {chest_cm:.1f} cm", (94, 197, 34))
    _draw_caliper(front_ann, wa_f_span[0], wa_f_span[1], y_waist_f, f"Waist {waist_cm:.1f} cm", (56, 165, 255))
    _draw_caliper(front_ann, hi_f_span[0], hi_f_span[1], y_hip_f, f"Hip {hip_cm:.1f} cm", (220, 120, 245))

    cx_inseam = int((wa_f_span[0] + wa_f_span[1]) // 2)
    cv2.line(front_ann, (cx_inseam, y_crotch_f), (cx_inseam, y_ankle_f), (90, 230, 255), 2, cv2.LINE_AA)
    cv2.circle(front_ann, (cx_inseam, y_crotch_f), 4, (90, 230, 255), -1)
    cv2.circle(front_ann, (cx_inseam, y_ankle_f), 4, (90, 230, 255), -1)
    cv2.putText(
        front_ann,
        f"Inseam {inseam_cm:.1f} cm",
        (cx_inseam + 8, int((y_crotch_f + y_ankle_f) / 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (90, 230, 255),
        1,
        cv2.LINE_AA,
    )

    _draw_caliper(side_ann, ch_s_span[0], ch_s_span[1], y_chest_s, f"Depth {chest_d_cm:.1f} cm", (94, 197, 34))
    _draw_caliper(side_ann, wa_s_span[0], wa_s_span[1], y_waist_s, f"Depth {waist_d_cm:.1f} cm", (56, 165, 255))
    _draw_caliper(side_ann, hi_s_span[0], hi_s_span[1], y_hip_s, f"Depth {hip_d_cm:.1f} cm", (220, 120, 245))

    target_h = 640

    def _fit_h(im: np.ndarray) -> np.ndarray:
        sc = target_h / im.shape[0]
        return cv2.resize(im, (int(im.shape[1] * sc), target_h), interpolation=cv2.INTER_AREA)

    combined = np.hstack([_fit_h(front_ann), _fit_h(side_ann)])
    masks_combined = np.hstack(
        [_fit_h(cv2.cvtColor(f_mask, cv2.COLOR_GRAY2BGR)), _fit_h(cv2.cvtColor(s_mask, cv2.COLOR_GRAY2BGR))]
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "height_cm": round(height_cm, 1),
        "backend": f"{f_backend}/{s_backend}",
        "processing_ms": elapsed_ms,
        "measurements": {
            "shoulder_cm": round(shoulder_cm, 1),
            "chest_cm": round(chest_cm, 1),
            "waist_cm": round(waist_cm, 1),
            "hip_cm": round(hip_cm, 1),
            "inseam_cm": round(inseam_cm, 1),
            "torso_cm": round(torso_cm, 1),
        },
        "slice_details": {
            "chest_width_cm": round(chest_w_cm, 1),
            "chest_depth_cm": round(chest_d_cm, 1),
            "waist_width_cm": round(waist_w_cm, 1),
            "waist_depth_cm": round(waist_d_cm, 1),
            "hip_width_cm": round(hip_w_cm, 1),
            "hip_depth_cm": round(hip_d_cm, 1),
        },
        "recommendations": sizes,
        "images": {
            "combined": _encode_png_b64(combined),
            "front_annotated": _encode_png_b64(front_ann),
            "side_annotated": _encode_png_b64(side_ann),
            "masks": _encode_png_b64(masks_combined),
        },
    }


def generate_sample_pair(width: int = 440, height: int = 720) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate realistic synthetic Front + Side standing silhouettes (175 cm proportions)
    on a clean studio backdrop so users can test the entire app in one click.
    """
    bg_color = (232, 236, 240)
    cloth_top = (56, 72, 98)
    cloth_bot = (42, 48, 58)
    skin = (158, 184, 212)

    front = np.full((height, width, 3), bg_color, dtype=np.uint8)
    side = np.full((height, width, 3), bg_color, dtype=np.uint8)
    cx = width // 2

    # Body spans y=60..660 (600 px => at 175 cm, 1 cm ≈ 3.43 px)
    cv2.ellipse(front, (cx, 102), (28, 40), 0, 0, 360, skin, -1)
    cv2.rectangle(front, (cx - 14, 136), (cx + 14, 164), skin, -1)

    torso_pts = np.array(
        [
            [cx - 76, 174],
            [cx + 76, 174],
            [cx + 58, 224],
            [cx + 48, 294],
            [cx + 58, 364],
            [cx - 58, 364],
            [cx - 48, 294],
            [cx - 58, 224],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(front, [torso_pts], cloth_top)

    # Arms angled outward cleanly in A-pose
    cv2.line(front, (cx - 72, 182), (cx - 116, 355), cloth_top, 22, cv2.LINE_AA)
    cv2.line(front, (cx + 72, 182), (cx + 116, 355), cloth_top, 22, cv2.LINE_AA)

    cv2.rectangle(front, (cx - 56, 342), (cx + 56, 372), cloth_bot, -1)
    l_leg = np.array([[cx - 54, 364], [cx - 8, 364], [cx - 14, 656], [cx - 42, 656]], dtype=np.int32)
    r_leg = np.array([[cx + 8, 364], [cx + 54, 364], [cx + 42, 656], [cx + 14, 656]], dtype=np.int32)
    cv2.fillPoly(front, [l_leg, r_leg], cloth_bot)

    cv2.ellipse(side, (cx + 4, 102), (30, 40), 0, 0, 360, skin, -1)
    cv2.rectangle(side, (cx - 13, 136), (cx + 15, 164), skin, -1)
    side_torso = np.array(
        [
            [cx - 38, 174],
            [cx + 44, 174],
            [cx + 46, 226],
            [cx + 38, 294],
            [cx + 42, 364],
            [cx - 44, 364],
            [cx - 37, 294],
            [cx - 43, 226],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(side, [side_torso], cloth_top)
    side_leg = np.array([[cx - 38, 360], [cx + 38, 360], [cx + 24, 656], [cx - 24, 656]], dtype=np.int32)
    cv2.fillPoly(side, [side_leg], cloth_bot)

    return front, side
