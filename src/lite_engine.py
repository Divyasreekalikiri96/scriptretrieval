"""Lightweight pure-NumPy + Pillow inference engine for Vercel serverless deployment.

Requires ONLY `numpy` and `pillow` (keeping Vercel bundle well under 250 MB)
while implementing the exact same classical PHOC, Sauvola preprocessing,
PHOC-aligned Spatial Pyramid HOG, and Ridge matrix projection math.
"""

from collections import deque
from dataclasses import dataclass
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageFilter, ImageOps


@dataclass
class LitePreprocessedWord:
    gray_norm: np.ndarray
    ink_norm: np.ndarray
    binary_mask: np.ndarray
    orig_aspect_ratio: float
    fg_density: float
    crop_box: Tuple[int, int, int, int]


def _load_gray_uint8(image_input: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
    if isinstance(image_input, str):
        with Image.open(image_input) as img:
            img = ImageOps.exif_transpose(img).convert("L")
            return np.array(img, dtype=np.uint8)
    if isinstance(image_input, Image.Image):
        img = ImageOps.exif_transpose(image_input).convert("L")
        return np.array(img, dtype=np.uint8)
    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 3:
            if arr.shape[2] >= 3:
                arr = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])
            else:
                arr = arr[..., 0]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr
    raise TypeError(f"Unsupported image input: {type(image_input)}")


def _flatten_illumination_pil(gray: np.ndarray) -> np.ndarray:
    """Estimate smooth paper background via Pillow MaxFilter + GaussianBlur and divide."""
    h, w = gray.shape
    scale = 1.0
    pil_gray = Image.fromarray(gray)
    if max(h, w) > 640:
        scale = 640.0 / max(h, w)
        pil_work = pil_gray.resize(
            (max(16, int(w * scale)), max(16, int(h * scale))),
            Image.Resampling.BILINEAR,
        )
    else:
        pil_work = pil_gray

    wh, ww = pil_work.size[1], pil_work.size[0]
    k = max(11, (min(wh, ww) // 6) | 1)
    k = min(k, 45)
    bg_pil = pil_work.filter(ImageFilter.MaxFilter(size=k))
    bg_pil = bg_pil.filter(ImageFilter.GaussianBlur(radius=max(2.0, k / 4.0)))
    if scale != 1.0:
        bg_pil = bg_pil.resize((w, h), Image.Resampling.BILINEAR)

    bg = np.array(bg_pil, dtype=np.float32)
    flat = (gray.astype(np.float32) / np.maximum(bg, 1.0)) * 255.0
    return np.clip(flat, 0, 255).astype(np.uint8)


def _box_mean_and_std(img: np.ndarray, win: int) -> Tuple[np.ndarray, np.ndarray]:
    """O(HW) local mean and std using padded 2D integral images in pure NumPy."""
    r = win // 2
    padded = np.pad(img.astype(np.float64), ((r, r), (r, r)), mode="reflect")
    padded_sq = padded * padded

    def _rect_sum(arr: np.ndarray) -> np.ndarray:
        integ = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
        integ[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
        h, w = img.shape
        return (
            integ[win : win + h, win : win + w]
            - integ[0:h, win : win + w]
            - integ[win : win + h, 0:w]
            + integ[0:h, 0:w]
        )

    area = float(win * win)
    mean = _rect_sum(padded) / area
    sq_mean = _rect_sum(padded_sq) / area
    var = np.maximum(sq_mean - mean * mean, 0.0)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def _otsu_threshold(gray: np.ndarray) -> int:
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    sum_total = float(np.dot(np.arange(256), hist))
    sum_b = 0.0
    w_b = 0
    max_var = -1.0
    thresh = 128
    for t in range(256):
        w_b += int(hist[t])
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += float(t * hist[t])
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = float(w_b) * float(w_f) * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            thresh = t
    return thresh


def _sauvola_binarize_lite(
    flat_gray: np.ndarray,
    k: float = 0.22,
    r: float = 128.0,
    max_ink_intensity: int = 225,
) -> np.ndarray:
    h, w = flat_gray.shape
    blur_pil = Image.fromarray(flat_gray).filter(ImageFilter.GaussianBlur(radius=1.0))
    blurred = np.array(blur_pil, dtype=np.float32)

    win = max(15, (min(h, w) // 4) | 1)
    win = min(win, max(3, (min(h, w) // 2) | 1))
    if win % 2 == 0:
        win += 1

    mean, std = _box_mean_and_std(blurred, win)
    thresh = mean * (1.0 + k * (std / r - 1.0))
    ink = (blurred < thresh) & (blurred < float(max_ink_intensity))
    mask = (ink.astype(np.uint8)) * 255

    if int(np.count_nonzero(mask)) < max(5, int(0.002 * h * w)):
        otsu_t = _otsu_threshold(flat_gray)
        if otsu_t < 245:
            mask = np.where(flat_gray < min(otsu_t, 238), 255, 0).astype(np.uint8)
    return mask


def _filter_components_lite(mask: np.ndarray, is_photo: bool = True) -> np.ndarray:
    """Fast connected-component speck removal in pure NumPy/Python."""
    h, w = mask.shape
    # Work at <= 320px long side for sub-millisecond BFS connected components
    scale = 1.0
    work = mask
    if max(h, w) > 320:
        scale = 320.0 / max(h, w)
        nw = max(8, int(round(w * scale)))
        nh = max(8, int(round(h * scale)))
        work = np.array(
            Image.fromarray(mask).resize((nw, nh), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )

    wh, ww = work.shape
    fg = work > 0
    visited = np.zeros((wh, ww), dtype=bool)
    comps: List[Tuple[int, int, int, int, int, float, float]] = []  # area, x1,y1,x2,y2,cx,cy

    ys, xs = np.where(fg)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        area = 0
        x1 = x2 = sx
        y1 = y2 = sy
        sum_x = 0
        sum_y = 0
        while q:
            cy, cx = q.popleft()
            area += 1
            sum_x += cx
            sum_y += cy
            if cx < x1:
                x1 = cx
            if cx > x2:
                x2 = cx
            if cy < y1:
                y1 = cy
            if cy > y2:
                y2 = cy
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= wh:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = cx + dx
                    if 0 <= nx < ww and fg[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
        comps.append((area, x1, y1, x2 + 1, y2 + 1, sum_x / area, sum_y / area))

    if not comps:
        return mask

    min_area = max(3, int(0.00025 * wh * ww)) if is_photo else 1
    valid = [c for c in comps if c[0] >= min_area]
    if not valid:
        valid = [max(comps, key=lambda c: c[0])]

    if is_photo and len(valid) > 1:
        valid_sorted = sorted(valid, key=lambda c: c[0], reverse=True)
        total_area = sum(c[0] for c in valid_sorted)
        core = []
        acc = 0
        for c in valid_sorted:
            core.append(c)
            acc += c[0]
            if acc >= 0.85 * total_area:
                break
        y1_c = min(c[2] for c in core)
        y2_c = max(c[4] for c in core)
        x1_c = min(c[1] for c in core)
        x2_c = max(c[3] for c in core)
        core_h = max(1, y2_c - y1_c)
        med_area = float(np.median([c[0] for c in core]))

        by1, by2 = y1_c - 0.55 * core_h, y2_c + 0.45 * core_h
        bx1, bx2 = x1_c - 0.35 * core_h, x2_c + 0.35 * core_h
        kept = [
            c
            for c in valid
            if (c in core) or (bx1 <= c[5] <= bx2 and by1 <= c[6] <= by2 and c[0] >= max(min_area, 0.015 * med_area))
        ]
        if not kept:
            kept = core
    else:
        kept = valid

    # Build clean keep-region mask at original resolution
    keep_mask = np.zeros_like(mask, dtype=np.uint8)
    for _, kx1, ky1, kx2, ky2, _, _ in kept:
        ox1 = max(0, int(np.floor(kx1 / scale)) - 2)
        oy1 = max(0, int(np.floor(ky1 / scale)) - 2)
        ox2 = min(w, int(np.ceil(kx2 / scale)) + 2)
        oy2 = min(h, int(np.ceil(ky2 / scale)) + 2)
        keep_mask[oy1:oy2, ox1:ox2] = mask[oy1:oy2, ox1:ox2]
    return keep_mask


def preprocess_word_image_lite(
    image_input: Union[str, np.ndarray, Image.Image],
    target_height: int = 48,
    target_width: int = 160,
    is_photo: bool = True,
    padding_px: int = 4,
) -> LitePreprocessedWord:
    """Unified classical preprocessing using pure NumPy + Pillow."""
    gray = _load_gray_uint8(image_input)
    h, w = gray.shape
    flat = _flatten_illumination_pil(gray)
    raw_mask = _sauvola_binarize_lite(flat)
    clean_mask = _filter_components_lite(raw_mask, is_photo=is_photo)

    ys, xs = np.where(clean_mask > 0)
    if ys.size == 0:
        return LitePreprocessedWord(
            gray_norm=np.ones((target_height, target_width), dtype=np.float32),
            ink_norm=np.zeros((target_height, target_width), dtype=np.float32),
            binary_mask=np.zeros((target_height, target_width), dtype=np.uint8),
            orig_aspect_ratio=float(w) / max(1.0, float(h)),
            fg_density=0.0,
            crop_box=(0, 0, w, h),
        )

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x2 - x1, y2 - y1
    pad = max(1, int(round(0.03 * max(bw, bh))))
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)

    crop_flat = flat[y1:y2, x1:x2]
    crop_mask = clean_mask[y1:y2, x1:x2]
    soft_fg = np.array(Image.fromarray(crop_mask).filter(ImageFilter.MaxFilter(3)), dtype=np.uint8)
    crop_clean = np.where(soft_fg > 0, crop_flat, 255).astype(np.uint8)

    fg_pixels = crop_clean[crop_mask > 0]
    if fg_pixels.size > 0:
        p10 = float(np.percentile(fg_pixels, 10))
        if 255.0 - p10 > 20.0:
            scaled = (crop_clean.astype(np.float32) - p10) / (255.0 - p10) * 255.0
            crop_clean = np.where(soft_fg > 0, np.clip(scaled, 0, 255), 255).astype(np.uint8)

    orig_aspect_ratio = float(bw) / max(1.0, float(bh))
    inner_w = max(8, target_width - 2 * padding_px)
    inner_h = max(8, target_height - 2 * padding_px)

    resamp = Image.Resampling.BILINEAR if (crop_clean.shape[1] > inner_w or crop_clean.shape[0] > inner_h) else Image.Resampling.BICUBIC
    resized_gray = np.array(
        Image.fromarray(crop_clean).resize((inner_w, inner_h), resamp), dtype=np.uint8
    )
    resized_mask = np.array(
        Image.fromarray(crop_mask).resize((inner_w, inner_h), Image.Resampling.NEAREST),
        dtype=np.uint8,
    )

    canvas_gray = np.full((target_height, target_width), 255, dtype=np.uint8)
    canvas_mask = np.zeros((target_height, target_width), dtype=np.uint8)
    canvas_gray[padding_px : padding_px + inner_h, padding_px : padding_px + inner_w] = resized_gray
    canvas_mask[padding_px : padding_px + inner_h, padding_px : padding_px + inner_w] = resized_mask

    gray_norm = canvas_gray.astype(np.float32) / 255.0
    ink_norm = 1.0 - gray_norm
    fg_density = float(np.mean(canvas_mask > 0))

    return LitePreprocessedWord(
        gray_norm=gray_norm,
        ink_norm=ink_norm,
        binary_mask=canvas_mask,
        orig_aspect_ratio=orig_aspect_ratio,
        fg_density=fg_density,
        crop_box=(x1, y1, x2, y2),
    )


def _l2_norm(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n >= eps else v


def _power_l2(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return _l2_norm(np.sign(v) * np.sqrt(np.abs(v)), eps=eps)


def _sobel_gradients(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy 3x3 Sobel gradients."""
    p = np.pad(img.astype(np.float32), ((1, 1), (1, 1)), mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    )
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    )
    return gx, gy


def extract_sp_hog_lite(word: LitePreprocessedWord) -> np.ndarray:
    """Pure-NumPy PHOC-aligned Spatial Pyramid HOG + Structural Profiles (4,098 dims)."""
    ink = word.ink_norm
    mask = (word.binary_mask > 0).astype(np.float32)
    h, w = ink.shape
    orientations = 9

    gx, gy = _sobel_gradients(ink)
    mag = np.hypot(gx, gy)
    angle = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    bin_w = 180.0 / orientations
    bf = angle / bin_w
    b0 = np.floor(bf).astype(np.int32) % orientations
    b1 = (b0 + 1) % orientations
    frac = bf - np.floor(bf)
    w0 = mag * (1.0 - frac)
    w1 = mag * frac

    ori_maps = np.zeros((orientations, h, w), dtype=np.float32)
    for b in range(orientations):
        ori_maps[b] = np.where(b0 == b, w0, 0.0) + np.where(b1 == b, w1, 0.0)

    # 1. PHOC horizontal pyramid (levels 1..5) x 4 vertical bands = 540 dims
    y_bands = [
        (0, h),
        (0, max(1, h // 3)),
        (h // 3, max(h // 3 + 1, (2 * h) // 3)),
        ((2 * h) // 3, h),
    ]
    pyr_blocks: List[np.ndarray] = []
    for level in (1, 2, 3, 4, 5):
        for reg in range(level):
            x1 = int(round(reg * w / level))
            x2 = max(x1 + 1, int(round((reg + 1) * w / level)))
            for yy1, yy2 in y_bands:
                hist = ori_maps[:, yy1:yy2, x1:x2].sum(axis=(1, 2))
                pyr_blocks.append(_power_l2(hist))
    pyramid_grad = np.concatenate(pyr_blocks).astype(np.float32)

    # 2. Dense 8x8 cell, 2x2 block L2-Hys HOG on 48x160 -> (6-1)*(20-1)*36 = 3,420 dims
    cell = 8
    nc_y, nc_x = h // cell, w // cell
    cells = ori_maps[:, : nc_y * cell, : nc_x * cell].reshape(
        orientations, nc_y, cell, nc_x, cell
    ).sum(axis=(2, 4))  # (9, 6, 20)
    hog_blocks = []
    for cy in range(nc_y - 1):
        for cx in range(nc_x - 1):
            blk = cells[:, cy : cy + 2, cx : cx + 2].ravel()
            n1 = np.sqrt(np.sum(blk * blk) + 1e-5)
            blk = np.minimum(blk / n1, 0.2)
            n2 = np.sqrt(np.sum(blk * blk) + 1e-5)
            hog_blocks.append(blk / n2)
    dense_hog = _l2_norm(np.concatenate(hog_blocks).astype(np.float32))

    # 3. Structural profiles (138 dims)
    v_proj = ink.mean(axis=0)
    v_bins = np.array([seg.mean() for seg in np.array_split(v_proj, 32)], dtype=np.float32)
    h_proj = ink.mean(axis=1)
    h_bins = np.array([seg.mean() for seg in np.array_split(h_proj, 16)], dtype=np.float32)

    has_ink = mask.sum(axis=0) > 0
    upper = np.where(has_ink, np.argmax(mask > 0, axis=0) / float(h), 1.0)
    lower = np.where(has_ink, (h - 1 - np.argmax(mask[::-1] > 0, axis=0)) / float(h), 0.0)
    upper_bins = np.array([seg.mean() for seg in np.array_split(upper, 32)], dtype=np.float32)
    lower_bins = np.array([seg.mean() for seg in np.array_split(lower, 32)], dtype=np.float32)

    v_trans = np.abs(np.diff(mask, axis=0, prepend=0)).sum(axis=0) / float(h)
    h_trans = np.abs(np.diff(mask, axis=1, prepend=0)).sum(axis=1) / float(w)
    v_trans_bins = np.array([seg.mean() for seg in np.array_split(v_trans, 16)], dtype=np.float32)
    h_trans_bins = np.array([seg.mean() for seg in np.array_split(h_trans, 8)], dtype=np.float32)
    scalars = np.array([np.log1p(word.orig_aspect_ratio) / 3.0, word.fg_density], dtype=np.float32)

    struct = np.concatenate(
        [
            _l2_norm(v_bins),
            _l2_norm(h_bins),
            _l2_norm(upper_bins),
            _l2_norm(lower_bins),
            _l2_norm(v_trans_bins),
            _l2_norm(h_trans_bins),
            scalars,
        ]
    ).astype(np.float32)

    return _l2_norm(np.concatenate([pyramid_grad, dense_hog, struct]).astype(np.float32))


def generate_phoc_lite(word: str, phoc_cfg: Dict) -> np.ndarray:
    """Pure-NumPy PHOC generator matching src/phoc.py config JSON."""
    norm = "".join(str(word).strip().lower().split())
    characters = phoc_cfg["characters"]
    bigrams = phoc_cfg.get("bigrams", [])
    u_levels = phoc_cfg.get("unigram_levels", [1, 2, 3, 4, 5])
    b_levels = phoc_cfg.get("bigram_levels", [2])
    ov_thresh = float(phoc_cfg.get("overlap_threshold", 0.5))

    total_dim = sum(u_levels) * len(characters) + sum(b_levels) * len(bigrams)
    vec = np.zeros(total_dim, dtype=np.float32)
    n = len(norm)
    if n == 0:
        return vec

    c_idx_map = {c: i for i, c in enumerate(characters)}
    eps = 1e-9
    offset = 0
    for level in u_levels:
        for reg in range(level):
            rs, re = reg / level, (reg + 1) / level
            for pos, ch in enumerate(norm):
                ci = c_idx_map.get(ch)
                if ci is None:
                    continue
                cs, ce = pos / n, (pos + 1) / n
                if min(ce, re) - max(cs, rs) >= ov_thresh * (1.0 / n) - eps:
                    vec[offset + ci] = 1.0
            offset += len(characters)

    if bigrams and n >= 2:
        b_idx_map = {b: i for i, b in enumerate(bigrams)}
        for level in b_levels:
            for reg in range(level):
                rs, re = reg / level, (reg + 1) / level
                for pos in range(n - 1):
                    bi = b_idx_map.get(norm[pos : pos + 2])
                    if bi is None:
                        continue
                    bs, be = pos / n, (pos + 2) / n
                    if min(be, re) - max(bs, rs) >= ov_thresh * (2.0 / n) - eps:
                        vec[offset + bi] = 1.0
                offset += len(bigrams)

    return vec


class LiteRetrievalEngine:
    """Self-contained pure-NumPy + Pillow retrieval engine for Vercel serverless."""

    def __init__(self, assets_dir: str) -> None:
        self.assets_dir = assets_dir
        with open(os.path.join(assets_dir, "phoc_config.json"), "r", encoding="utf-8") as f:
            self.phoc_config = json.load(f)
        with open(os.path.join(assets_dir, "gallery_meta.json"), "r", encoding="utf-8") as f:
            self.gallery_meta = json.load(f)

        phoc_mat = np.load(os.path.join(assets_dir, "gallery_phoc.npy")).astype(np.float32)
        norms = np.linalg.norm(phoc_mat, axis=1, keepdims=True)
        self.gallery_phoc_norm = phoc_mat / np.maximum(norms, 1e-8)

        weights = np.load(os.path.join(assets_dir, "model_weights.npz"))
        self.svd_components = weights.get("svd_components")
        self.scaler_mean = weights.get("scaler_mean")
        self.scaler_scale = weights.get("scaler_scale")
        self.ridge_coef = weights["ridge_coef"].astype(np.float32)        # (D_in, D_phoc)
        self.ridge_intercept = weights["ridge_intercept"].astype(np.float32)  # (D_phoc,)

    def _transform_features(self, raw_feat: np.ndarray) -> np.ndarray:
        x = raw_feat.astype(np.float32).reshape(1, -1)
        if self.svd_components is not None:
            x = x @ self.svd_components.T
        if self.scaler_mean is not None and self.scaler_scale is not None:
            x = (x - self.scaler_mean) / np.maximum(self.scaler_scale, 1e-8)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(norm, 1e-8)

    def _predict_phoc(self, raw_feat: np.ndarray) -> np.ndarray:
        x_proj = self._transform_features(raw_feat)
        pred = x_proj @ self.ridge_coef + self.ridge_intercept
        pred = np.clip(pred[0], 0.0, None)
        return _l2_norm(pred)

    def _rank_gallery(self, query_vec: np.ndarray, top_k: int = 5, deduplicate: bool = True) -> List[Dict]:
        q = _l2_norm(query_vec.astype(np.float32).ravel())
        sims = self.gallery_phoc_norm @ q
        order = np.argsort(sims)[::-1]
        results: List[Dict] = []
        seen = set()
        for idx in order:
            meta = self.gallery_meta["items"][int(idx)]
            w_key = meta["transcription"].strip().lower()
            if deduplicate:
                if w_key in seen:
                    continue
                seen.add(w_key)
            results.append(
                {
                    "rank": len(results) + 1,
                    "word_id": meta["word_id"],
                    "transcription": meta["transcription"],
                    "similarity": float(sims[int(idx)]),
                    "image_rel_path": meta["image_rel_path"],
                }
            )
            if len(results) >= top_k:
                break
        return results

    def search_by_text(self, query_text: str, top_k: int = 5, deduplicate: bool = True) -> List[Dict]:
        q_phoc = generate_phoc_lite(query_text, self.phoc_config)
        if float(np.linalg.norm(q_phoc)) < 1e-8:
            raise ValueError("Query has no characters in PHOC vocabulary.")
        return self._rank_gallery(q_phoc, top_k=top_k, deduplicate=deduplicate)

    def search_by_image(
        self,
        image_input: Union[str, np.ndarray, Image.Image],
        top_k: int = 5,
        is_photo: bool = True,
        deduplicate: bool = True,
    ) -> Dict:
        prep = preprocess_word_image_lite(image_input, is_photo=is_photo)
        raw_feat = extract_sp_hog_lite(prep)
        pred_phoc = self._predict_phoc(raw_feat)
        matches = self._rank_gallery(pred_phoc, top_k=top_k, deduplicate=deduplicate)

        chars = self.phoc_config["characters"]
        lvl1 = pred_phoc[: len(chars)]
        top_c_idx = np.argsort(lvl1)[::-1][:8]
        top_chars = [f"{chars[i]} ({lvl1[i]:.2f})" for i in top_c_idx if lvl1[i] > 0]

        return {
            "matches": matches,
            "preprocessed_gray_u8": (prep.gray_norm * 255.0).astype(np.uint8),
            "fg_density": prep.fg_density,
            "aspect_ratio": prep.orig_aspect_ratio,
            "top_predicted_chars": top_chars,
        }
