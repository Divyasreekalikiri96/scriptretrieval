"""Stage 3: Unified classical CV image preprocessing for IAM scans and phone photos."""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class PreprocessedWord:
    """Container for canonically preprocessed handwritten word image and metadata."""

    gray_norm: np.ndarray       # float32 (H, W) in [0, 1], 1.0 = white bg, 0.0 = black ink
    ink_norm: np.ndarray        # float32 (H, W) in [0, 1], 0.0 = bg, 1.0 = ink
    binary_mask: np.ndarray     # uint8 (H, W), 255 = ink, 0 = bg
    orig_aspect_ratio: float    # tight_crop_width / max(1, tight_crop_height)
    fg_density: float           # fraction of foreground ink pixels in canonical image
    crop_box: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in input image coordinates


def load_grayscale_uint8(image_input: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
    """Load an image path, PIL Image, or NumPy array as an EXIF-oriented uint8 grayscale array."""
    if isinstance(image_input, str):
        with Image.open(image_input) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img).convert("L")
            return np.array(pil_img, dtype=np.uint8)
    if isinstance(image_input, Image.Image):
        pil_img = ImageOps.exif_transpose(image_input).convert("L")
        return np.array(pil_img, dtype=np.uint8)
    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
            else:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr
    raise TypeError(f"Unsupported image input type: {type(image_input)}")


def flatten_illumination(gray: np.ndarray) -> np.ndarray:
    """Normalize uneven paper illumination via morphological background estimation."""
    h, w = gray.shape
    scale = 1.0
    work = gray
    # Downsample very large phone photos temporarily for fast background estimation
    if max(h, w) > 900:
        scale = 900.0 / max(h, w)
        work = cv2.resize(
            gray,
            (max(16, int(w * scale)), max(16, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    wh, ww = work.shape
    k = max(15, (min(wh, ww) // 5) | 1)
    k = min(k, 81)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_small = cv2.morphologyEx(work, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=max(3.0, k / 4.0))

    if scale != 1.0:
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg = bg_small

    flat = (gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0
    return np.clip(flat, 0, 255).astype(np.uint8)


def sauvola_binarize(
    flat_gray: np.ndarray,
    window_size: Optional[int] = None,
    k: float = 0.22,
    r: float = 128.0,
    max_ink_intensity: int = 225,
) -> np.ndarray:
    """Apply fast Sauvola local adaptive thresholding with a bright-paper contrast gate.

    Returns uint8 mask with ink=255, background=0.
    """
    h, w = flat_gray.shape
    if window_size is None:
        window_size = max(15, (min(h, w) // 4) | 1)
    window_size = min(window_size, max(3, (min(h, w) // 2) | 1))
    if window_size % 2 == 0:
        window_size += 1

    blurred = cv2.GaussianBlur(flat_gray, (3, 3), 0).astype(np.float32)
    mean = cv2.boxFilter(blurred, ddepth=cv2.CV_32F, ksize=(window_size, window_size))
    sq_mean = cv2.boxFilter(blurred * blurred, ddepth=cv2.CV_32F, ksize=(window_size, window_size))
    var = np.maximum(sq_mean - mean * mean, 0.0)
    std = np.sqrt(var)

    thresh = mean * (1.0 + k * (std / r - 1.0))
    ink = (blurred < thresh) & (blurred < float(max_ink_intensity))
    mask = (ink.astype(np.uint8)) * 255

    # Fallback to Otsu only if Sauvola produced near-empty mask on faint clean scans
    if int(np.count_nonzero(mask)) < max(5, int(0.002 * h * w)):
        otsu_t, otsu_mask = cv2.threshold(
            flat_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        if otsu_t < 245:
            mask = np.where(flat_gray < min(otsu_t, 238), 255, 0).astype(np.uint8)
    return mask


def filter_word_components(
    mask: np.ndarray,
    is_photo: bool = False,
) -> np.ndarray:
    """Remove isolated paper specks/outliers while keeping word strokes and i/j dots."""
    h, w = mask.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) == 0:
        return mask

    # Minimum pixel area threshold
    min_area = max(10, int(0.00025 * h * w)) if is_photo else 2
    valid_ids = [i + 1 for i, a in enumerate(areas) if a >= min_area]
    if not valid_ids:
        best_id = int(np.argmax(areas)) + 1
        return np.where(labels == best_id, 255, 0).astype(np.uint8)

    if len(valid_ids) == 1 or not is_photo:
        keep = np.isin(labels, valid_ids)
        return np.where(keep, 255, 0).astype(np.uint8)

    # For photos: determine primary word envelope from top-85% area components
    valid_areas = np.array([stats[i, cv2.CC_STAT_AREA] for i in valid_ids], dtype=np.float32)
    order = np.argsort(valid_areas)[::-1]
    cum = np.cumsum(valid_areas[order])
    total = float(cum[-1])
    core_count = int(np.searchsorted(cum, 0.85 * total)) + 1
    core_ids = [valid_ids[idx] for idx in order[: max(1, core_count)]]

    y1_core = min(int(stats[i, cv2.CC_STAT_TOP]) for i in core_ids)
    y2_core = max(int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]) for i in core_ids)
    x1_core = min(int(stats[i, cv2.CC_STAT_LEFT]) for i in core_ids)
    x2_core = max(int(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]) for i in core_ids)

    core_h = max(1, y2_core - y1_core)
    core_w = max(1, x2_core - x1_core)
    median_core_area = float(np.median([stats[i, cv2.CC_STAT_AREA] for i in core_ids]))

    # Allow reasonable ascender/descender & 'i'/'j' dot zone around the word core
    band_y1 = y1_core - int(0.55 * core_h)
    band_y2 = y2_core + int(0.45 * core_h)
    band_x1 = x1_core - int(0.35 * core_h)
    band_x2 = x2_core + int(0.35 * core_h)

    final_ids = []
    for cid in valid_ids:
        area = float(stats[cid, cv2.CC_STAT_AREA])
        cx, cy = centroids[cid]
        in_band = (band_x1 <= cx <= band_x2) and (band_y1 <= cy <= band_y2)
        if cid in core_ids or (in_band and area >= max(min_area, 0.015 * median_core_area)):
            final_ids.append(cid)

    if not final_ids:
        final_ids = core_ids

    return np.where(np.isin(labels, final_ids), 255, 0).astype(np.uint8)


def normalize_stroke_thickness(mask: np.ndarray, target_ratio: float = 0.045) -> np.ndarray:
    """Mildly thin overly thick marker/phone-photo strokes to better match IAM pen width."""
    h, _ = mask.shape
    if h < 12 or np.count_nonzero(mask) == 0:
        return mask
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    fg_radii = dist[mask > 0]
    if fg_radii.size == 0:
        return mask
    stroke_diameter = 2.0 * float(np.median(fg_radii))
    ratio = stroke_diameter / float(h)
    if ratio > target_ratio * 1.6:
        erode_px = int(min(3, max(1, round((ratio - target_ratio) * h * 0.45))))
        if erode_px >= 1:
            k = 2 * erode_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            eroded = cv2.erode(mask, kernel, iterations=1)
            # Only accept erosion if it preserves >= 35% of foreground pixels (avoids breaking strokes)
            if np.count_nonzero(eroded) >= 0.35 * np.count_nonzero(mask):
                return eroded
    return mask


def preprocess_word_image(
    image_input: Union[str, np.ndarray, Image.Image],
    target_height: int = 48,
    target_width: int = 160,
    is_photo: bool = False,
    padding_px: int = 4,
) -> PreprocessedWord:
    """Unified classical preprocessing for both IAM word images and uploaded photos.

    Steps:
    1. Load EXIF-corrected grayscale image.
    2. Flatten illumination (removes gray paper / shadows without CLAHE artifacts).
    3. Sauvola adaptive thresholding with contrast gate.
    4. Connected-component speck removal & tight bounding-box crop.
    5. Clean background removal (set non-ink pixels to 255) & stroke normalization.
    6. Resize cropped word cleanly into canonical (target_height, target_width) canvas
       with consistent small padding so horizontal PHOC splits align with word ink.
    """
    gray = load_grayscale_uint8(image_input)
    h, w = gray.shape

    flat = flatten_illumination(gray)
    raw_mask = sauvola_binarize(flat)
    clean_mask = filter_word_components(raw_mask, is_photo=is_photo)

    if is_photo:
        clean_mask = normalize_stroke_thickness(clean_mask)

    points = cv2.findNonZero(clean_mask)
    if points is None:
        # Safe fallback for blank/empty image
        blank_gray = np.ones((target_height, target_width), dtype=np.float32)
        blank_ink = np.zeros((target_height, target_width), dtype=np.float32)
        blank_mask = np.zeros((target_height, target_width), dtype=np.uint8)
        return PreprocessedWord(
            gray_norm=blank_gray,
            ink_norm=blank_ink,
            binary_mask=blank_mask,
            orig_aspect_ratio=float(w) / max(1.0, float(h)),
            fg_density=0.0,
            crop_box=(0, 0, w, h),
        )

    x, y, bw, bh = cv2.boundingRect(points)
    pad = max(1, int(round(0.03 * max(bw, bh))))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + bw + pad)
    y2 = min(h, y + bh + pad)

    crop_flat = flat[y1:y2, x1:x2]
    crop_mask = clean_mask[y1:y2, x1:x2]

    # Dilate mask by 1px solely to keep soft anti-aliased ink edges while whitening paper bg
    soft_fg = cv2.dilate(crop_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    crop_clean = np.where(soft_fg > 0, crop_flat, 255).astype(np.uint8)

    # Rescale contrast inside foreground strokes to match canonical dark-ink-on-white
    fg_pixels = crop_clean[crop_mask > 0]
    if fg_pixels.size > 0:
        p10 = float(np.percentile(fg_pixels, 10))
        p95 = 255.0
        if p95 - p10 > 20.0:
            scaled = (crop_clean.astype(np.float32) - p10) / (p95 - p10) * 255.0
            crop_clean = np.clip(scaled, 0, 255).astype(np.uint8)
            crop_clean = np.where(soft_fg > 0, crop_clean, 255).astype(np.uint8)

    orig_aspect_ratio = float(bw) / max(1.0, float(bh))

    # Resize tightly cropped word into inner active box of canonical (target_height, target_width)
    inner_w = max(8, target_width - 2 * padding_px)
    inner_h = max(8, target_height - 2 * padding_px)
    interp = cv2.INTER_AREA if (crop_clean.shape[1] > inner_w or crop_clean.shape[0] > inner_h) else cv2.INTER_CUBIC

    resized_gray = cv2.resize(crop_clean, (inner_w, inner_h), interpolation=interp)
    resized_mask = cv2.resize(crop_mask, (inner_w, inner_h), interpolation=cv2.INTER_NEAREST)

    canvas_gray = np.full((target_height, target_width), 255, dtype=np.uint8)
    canvas_mask = np.zeros((target_height, target_width), dtype=np.uint8)

    canvas_gray[padding_px : padding_px + inner_h, padding_px : padding_px + inner_w] = resized_gray
    canvas_mask[padding_px : padding_px + inner_h, padding_px : padding_px + inner_w] = resized_mask

    gray_norm = canvas_gray.astype(np.float32) / 255.0
    ink_norm = 1.0 - gray_norm
    fg_density = float(np.mean(canvas_mask > 0))

    return PreprocessedWord(
        gray_norm=gray_norm,
        ink_norm=ink_norm,
        binary_mask=canvas_mask,
        orig_aspect_ratio=orig_aspect_ratio,
        fg_density=fg_density,
        crop_box=(x1, y1, x2, y2),
    )


def prepare_legacy_hog_image(
    image_input: Union[str, np.ndarray, Image.Image],
    width: int = 128,
    height: int = 32,
) -> np.ndarray:
    """Reproduce original notebook's centered aspect-preserving 128x32 image for baseline comparison."""
    gray = load_grayscale_uint8(image_input)
    pil_img = Image.fromarray(gray)
    pil_img.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (width, height), 255)
    x = (width - pil_img.width) // 2
    y = (height - pil_img.height) // 2
    canvas.paste(pil_img, (x, y))
    return np.array(canvas, dtype=np.float32) / 255.0
