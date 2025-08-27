from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


@dataclass
class GeneratedImageInfo:
    """Container for a generated image and its annotations.

    Attributes:
        image_path: Absolute or relative path where the generated image was saved.
        label: Class label for all generated boxes. Always 'screen_solid_color'.
        bboxes: List of normalized bounding boxes [x0, y0, x1, y1], values in [0, 1].
    """

    image_path: str
    label: str
    bboxes: List[Tuple[float, float, float, float]]


_NAMED_COLORS_RGB = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "gray": (128, 128, 128),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "red": (255, 0, 0),
    "green": (0, 255, 0),
}


def _resolve_fill_value(img: Image.Image, color_name: str) -> Tuple[int, ...] | int:
    """Resolve fill value compatible with the image mode.

    For grayscale (mode 'L'), returns an int. For RGB/RGBA, returns a tuple with
    the appropriate number of channels. Alpha channel (if present) is preserved
    by appending a fully opaque alpha value (255).
    """

    color_name = (color_name or "black").lower()
    if color_name not in _NAMED_COLORS_RGB:
        color_name = "black"

    rgb = _NAMED_COLORS_RGB[color_name]

    # Handle common image modes explicitly. For any other mode, convert to RGB array semantics.
    if img.mode in ("1", "L"):
        # Grayscale: use luminance (Y). Map from RGB using simple average to be robust.
        return int(round(sum(rgb) / 3))
    if img.mode == "LA":
        return int(round(sum(rgb) / 3)), 255
    if img.mode == "RGB":
        return rgb
    if img.mode == "RGBA":
        return rgb + (255,)

    # For other modes (e.g., CMYK, P), fall back to RGB semantics by converting np array later.
    return rgb


def _rectangles_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    """Return True if rectangles strictly overlap in area (edge-touching is allowed)."""

    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b

    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)

    return (inter_x0 < inter_x1) and (inter_y0 < inter_y1)


def _sample_non_overlapping_rectangles(
    width: int,
    height: int,
    min_rectangles: int,
    max_rectangles: int,
    min_area_ratio: float = 0.10,
    max_attempts_per_rect: int = 100,
) -> List[Tuple[int, int, int, int]]:
    """Sample a set of non-overlapping axis-aligned rectangles.

    Rectangles are represented as (x0, y0, x1, y1) with integer coordinates, half-open on the
    right/bottom for array slicing convenience. Each rectangle has area at least
    `min_area_ratio * width * height`. Edge-touching between rectangles is allowed.
    """

    if min_rectangles < 1:
        min_rectangles = 1
    if max_rectangles < min_rectangles:
        max_rectangles = min_rectangles

    num_rects = random.randint(min_rectangles, max_rectangles)
    min_area = max(1, int(np.ceil(min_area_ratio * width * height)))

    rectangles: List[Tuple[int, int, int, int]] = []
    for _ in range(num_rects):
        placed = False
        for _attempt in range(max_attempts_per_rect):
            # Randomly pick corners ensuring positive area
            x0 = random.randint(0, max(0, width - 2))
            y0 = random.randint(0, max(0, height - 2))
            x1 = random.randint(x0 + 1, width)
            y1 = random.randint(y0 + 1, height)

            if (x1 - x0) * (y1 - y0) < min_area:
                continue

            candidate = (x0, y0, x1, y1)
            if any(_rectangles_overlap(candidate, r) for r in rectangles):
                continue

            rectangles.append(candidate)
            placed = True
            break

        # If unable to place this rectangle within the attempts, stop early.
        if not placed:
            break

    return rectangles


def generate_screen_solid_color_image(
    image_filepath: str,
    save_image_filepath: str,
    min_times: int = 1,
    max_times: int = 3,
    color: str = "black",
) -> Optional[GeneratedImageInfo]:
    """
    生成 screen_solid_color 图像（不重叠的黑/白矩形块）。

    该函数在输入图像上随机生成 1~3 个面积不少于整图 10% 的矩形区域，并以 color 颜色进行填充。
    所有矩形之间禁止重叠（允许边界恰好接触）。生成后的图像会写入 `save_image_filepath`，
    同时返回包含 YOLO 归一化标注的结果。

    参数:
        image_filepath: 源图像路径，必须存在且可读。
        save_image_filepath: 生成结果图像的保存路径，其父目录应可写。
        min_times: 最少在图像中操作多少个区域
        max_times: 最多在图像中操作多少个区域
        color: 填充颜色，可选 'black', 'white', 'gray', 'blue', 'yellow', 'red', 'green'

    返回:
        GeneratedImageInfo: 包含保存后的图像路径与 label 为 'screen_solid_color' 的归一化框坐标。
        若输入无效、读图失败或未成功生成任何区域，则返回 None。

    备注:
        - 归一化框坐标格式为 [x0, y0, x1, y1]，范围均为 [0, 1]。
        - 支持灰度与多通道图像；填充值分别为 0/255 或 (0, 0, 0)/(255, 255, 255)。
        - 每个候选矩形最多尝试 100 次以满足面积与不重叠约束。
    """

    # Validate paths
    if not isinstance(image_filepath, str) or not image_filepath:
        return None
    if not os.path.exists(image_filepath) or not os.path.isfile(image_filepath):
        return None

    # Read image
    try:
        img = Image.open(image_filepath)
    except Exception:
        return None

    # Ensure we can work with it in numpy
    try:
        np_img = np.array(img)
    except Exception:
        # Fallback: convert to RGB then to np array
        try:
            img = img.convert("RGB")
            np_img = np.array(img)
        except Exception:
            return None

    # Dimensions
    if np_img.ndim == 2:
        height, width = np_img.shape
        channels = 1
    elif np_img.ndim == 3:
        height, width, channels = np_img.shape
    else:
        return None

    # Sample rectangles
    rectangles = _sample_non_overlapping_rectangles(
        width=width,
        height=height,
        min_rectangles=int(min_times),
        max_rectangles=int(max_times),
        min_area_ratio=0.10,
        max_attempts_per_rect=100,
    )

    if not rectangles:
        return None

    # Resolve fill color compatible with image mode
    fill_value = _resolve_fill_value(img, color)

    # Draw rectangles (in-place on numpy array)
    result = np_img.copy()

    for (x0, y0, x1, y1) in rectangles:
        if channels == 1:
            result[y0:y1, x0:x1] = int(fill_value)  # type: ignore[arg-type]
        else:
            # Broadcast to channel dimension if needed
            if isinstance(fill_value, tuple):
                base = list(fill_value)
                if len(base) < channels:
                    # Pad with 255 for extra channels (e.g., alpha) to avoid transparency
                    base = base + [255] * (channels - len(base))
                elif len(base) > channels:
                    base = base[:channels]
                fv = np.array(base, dtype=result.dtype)
            else:
                fv = np.array([fill_value] * channels, dtype=result.dtype)

            result[y0:y1, x0:x1] = fv

    # Save image
    try:
        save_dir = os.path.dirname(save_image_filepath)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        Image.fromarray(result).save(save_image_filepath)
    except Exception:
        return None

    # Build normalized bboxes
    bboxes: List[Tuple[float, float, float, float]] = []
    for (x0, y0, x1, y1) in rectangles:
        bboxes.append(
            (
                max(0.0, min(1.0, x0 / float(width))),
                max(0.0, min(1.0, y0 / float(height))),
                max(0.0, min(1.0, x1 / float(width))),
                max(0.0, min(1.0, y1 / float(height))),
            )
        )

    return GeneratedImageInfo(
        image_path=save_image_filepath,
        label="screen_solid_color",
        bboxes=bboxes,
    )

