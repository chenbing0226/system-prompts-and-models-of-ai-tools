from __future__ import annotations

import base64
import io
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image


@dataclass
class NormalSolidColorImageDetectResult:
    """
    单个纯色区域的检测结果

    Attributes:
        x: 区域左上角的 x 坐标（像素）
        y: 区域左上角的 y 坐标（像素）
        width: 区域宽度（像素）
        height: 区域高度（像素）
        area: 区域像素面积
        area_ratio: 区域面积占整图比例 [0,1]
        confidence: 纯色置信度 [0,1]，越接近 1 越纯
        color_rgb: 区域代表颜色（RGB）
        color_hex: 区域代表颜色的十六进制字符串，例如 #RRGGBB
    """

    x: int
    y: int
    width: int
    height: int
    area: int
    area_ratio: float
    confidence: float
    color_rgb: Tuple[int, int, int]
    color_hex: str


def _decode_base64_image(base64_str: str) -> Image.Image:
    """将 base64 字符串解码为 RGB 模式的 PIL Image。

    支持带有 data URL 前缀的字符串（例如 "data:image/png;base64,..."）。
    """
    if "," in base64_str and base64_str.strip().lower().startswith("data:image"):
        base64_str = base64_str.split(",", 1)[1]

    image_bytes = base64.b64decode(base64_str)
    with io.BytesIO(image_bytes) as buffer:
        image = Image.open(buffer)
        return image.convert("RGB")


def _image_to_quantized_labels(image: Image.Image, palette_colors: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """将图像自适应量化为有限调色板，并返回标签图和调色板颜色数组。

    Returns:
        labels: HxW 的整型数组，每个像素的量化颜色索引
        palette_rgb: Nx3 的 uint8 数组，调色板颜色（RGB）
    """
    # 使用自适应调色板量化，降低颜色复杂度，便于连通域分析
    quantized = image.convert("P", palette=Image.ADAPTIVE, colors=max(2, min(256, palette_colors)))
    labels = np.array(quantized, dtype=np.int32)

    palette_list = quantized.getpalette()  # 长度为 768（256*3），或 colors*3
    if palette_list is None or len(palette_list) == 0:
        # 退化情况下，从原图提取唯一颜色（可能较慢，但极少发生）
        rgb = np.array(image, dtype=np.uint8)
        flat = rgb.reshape(-1, 3)
        unique_colors, _ = np.unique(flat, axis=0, return_inverse=True)
        palette_rgb = unique_colors.astype(np.uint8)
    else:
        palette_array = np.array(palette_list, dtype=np.uint8).reshape(-1, 3)
        palette_rgb = palette_array

    return labels, palette_rgb


def _compute_confidence(region_pixels: np.ndarray) -> float:
    """根据区域内原始像素的颜色离散程度估计纯色置信度。

    方法：计算 RGB 通道标准差的平均值 std_mean，按经验阈值映射到 [0,1]。
    std_mean 越小，区域越纯；std_mean≈0 -> 置信度≈1。
    """
    if region_pixels.size == 0:
        return 0.0

    region_pixels_f32 = region_pixels.astype(np.float32)
    # 限制采样数量，避免在超大区域上计算过慢
    max_samples = 5000
    if region_pixels_f32.shape[0] > max_samples:
        indices = np.random.choice(region_pixels_f32.shape[0], size=max_samples, replace=False)
        region_pixels_f32 = region_pixels_f32[indices]

    std_per_channel = region_pixels_f32.std(axis=0)
    std_mean = float(std_per_channel.mean())

    # 将 std_mean 映射到 [0,1]：std_mean=0 -> 1；std_mean>=20 -> ~0
    scale = 20.0
    confidence = 1.0 - (std_mean / scale)
    if confidence < 0.0:
        confidence = 0.0
    if confidence > 1.0:
        confidence = 1.0
    return confidence


def _rgb_to_hex(color_rgb: Tuple[int, int, int]) -> str:
    return "#%02X%02X%02X" % (int(color_rgb[0]), int(color_rgb[1]), int(color_rgb[2]))


def detect_solid_color_areas(
    base64_str: str,
    area_ratio_threshold: float,
    confidence_threshold: float,
) -> List[NormalSolidColorImageDetectResult]:
    """
    检测图像中的纯色区域。

    Args:
        base64_str: 输入图像的 base64 编码字符串（支持 data URL 前缀）
        area_ratio_threshold: 面积比例阈值，小于此值的区域将被忽略（0~1）
        confidence_threshold: 置信度阈值，低于此值的检测结果将被过滤（0~1）

    Returns:
        List[NormalSolidColorImageDetectResult]: 检测结果列表，包含每个纯色区域的位置、面积、置信度和颜色信息
    """
    if area_ratio_threshold < 0.0 or area_ratio_threshold > 1.0:
        raise ValueError("area_ratio_threshold 必须在 [0,1] 范围内")
    if confidence_threshold < 0.0 or confidence_threshold > 1.0:
        raise ValueError("confidence_threshold 必须在 [0,1] 范围内")

    image = _decode_base64_image(base64_str)
    width, height = image.size
    total_area = width * height
    rgb_array = np.array(image, dtype=np.uint8)

    # 量化 + 连通域提取
    label_image, palette_rgb = _image_to_quantized_labels(image, palette_colors=16)

    visited = np.zeros((height, width), dtype=bool)
    results: List[NormalSolidColorImageDetectResult] = []

    # 四邻接方向
    neighbor_offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for y in range(height):
        for x in range(width):
            if visited[y, x]:
                continue
            label_value = label_image[y, x]
            visited[y, x] = True

            # BFS 提取与 (y,x) 同标签的连通区域
            queue: deque[Tuple[int, int]] = deque()
            queue.append((y, x))
            pixel_coords_y: List[int] = []
            pixel_coords_x: List[int] = []
            min_x = x
            min_y = y
            max_x = x
            max_y = y

            while queue:
                cy, cx = queue.popleft()
                pixel_coords_y.append(cy)
                pixel_coords_x.append(cx)

                if cx < min_x:
                    min_x = cx
                if cy < min_y:
                    min_y = cy
                if cx > max_x:
                    max_x = cx
                if cy > max_y:
                    max_y = cy

                for dy, dx in neighbor_offsets:
                    ny = cy + dy
                    nx = cx + dx
                    if ny < 0 or ny >= height or nx < 0 or nx >= width:
                        continue
                    if visited[ny, nx]:
                        continue
                    if label_image[ny, nx] != label_value:
                        continue
                    visited[ny, nx] = True
                    queue.append((ny, nx))

            region_size = len(pixel_coords_y)
            if region_size <= 0:
                continue

            area_ratio = region_size / float(total_area)
            if area_ratio < area_ratio_threshold:
                continue

            # 取原图像素用于颜色代表与置信度计算
            region_pixels = rgb_array[pixel_coords_y, pixel_coords_x, :]

            # 代表颜色：使用区域像素的均值并四舍五入到整数
            mean_color = np.rint(region_pixels.mean(axis=0)).astype(np.int32)
            mean_color_tuple: Tuple[int, int, int] = (
                int(mean_color[0]), int(mean_color[1]), int(mean_color[2])
            )

            confidence = _compute_confidence(region_pixels)
            if confidence < confidence_threshold:
                continue

            result = NormalSolidColorImageDetectResult(
                x=int(min_x),
                y=int(min_y),
                width=int(max_x - min_x + 1),
                height=int(max_y - min_y + 1),
                area=int(region_size),
                area_ratio=float(area_ratio),
                confidence=float(confidence),
                color_rgb=mean_color_tuple,
                color_hex=_rgb_to_hex(mean_color_tuple),
            )
            results.append(result)

    # 按面积从大到小排序，便于消费端优先处理大区域
    results.sort(key=lambda r: r.area, reverse=True)
    return results


__all__ = [
    "NormalSolidColorImageDetectResult",
    "detect_solid_color_areas",
]

