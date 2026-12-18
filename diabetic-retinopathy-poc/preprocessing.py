"""Upload validation and RetinaGrade's deterministic Python test transform."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

INPUT_SIZE = 512
MAX_UPLOAD_MB = 20
MAX_PIXELS = 25_000_000
MEAN = np.array([0.3858112836164846, 0.2040913117643135, 0.06115751019223669], dtype=np.float32)
STD = np.array([0.2949677943634556, 0.16129463634063174, 0.07802564237306733], dtype=np.float32)


class ImageInputError(ValueError):
    """An image that cannot be accepted for this demo."""


def decode_image(data: bytes) -> Image.Image:
    if len(data) > MAX_UPLOAD_MB * 1024**2:
        raise ImageInputError(f"Choose an image smaller than {MAX_UPLOAD_MB} MB.")

    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ImageInputError("Choose an image with at most 25 megapixels.")
            if getattr(source, "is_animated", False):
                raise ImageInputError("Choose a single-frame retinal photograph.")
            source.verify()
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as source:
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageInputError("Upload a readable JPG, JPEG, or PNG image.") from exc


def preprocess(image: Image.Image) -> np.ndarray:
    """Apply the geometry and normalization published in RetinaGrade's Python pipeline."""
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = (cv2.medianBlur(gray, 5) > 10).astype(np.uint8)
    if not mask.any():
        raise ImageInputError("The image is too dark to identify a visible retinal field.")

    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, crop_width, crop_height, _ = stats[largest]
    if int(crop_width) * int(crop_height) >= 0.10 * width * height:
        rgb = rgb[y : y + crop_height, x : x + crop_width]

    height, width = rgb.shape[:2]
    circle = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(circle, (width // 2, height // 2), round(min(width, height) / 2), 255, -1)
    masked = cv2.bitwise_and(rgb, rgb, mask=circle)
    interpolation = cv2.INTER_AREA if max(width, height) > INPUT_SIZE else cv2.INTER_LINEAR
    resized = cv2.resize(masked, (INPUT_SIZE, INPUT_SIZE), interpolation=interpolation)
    normalized = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, ...])
