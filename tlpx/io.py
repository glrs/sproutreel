"""I/O utilities for image and video processing."""

import cv2
import numpy as np
from pathlib import Path
from collections.abc import Generator
from typing import Optional, Union
from PIL import Image


def load_image(path: Union[str, Path]) -> np.ndarray:
    """Load an image file as BGR numpy array."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    # Try OpenCV first for better performance
    img = cv2.imread(str(path))
    if img is None:
        # Fallback to PIL for unsupported formats
        pil_img = Image.open(path)
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    return img


def save_image(path: Union[str, Path], image: np.ndarray) -> None:
    """Save a BGR numpy array as an image file atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure image is in uint8 format
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

    # Atomic write: save to temp file then rename
    temp_path = path.with_suffix(f".tmp{path.suffix}")
    try:
        success = cv2.imwrite(str(temp_path), image)
        if not success:
            raise IOError(f"Failed to write image to temporary path: {temp_path}")
        
        # Atomic rename
        temp_path.replace(path)
    except Exception as e:
        # Cleanup temp file on failure
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass
        raise IOError(f"Failed to save image {path}: {e}")


def get_image_files(
    directory: Union[str, Path], extensions: Optional[list[str]] = None
) -> list[Path]:
    """Get sorted list of image files from directory."""
    if extensions is None:
        extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]

    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Directory not found: {directory}")

    image_files = []
    for ext in extensions:
        image_files.extend(directory.glob(f"*{ext}"))
        image_files.extend(directory.glob(f"*{ext.upper()}"))

    # Sort by filename (natural sort would be better but this is simpler)
    return sorted(image_files)


def load_frame_sequence(
    directory: Union[str, Path], extensions: Optional[list[str]] = None
) -> Generator[tuple[int, np.ndarray], None, None]:
    """Load frames from directory as a generator."""
    image_files = get_image_files(directory, extensions)

    for i, file_path in enumerate(image_files):
        try:
            frame = load_image(file_path)
            yield i, frame
        except Exception as e:
            print(f"Warning: Failed to load {file_path}: {e}")
            continue


def get_frame_info(image: np.ndarray) -> dict:
    """Get basic information about an image frame."""
    height, width = image.shape[:2]
    channels = image.shape[2] if len(image.shape) > 2 else 1
    dtype = str(image.dtype)

    return {
        "width": width,
        "height": height,
        "channels": channels,
        "dtype": dtype,
        "size_bytes": image.nbytes,
    }


def resize_image(
    image: np.ndarray,
    width: Optional[int] = None,
    height: Optional[int] = None,
    maintain_aspect: bool = True,
    interpolation: str = "lanczos",
) -> np.ndarray:
    """Resize image with optional aspect ratio preservation."""
    if width is None and height is None:
        return image.copy()

    h, w = image.shape[:2]

    if maintain_aspect:
        if width is not None and height is not None:
            # Both specified, fit within bounds
            scale = min(width / w, height / h)
            new_w, new_h = int(w * scale), int(h * scale)
        elif width is not None:
            # Width specified, calculate height
            scale = width / w
            new_w, new_h = width, int(h * scale)
        else:
            # Height specified, calculate width
            scale = height / h
            new_w, new_h = int(w * scale), height
    else:
        new_w = width if width is not None else w
        new_h = height if height is not None else h

    # Map interpolation string to OpenCV constant
    interp_map = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
    }

    interp = interp_map.get(interpolation, cv2.INTER_LANCZOS4)

    return cv2.resize(image, (new_w, new_h), interpolation=interp)


def crop_image(
    image: np.ndarray, x: int, y: int, width: Optional[int] = None, height: Optional[int] = None
) -> np.ndarray:
    """Crop image to specified region."""
    h, w = image.shape[:2]

    # Ensure coordinates are within bounds
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))

    if width is None:
        width = w - x
    if height is None:
        height = h - y

    # Ensure crop dimensions are within bounds
    width = min(width, w - x)
    height = min(height, h - y)

    return image[y : y + height, x : x + width]


def ensure_uint8(image: np.ndarray) -> np.ndarray:
    """Ensure image is in uint8 format with proper scaling."""
    if image.dtype == np.uint8:
        return image

    if image.dtype in [np.float32, np.float64]:
        if image.max() <= 1.0:
            return (image * 255).astype(np.uint8)
        else:
            return np.clip(image, 0, 255).astype(np.uint8)

    # For other types, try to scale appropriately
    return np.clip(image, 0, 255).astype(np.uint8)


def convert_color_space(image: np.ndarray, from_space: str, to_space: str) -> np.ndarray:
    """Convert image between different color spaces."""
    space_map = {
        "bgr": cv2.COLOR_BGR2RGB,
        "rgb": cv2.COLOR_RGB2BGR,
        "hsv": cv2.COLOR_BGR2HSV,
        "lab": cv2.COLOR_BGR2LAB,
        "gray": cv2.COLOR_BGR2GRAY,
        "yuv": cv2.COLOR_BGR2YUV,
    }

    if from_space == "bgr" and to_space in space_map:
        return cv2.cvtColor(image, space_map[to_space])
    elif from_space == "rgb" and to_space == "bgr":
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        # For other conversions, convert to BGR first then to target
        if from_space != "bgr":
            # This is a simplified approach - in practice you'd want more specific conversions
            raise ValueError(f"Unsupported color space conversion: {from_space} -> {to_space}")

        return cv2.cvtColor(image, space_map[to_space])
