"""Image cropping and scaling operations."""

import cv2
import numpy as np
from typing import Tuple, Dict, Any, Optional
from . import io


def crop_frame(frame: np.ndarray, 
               x: int, y: int, 
               width: Optional[int] = None, 
               height: Optional[int] = None) -> np.ndarray:
    """Crop frame to specified region."""
    h, w = frame.shape[:2]
    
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
    
    return frame[y:y+height, x:x+width]


def scale_frame(frame: np.ndarray, 
                width: Optional[int] = None, 
                height: Optional[int] = None,
                maintain_aspect: bool = True,
                interpolation: str = "lanczos") -> np.ndarray:
    """Scale frame with optional aspect ratio preservation."""
    if width is None and height is None:
        return frame.copy()
    
    h, w = frame.shape[:2]
    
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
        "lanczos": cv2.INTER_LANCZOS4
    }
    
    interp = interp_map.get(interpolation, cv2.INTER_LANCZOS4)
    
    return cv2.resize(frame, (new_w, new_h), interpolation=interp)


def pad_frame(frame: np.ndarray, 
              target_width: int, 
              target_height: int,
              method: str = "center",
              color: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Pad frame to target dimensions."""
    h, w = frame.shape[:2]
    
    if w >= target_width and h >= target_height:
        # Frame is already larger, crop to fit
        return crop_frame(frame, 0, 0, target_width, target_height)
    
    # Calculate padding
    pad_left = pad_right = pad_top = pad_bottom = 0
    
    if method == "center":
        pad_left = (target_width - w) // 2
        pad_right = target_width - w - pad_left
        pad_top = (target_height - h) // 2
        pad_bottom = target_height - h - pad_top
    elif method == "top_left":
        pad_right = target_width - w
        pad_bottom = target_height - h
    elif method == "top_right":
        pad_left = target_width - w
        pad_bottom = target_height - h
    elif method == "bottom_left":
        pad_right = target_width - w
        pad_top = target_height - h
    elif method == "bottom_right":
        pad_left = target_width - w
        pad_top = target_height - h
    else:
        raise ValueError(f"Unknown padding method: {method}")
    
    # Create padded frame
    padded = np.full((target_height, target_width, frame.shape[2]), color, dtype=frame.dtype)
    
    # Place original frame
    y_start = pad_top
    y_end = pad_top + h
    x_start = pad_left
    x_end = pad_left + w
    
    padded[y_start:y_end, x_start:x_end] = frame
    
    return padded


def resize_with_padding(frame: np.ndarray, 
                       target_width: int, 
                       target_height: int,
                       method: str = "fit",
                       padding_color: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Resize frame with padding to maintain aspect ratio."""
    h, w = frame.shape[:2]
    
    if method == "fit":
        # Scale to fit within target dimensions
        scale = min(target_width / w, target_height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # Scale frame
        scaled = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Pad to target dimensions
        return pad_frame(scaled, target_width, target_height, "center", padding_color)
    
    elif method == "fill":
        # Scale to fill target dimensions (may crop)
        scale = max(target_width / w, target_height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # Scale frame
        scaled = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Crop to target dimensions
        return crop_frame(scaled, 0, 0, target_width, target_height)
    
    elif method == "stretch":
        # Stretch to exact target dimensions
        return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4)
    
    else:
        raise ValueError(f"Unknown resize method: {method}")


def process_frame_crop_scale(frame: np.ndarray, config: dict) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Process a single frame for cropping and scaling."""
    if not config.get("enabled", True):
        return frame.copy(), {}
    
    processed_frame = frame.copy()
    metrics = {}
    
    # Apply cropping
    crop_x = config.get("crop_x", 0)
    crop_y = config.get("crop_y", 0)
    crop_width = config.get("crop_width")
    crop_height = config.get("crop_height")
    
    if crop_x > 0 or crop_y > 0 or crop_width is not None or crop_height is not None:
        processed_frame = crop_frame(processed_frame, crop_x, crop_y, crop_width, crop_height)
        metrics["cropping_applied"] = True
        metrics["crop_region"] = {
            "x": crop_x,
            "y": crop_y,
            "width": crop_width,
            "height": crop_height
        }
    
    # Apply scaling
    scale_width = config.get("scale_width")
    scale_height = config.get("scale_height")
    maintain_aspect = config.get("maintain_aspect", True)
    interpolation = config.get("interpolation", "lanczos")
    
    if scale_width is not None or scale_height is not None:
        processed_frame = scale_frame(
            processed_frame, 
            scale_width, 
            scale_height, 
            maintain_aspect, 
            interpolation
        )
        metrics["scaling_applied"] = True
        metrics["scale_params"] = {
            "width": scale_width,
            "height": scale_height,
            "maintain_aspect": maintain_aspect,
            "interpolation": interpolation
        }
    
    # Add final dimensions to metrics
    metrics["final_dimensions"] = {
        "width": processed_frame.shape[1],
        "height": processed_frame.shape[0]
    }
    
    return processed_frame, metrics


def compute_crop_scale_metrics(original: np.ndarray, 
                              processed: np.ndarray, 
                              config: dict) -> Dict[str, Any]:
    """Compute metrics for crop and scale operations."""
    orig_h, orig_w = original.shape[:2]
    proc_h, proc_w = processed.shape[:2]
    
    # Compute size changes
    width_ratio = proc_w / orig_w
    height_ratio = proc_h / orig_h
    area_ratio = (proc_w * proc_h) / (orig_w * orig_h)
    
    # Compute aspect ratio changes
    orig_aspect = orig_w / orig_h
    proc_aspect = proc_w / proc_h
    aspect_change = proc_aspect / orig_aspect
    
    metrics = {
        "original_dimensions": {"width": orig_w, "height": orig_h},
        "processed_dimensions": {"width": proc_w, "height": proc_h},
        "size_ratios": {
            "width": float(width_ratio),
            "height": float(height_ratio),
            "area": float(area_ratio)
        },
        "aspect_ratios": {
            "original": float(orig_aspect),
            "processed": float(proc_aspect),
            "change": float(aspect_change)
        }
    }
    
    return metrics


def auto_crop_edges(frame: np.ndarray, 
                   threshold: float = 0.1,
                   min_margin: int = 10) -> Tuple[int, int, int, int]:
    """Automatically detect and crop empty edges."""
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    
    h, w = gray.shape
    
    # Compute edge threshold
    edge_threshold = threshold * 255
    
    # Find non-empty regions
    non_empty = gray > edge_threshold
    
    # Find bounding box
    rows = np.any(non_empty, axis=1)
    cols = np.any(non_empty, axis=0)
    
    if not np.any(rows) or not np.any(cols):
        # No non-empty regions found
        return min_margin, min_margin, w - 2*min_margin, h - 2*min_margin
    
    # Get bounds
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    
    # Add minimum margin
    x_min = max(0, x_min - min_margin)
    y_min = max(0, y_min - min_margin)
    x_max = min(w, x_max + min_margin)
    y_max = min(h, y_max + min_margin)
    
    return x_min, y_min, x_max - x_min, y_max - y_min
