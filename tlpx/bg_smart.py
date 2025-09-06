"""Smart threshold background isolation using HSV analysis."""

import cv2
import numpy as np
from typing import Tuple, Optional


def mask_smart(frame_bgr: np.ndarray, 
               hsv_low_v: float = 0.3, 
               hsv_low_s: float = 0.2,
               green_margin: float = 0.1,
               morphology: bool = True,
               edge_pad: bool = False) -> np.ndarray:
    """Create mask using smart HSV thresholding."""
    # Convert to HSV
    frame_hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    
    # Normalize HSV values
    hsv_h = frame_hsv[:, :, 0].astype(np.float32) / 179.0  # OpenCV uses 0-179 for H
    hsv_s = frame_hsv[:, :, 1].astype(np.float32) / 255.0  # S and V are 0-255
    hsv_v = frame_hsv[:, :, 2].astype(np.float32) / 255.0
    
    # Create initial mask based on HSV thresholds
    mask = np.ones_like(hsv_h, dtype=np.uint8)
    
    # Low value (dark) pixels are likely background
    mask = np.logical_and(mask, hsv_v > hsv_low_v)
    
    # Low saturation pixels are likely background
    mask = np.logical_and(mask, hsv_s > hsv_low_s)
    
    # Protect green-dominant pixels (likely plants)
    # Convert BGR to RGB for easier green detection
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    r = frame_rgb[:, :, 0].astype(np.float32) / 255.0
    g = frame_rgb[:, :, 1].astype(np.float32) / 255.0
    b = frame_rgb[:, :, 2].astype(np.float32) / 255.0
    
    # Green dominance: g - max(r,b) > margin
    green_dominant = g - np.maximum(r, b) > green_margin
    
    # High saturation green pixels are likely foreground
    high_sat_green = np.logical_and(green_dominant, hsv_s > 0.3)
    
    # Add green protection to mask
    mask = np.logical_or(mask, high_sat_green)
    
    # Convert to uint8 mask
    mask = mask.astype(np.uint8) * 255
    
    # Apply morphology to clean up the mask
    if morphology:
        # Small kernel for noise removal
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        
        # Larger kernel for filling holes
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    
    # Optional edge padding to avoid edge artifacts
    if edge_pad:
        # Create a border around the mask
        border_size = 10
        h, w = mask.shape
        mask[:border_size, :] = 0  # Top border
        mask[h-border_size:, :] = 0  # Bottom border
        mask[:, :border_size] = 0  # Left border
        mask[:, w-border_size:] = 0  # Right border
    
    return mask


def refine_mask_with_contours(mask: np.ndarray, 
                             min_area: int = 100,
                             max_area: Optional[int] = None) -> np.ndarray:
    """Refine mask by filtering contours based on area."""
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Create new mask
    refined_mask = np.zeros_like(mask)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Filter by area
        if area >= min_area:
            if max_area is None or area <= max_area:
                cv2.fillPoly(refined_mask, [contour], 255)
    
    return refined_mask


def process_frame_smart(frame: np.ndarray, config: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Process a single frame using smart thresholding."""
    # Create mask
    mask = mask_smart(
        frame,
        hsv_low_v=config.get("smart_hsv_low_v", 0.3),
        hsv_low_s=config.get("smart_hsv_low_s", 0.2),
        green_margin=config.get("smart_green_margin", 0.1),
        morphology=config.get("smart_morphology", True),
        edge_pad=config.get("smart_edge_pad", False)
    )
    
    # Apply mask to frame
    masked_frame = frame.copy()
    masked_frame[mask == 0] = 0
    
    return masked_frame, mask


def create_composite_with_black(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Create composite image with black background."""
    # Create black background
    black_bg = np.zeros_like(frame)
    
    # Apply mask
    composite = frame.copy()
    composite[mask == 0] = black_bg[mask == 0]
    
    return composite


def analyze_frame_colors(frame: np.ndarray) -> dict:
    """Analyze frame colors for debugging and parameter tuning."""
    # Convert to HSV
    frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Get statistics for each channel
    h_stats = {
        "mean": np.mean(frame_hsv[:, :, 0]),
        "std": np.std(frame_hsv[:, :, 0]),
        "min": np.min(frame_hsv[:, :, 0]),
        "max": np.max(frame_hsv[:, :, 0]),
        "median": np.median(frame_hsv[:, :, 0])
    }
    
    s_stats = {
        "mean": np.mean(frame_hsv[:, :, 1]),
        "std": np.std(frame_hsv[:, :, 1]),
        "min": np.min(frame_hsv[:, :, 1]),
        "max": np.max(frame_hsv[:, :, 1]),
        "median": np.median(frame_hsv[:, :, 1])
    }
    
    v_stats = {
        "mean": np.mean(frame_hsv[:, :, 2]),
        "std": np.std(frame_hsv[:, :, 2]),
        "min": np.min(frame_hsv[:, :, 2]),
        "max": np.max(frame_hsv[:, :, 2]),
        "median": np.median(frame_hsv[:, :, 2])
    }
    
    # Analyze green dominance
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    r = frame_rgb[:, :, 0].astype(np.float32) / 255.0
    g = frame_rgb[:, :, 1].astype(np.float32) / 255.0
    b = frame_rgb[:, :, 2].astype(np.float32) / 255.0
    
    green_dominance = g - np.maximum(r, b)
    green_stats = {
        "mean": np.mean(green_dominance),
        "std": np.std(green_dominance),
        "min": np.min(green_dominance),
        "max": np.max(green_dominance),
        "median": np.median(green_dominance),
        "positive_pixels": np.sum(green_dominance > 0),
        "total_pixels": green_dominance.size
    }
    
    return {
        "h": h_stats,
        "s": s_stats,
        "v": v_stats,
        "green_dominance": green_stats
    }
