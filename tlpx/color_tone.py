"""Color and tone adjustment processing."""

import cv2
import numpy as np
from typing import Tuple, Dict, Any, Optional


def apply_white_balance(frame: np.ndarray, 
                       method: str = "simple",
                       gains: Optional[Tuple[float, float, float]] = None) -> np.ndarray:
    """Apply white balance correction."""
    if method == "simple" and gains is not None:
        # Apply per-channel gains
        r_gain, g_gain, b_gain = gains
        frame_float = frame.astype(np.float32)
        
        frame_float[:, :, 0] *= b_gain  # B channel
        frame_float[:, :, 1] *= g_gain  # G channel
        frame_float[:, :, 2] *= r_gain  # R channel
        
        frame_balanced = np.clip(frame_float, 0, 255).astype(np.uint8)
        return frame_balanced
    
    elif method == "gray_world":
        # Gray world assumption: average of each channel should be equal
        frame_float = frame.astype(np.float32)
        
        # Compute average of each channel
        avg_b = np.mean(frame_float[:, :, 0])
        avg_g = np.mean(frame_float[:, :, 1])
        avg_r = np.mean(frame_float[:, :, 2])
        
        # Compute gains to make all averages equal
        avg_gray = (avg_b + avg_g + avg_r) / 3.0
        
        b_gain = avg_gray / avg_b if avg_b > 0 else 1.0
        g_gain = avg_gray / avg_g if avg_g > 0 else 1.0
        r_gain = avg_gray / avg_r if avg_r > 0 else 1.0
        
        # Apply gains
        frame_float[:, :, 0] *= b_gain
        frame_float[:, :, 1] *= g_gain
        frame_float[:, :, 2] *= r_gain
        
        frame_balanced = np.clip(frame_float, 0, 255).astype(np.uint8)
        return frame_balanced
    
    else:
        return frame.copy()


def apply_exposure(frame: np.ndarray, exposure_value: float) -> np.ndarray:
    """Apply exposure adjustment."""
    # Convert to float
    frame_float = frame.astype(np.float32)
    
    # Apply exposure (positive values brighten, negative darken)
    exposure_factor = 2.0 ** exposure_value
    frame_exposed = frame_float * exposure_factor
    
    # Clamp to valid range
    frame_exposed = np.clip(frame_exposed, 0, 255)
    
    return frame_exposed.astype(np.uint8)


def apply_contrast(frame: np.ndarray, contrast_value: float) -> np.ndarray:
    """Apply contrast adjustment."""
    # Convert to float
    frame_float = frame.astype(np.float32)
    
    # Apply contrast
    frame_contrast = (frame_float - 128) * contrast_value + 128
    
    # Clamp to valid range
    frame_contrast = np.clip(frame_contrast, 0, 255)
    
    return frame_contrast.astype(np.uint8)


def apply_saturation(frame: np.ndarray, saturation_value: float) -> np.ndarray:
    """Apply saturation adjustment."""
    # Convert to HSV
    frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    
    # Adjust saturation channel
    frame_hsv[:, :, 1] *= saturation_value
    
    # Clamp saturation to valid range
    frame_hsv[:, :, 1] = np.clip(frame_hsv[:, :, 1], 0, 255)
    
    # Convert back to BGR
    frame_saturated = cv2.cvtColor(frame_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    
    return frame_saturated


def apply_s_curve(frame: np.ndarray, strength: float) -> np.ndarray:
    """Apply S-curve adjustment for contrast enhancement."""
    if strength == 0:
        return frame.copy()
    
    # Convert to float
    frame_float = frame.astype(np.float32) / 255.0
    
    # Apply S-curve
    frame_s_curve = frame_float + strength * (frame_float - frame_float**2)
    
    # Clamp and convert back
    frame_s_curve = np.clip(frame_s_curve, 0, 1.0) * 255
    
    return frame_s_curve.astype(np.uint8)


def fix_vignette(frame: np.ndarray, strength: float = 0.3) -> np.ndarray:
    """Fix vignette (darkening at corners)."""
    if strength == 0:
        return frame.copy()
    
    # Create vignette mask
    h, w = frame.shape[:2]
    center_x, center_y = w // 2, h // 2
    
    # Create distance map from center
    y, x = np.ogrid[:h, :w]
    distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    
    # Normalize distance
    max_distance = np.sqrt(center_x**2 + center_y**2)
    distance = distance / max_distance
    
    # Create vignette correction (inverse of darkening)
    vignette_correction = 1.0 + strength * distance**2
    
    # Apply correction
    frame_float = frame.astype(np.float32)
    frame_corrected = frame_float * vignette_correction[..., np.newaxis]
    
    # Clamp to valid range
    frame_corrected = np.clip(frame_corrected, 0, 255)
    
    return frame_corrected.astype(np.uint8)


def process_frame_color_tone(frame: np.ndarray, config: dict) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Process a single frame for color and tone adjustment."""
    if not config.get("enabled", True):
        return frame.copy(), {}
    
    processed_frame = frame.copy()
    metrics = {}
    
    # White balance
    if config.get("white_balance", True):
        method = config.get("white_balance_method", "simple")
        gains = config.get("white_balance_gains", None)
        processed_frame = apply_white_balance(processed_frame, method, gains)
        metrics["white_balance_applied"] = True
        metrics["white_balance_method"] = method
    
    # Exposure
    exposure_value = config.get("exposure", 0.0)
    if exposure_value != 0:
        processed_frame = apply_exposure(processed_frame, exposure_value)
        metrics["exposure_applied"] = True
        metrics["exposure_value"] = exposure_value
    
    # Contrast
    contrast_value = config.get("contrast", 1.0)
    if contrast_value != 1.0:
        processed_frame = apply_contrast(processed_frame, contrast_value)
        metrics["contrast_applied"] = True
        metrics["contrast_value"] = contrast_value
    
    # Saturation
    saturation_value = config.get("saturation", 1.0)
    if saturation_value != 1.0:
        processed_frame = apply_saturation(processed_frame, saturation_value)
        metrics["saturation_applied"] = True
        metrics["saturation_value"] = saturation_value
    
    # S-curve
    s_curve_strength = config.get("s_curve_strength", 0.0)
    if s_curve_strength > 0:
        processed_frame = apply_s_curve(processed_frame, s_curve_strength)
        metrics["s_curve_applied"] = True
        metrics["s_curve_strength"] = s_curve_strength
    
    # Vignette fix
    if config.get("vignette_fix", False):
        vignette_strength = config.get("vignette_strength", 0.3)
        processed_frame = fix_vignette(processed_frame, vignette_strength)
        metrics["vignette_fix_applied"] = True
        metrics["vignette_strength"] = vignette_strength
    
    return processed_frame, metrics


def analyze_frame_colors(frame: np.ndarray) -> Dict[str, Any]:
    """Analyze frame colors for debugging and parameter tuning."""
    # Convert to different color spaces
    frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    frame_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    
    # BGR statistics
    bgr_stats = {}
    for i, channel in enumerate(['B', 'G', 'R']):
        bgr_stats[channel] = {
            "mean": float(np.mean(frame[:, :, i])),
            "std": float(np.std(frame[:, :, i])),
            "min": float(np.min(frame[:, :, i])),
            "max": float(np.max(frame[:, :, i])),
            "median": float(np.median(frame[:, :, i]))
        }
    
    # HSV statistics
    hsv_stats = {}
    for i, channel in enumerate(['H', 'S', 'V']):
        hsv_stats[channel] = {
            "mean": float(np.mean(frame_hsv[:, :, i])),
            "std": float(np.std(frame_hsv[:, :, i])),
            "min": float(np.min(frame_hsv[:, :, i])),
            "max": float(np.max(frame_hsv[:, :, i])),
            "median": float(np.median(frame_hsv[:, :, i]))
        }
    
    # LAB statistics
    lab_stats = {}
    for i, channel in enumerate(['L', 'A', 'B']):
        lab_stats[channel] = {
            "mean": float(np.mean(frame_lab[:, :, i])),
            "std": float(np.std(frame_lab[:, :, i])),
            "min": float(np.min(frame_lab[:, :, i])),
            "max": float(np.max(frame_lab[:, :, i])),
            "median": float(np.median(frame_lab[:, :, i]))
        }
    
    # Overall brightness
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    overall_brightness = {
        "mean": float(np.mean(gray)),
        "std": float(np.std(gray)),
        "percentile_25": float(np.percentile(gray, 25)),
        "percentile_50": float(np.percentile(gray, 50)),
        "percentile_75": float(np.percentile(gray, 75)),
        "percentile_95": float(np.percentile(gray, 95))
    }
    
    return {
        "bgr": bgr_stats,
        "hsv": hsv_stats,
        "lab": lab_stats,
        "overall_brightness": overall_brightness
    }
