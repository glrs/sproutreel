"""Image sharpening and edge enhancement."""

import cv2
import numpy as np
from typing import Tuple, Dict, Any


def sharpen_unsharp_mask(frame: np.ndarray, 
                        strength: float = 0.5,
                        radius: float = 1.0,
                        threshold: float = 0.0) -> np.ndarray:
    """Apply unsharp mask sharpening."""
    # Convert to float
    frame_float = frame.astype(np.float32)
    
    # Create Gaussian blur kernel
    kernel_size = int(2 * radius + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(frame_float, (kernel_size, kernel_size), radius)
    
    # Compute unsharp mask
    unsharp_mask = frame_float - blurred
    
    # Apply threshold
    if threshold > 0:
        unsharp_mask = np.where(np.abs(unsharp_mask) > threshold, unsharp_mask, 0)
    
    # Apply sharpening
    sharpened = frame_float + strength * unsharp_mask
    
    # Clamp to valid range
    sharpened = np.clip(sharpened, 0, 255)
    
    return sharpened.astype(np.uint8)


def sharpen_laplacian(frame: np.ndarray, 
                     strength: float = 0.5,
                     kernel_size: int = 3) -> np.ndarray:
    """Apply Laplacian sharpening."""
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # Convert to float
    frame_float = frame.astype(np.float32)
    
    # Apply Laplacian filter
    laplacian = cv2.Laplacian(frame_float, cv2.CV_32F, ksize=kernel_size)
    
    # Apply sharpening
    sharpened = frame_float - strength * laplacian
    
    # Clamp to valid range
    sharpened = np.clip(sharpened, 0, 255)
    
    return sharpened.astype(np.uint8)


def sharpen_high_pass(frame: np.ndarray, 
                     strength: float = 0.5,
                     kernel_size: int = 5) -> np.ndarray:
    """Apply high-pass filter sharpening."""
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # Convert to float
    frame_float = frame.astype(np.float32)
    
    # Create high-pass kernel
    kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
    kernel[kernel_size//2, kernel_size//2] = 1.0
    
    # Apply high-pass filter
    high_pass = cv2.filter2D(frame_float, -1, kernel)
    
    # Apply sharpening
    sharpened = frame_float + strength * high_pass
    
    # Clamp to valid range
    sharpened = np.clip(sharpened, 0, 255)
    
    return sharpened.astype(np.uint8)


def sharpen_adaptive(frame: np.ndarray, 
                    strength: float = 0.5,
                    radius: float = 1.0) -> np.ndarray:
    """Apply adaptive sharpening based on local contrast."""
    # Convert to grayscale for contrast analysis
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    
    # Compute local contrast
    kernel_size = int(2 * radius + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # Local mean
    local_mean = cv2.GaussianBlur(gray.astype(np.float32), (kernel_size, kernel_size), radius)
    
    # Local contrast
    local_contrast = np.abs(gray.astype(np.float32) - local_mean)
    
    # Normalize contrast to 0-1
    max_contrast = np.max(local_contrast)
    if max_contrast > 0:
        local_contrast = local_contrast / max_contrast
    
    # Apply adaptive sharpening
    frame_float = frame.astype(np.float32)
    sharpened = frame_float.copy()
    
    for channel in range(frame_float.shape[2]):
        # Create unsharp mask for this channel
        blurred = cv2.GaussianBlur(frame_float[:, :, channel], (kernel_size, kernel_size), radius)
        unsharp_mask = frame_float[:, :, channel] - blurred
        
        # Apply adaptive strength based on local contrast
        adaptive_strength = strength * local_contrast
        sharpened[:, :, channel] = frame_float[:, :, channel] + adaptive_strength * unsharp_mask
    
    # Clamp to valid range
    sharpened = np.clip(sharpened, 0, 255)
    
    return sharpened.astype(np.uint8)


def process_frame_sharpen(frame: np.ndarray, config: dict) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Process a single frame for sharpening."""
    if not config.get("enabled", True):
        return frame.copy(), {}
    
    method = config.get("method", "unsharp_mask")
    strength = config.get("strength", 0.5)
    radius = config.get("radius", 1.0)
    threshold = config.get("threshold", 0.0)
    
    if method == "unsharp_mask":
        sharpened = sharpen_unsharp_mask(frame, strength, radius, threshold)
    elif method == "laplacian":
        kernel_size = int(3 + radius * 4)  # 3 to 7
        sharpened = sharpen_laplacian(frame, strength, kernel_size)
    elif method == "high_pass":
        kernel_size = int(3 + radius * 4)  # 3 to 7
        sharpened = sharpen_high_pass(frame, strength, kernel_size)
    elif method == "adaptive":
        sharpened = sharpen_adaptive(frame, strength, radius)
    else:
        raise ValueError(f"Unknown sharpening method: {method}")
    
    # Compute metrics
    metrics = {
        "method": method,
        "strength": strength,
        "radius": radius,
        "threshold": threshold,
        "sharpness_increase": _compute_sharpness_increase(frame, sharpened)
    }
    
    return sharpened, metrics


def _compute_sharpness_increase(original: np.ndarray, sharpened: np.ndarray) -> float:
    """Compute sharpness increase metric."""
    # Convert to grayscale for comparison
    if len(original.shape) == 3:
        orig_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    else:
        orig_gray = original
    
    if len(sharpened.shape) == 3:
        sharpened_gray = cv2.cvtColor(sharpened, cv2.COLOR_BGR2GRAY)
    else:
        sharpened_gray = sharpened
    
    # Compute high-frequency content (sharpness indicator)
    kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
    orig_high_freq = cv2.filter2D(orig_gray, -1, kernel)
    sharpened_high_freq = cv2.filter2D(sharpened_gray, -1, kernel)
    
    # Compute sharpness increase
    orig_sharpness = np.std(orig_high_freq)
    sharpened_sharpness = np.std(sharpened_high_freq)
    
    if orig_sharpness > 0:
        sharpness_increase = (sharpened_sharpness - orig_sharpness) / orig_sharpness
        return float(np.clip(sharpness_increase, 0, 2))  # Cap at 200% increase
    else:
        return 0.0


def analyze_frame_sharpness(frame: np.ndarray) -> Dict[str, Any]:
    """Analyze frame sharpness characteristics."""
    # Convert to grayscale
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    
    # Compute high-frequency content
    kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
    high_freq = cv2.filter2D(gray, -1, kernel)
    
    # Compute sharpness statistics
    sharpness_stats = {
        "std": float(np.std(high_freq)),
        "mean": float(np.mean(high_freq)),
        "max": float(np.max(high_freq)),
        "min": float(np.min(high_freq)),
        "median": float(np.median(high_freq))
    }
    
    # Compute edge density
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    
    sharpness_stats["edge_density"] = float(edge_density)
    
    # Estimate sharpness level
    sharpness_level = "low"
    if sharpness_stats["std"] > 15:
        sharpness_level = "high"
    elif sharpness_stats["std"] > 8:
        sharpness_level = "medium"
    
    sharpness_stats["estimated_level"] = sharpness_level
    
    return sharpness_stats
