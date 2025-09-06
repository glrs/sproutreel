"""Plate subtraction background isolation."""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from . import io


def build_background_plate(frames_dir: Path, out: Path, method: str = "median") -> None:
    """Build a background plate from a directory of frames."""
    frames = list(io.load_frame_sequence(frames_dir))
    
    if not frames:
        raise ValueError(f"No frames found in {frames_dir}")
    
    # Get first frame to determine dimensions
    _, first_frame = frames[0]
    height, width = first_frame.shape[:2]
    
    if method == "median":
        # Stack all frames and compute median
        frame_stack = np.stack([frame for _, frame in frames])
        plate = np.median(frame_stack, axis=0).astype(np.uint8)
    elif method == "mean":
        # Stack all frames and compute mean
        frame_stack = np.stack([frame for _, frame in frames])
        plate = np.mean(frame_stack, axis=0).astype(np.uint8)
    elif method == "mode":
        # For mode, we need to work with individual channels
        plate = np.zeros_like(first_frame)
        for channel in range(first_frame.shape[2]):
            channel_stack = np.stack([frame[:, :, channel] for _, frame in frames])
            # Compute mode using histogram
            hist, bins = np.histogram(channel_stack.flatten(), bins=256, range=(0, 256))
            mode_bin = np.argmax(hist)
            plate[:, :, channel] = mode_bin
    else:
        raise ValueError(f"Unknown method: {method}")
    
    io.save_image(out, plate)


def find_transform_ecc(frame: np.ndarray, plate: np.ndarray, 
                      max_iters: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """Find transformation matrix using ECC algorithm."""
    # Convert to grayscale for ECC
    if len(frame.shape) == 3:
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        frame_gray = frame.copy()
    
    if len(plate.shape) == 3:
        plate_gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    else:
        plate_gray = plate.copy()
    
    # Initialize transformation matrix
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    
    # Define termination criteria
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iters, 1e-8)
    
    try:
        # Find transformation
        _, warp_matrix = cv2.findTransformECC(plate_gray, frame_gray, warp_matrix, criteria)
    except cv2.error:
        # If ECC fails, return identity matrix
        warp_matrix = np.eye(2, 3, dtype=np.float32)
    
    return warp_matrix


def align_to_plate(frame: np.ndarray, plate: np.ndarray, 
                   method: str = "affine") -> Tuple[np.ndarray, np.ndarray]:
    """Align frame to background plate."""
    if method == "affine":
        # Use ECC for affine transformation
        warp_matrix = find_transform_ecc(frame, plate)
        aligned = cv2.warpAffine(frame, warp_matrix, (plate.shape[1], plate.shape[0]))
        return aligned, warp_matrix
    elif method == "ecc":
        # Use ECC with more iterations
        warp_matrix = find_transform_ecc(frame, plate, max_iters=100)
        aligned = cv2.warpAffine(frame, warp_matrix, (plate.shape[1], plate.shape[0]))
        return aligned, warp_matrix
    else:
        raise ValueError(f"Unknown alignment method: {method}")


def mask_plate(frame_bgr: np.ndarray, plate_bgr: np.ndarray, 
               channel: str = "lab_l", thr: Optional[float] = 8) -> np.ndarray:
    """Create mask using plate subtraction."""
    # Ensure both images have same dimensions
    if frame_bgr.shape != plate_bgr.shape:
        plate_bgr = cv2.resize(plate_bgr, (frame_bgr.shape[1], frame_bgr.shape[0]))
    
    # Align frame to plate
    aligned_frame, _ = align_to_plate(frame_bgr, plate_bgr)
    
    # Convert to specified color space for comparison
    if channel == "lab_l":
        frame_lab = cv2.cvtColor(aligned_frame, cv2.COLOR_BGR2LAB)
        plate_lab = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2LAB)
        frame_ch = frame_lab[:, :, 0]  # L channel
        plate_ch = plate_lab[:, :, 0]
    elif channel == "hsv_v":
        frame_hsv = cv2.cvtColor(aligned_frame, cv2.COLOR_BGR2HSV)
        plate_hsv = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2HSV)
        frame_ch = frame_hsv[:, :, 2]  # V channel
        plate_ch = plate_hsv[:, :, 2]
    elif channel == "gray":
        frame_gray = cv2.cvtColor(aligned_frame, cv2.COLOR_BGR2GRAY)
        plate_gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
        frame_ch = frame_gray
        plate_ch = plate_gray
    else:
        raise ValueError(f"Unknown channel: {channel}")
    
    # Compute absolute difference
    diff = cv2.absdiff(frame_ch, plate_ch)
    
    if thr is None:
        # Use Otsu thresholding
        thr = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    
    # Create binary mask
    mask = (diff > thr).astype(np.uint8) * 255
    
    # Clean up mask with morphology
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    return mask


def process_frame_with_plate(frame: np.ndarray, plate_path: Path, 
                           config: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Process a single frame using plate subtraction."""
    # Load background plate
    plate = io.load_image(plate_path)
    
    # Create mask
    mask = mask_plate(
        frame, 
        plate, 
        channel=config.get("plate_channel", "lab_l"),
        thr=config.get("plate_threshold")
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
