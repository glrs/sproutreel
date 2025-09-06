"""Frame stabilization and alignment."""

import cv2
import numpy as np
from typing import Optional, Tuple, Dict, Any
from . import io


class RefManager:
    """Manages reference frames for stabilization."""
    
    def __init__(self, reset_threshold: float = 0.1):
        self.reset_threshold = reset_threshold
        self.reference_frame: Optional[np.ndarray] = None
        self.reference_index: Optional[int] = None
        self.warp_history: list = []
    
    def set_reference(self, frame: np.ndarray, index: int) -> None:
        """Set a new reference frame."""
        self.reference_frame = frame.copy()
        self.reference_index = index
        self.warp_history.clear()
    
    def should_reset_reference(self, frame: np.ndarray) -> bool:
        """Check if reference frame should be reset."""
        if self.reference_frame is None:
            return True
        
        # Compute similarity between current frame and reference
        similarity = self._compute_similarity(frame, self.reference_frame)
        return similarity < self.reset_threshold
    
    def _compute_similarity(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """Compute similarity between two frames."""
        # Convert to grayscale for comparison
        if len(frame1.shape) == 3:
            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        else:
            gray1 = frame1
        
        if len(frame2.shape) == 3:
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        else:
            gray2 = frame2
        
        # Ensure same dimensions
        if gray1.shape != gray2.shape:
            gray2 = cv2.resize(gray2, (gray1.shape[1], gray1.shape[0]))
        
        # Compute structural similarity index (SSIM)
        try:
            from skimage.metrics import structural_similarity
            similarity = structural_similarity(gray1, gray2, data_range=255)
        except ImportError:
            # Fallback to mean squared error
            mse = np.mean((gray1.astype(np.float32) - gray2.astype(np.float32)) ** 2)
            similarity = 1.0 / (1.0 + mse / 10000.0)  # Normalize to 0-1
        
        return similarity
    
    def add_warp(self, warp_matrix: np.ndarray) -> None:
        """Add warp matrix to history."""
        self.warp_history.append(warp_matrix.copy())
        
        # Keep only recent history to avoid memory issues
        if len(self.warp_history) > 100:
            self.warp_history.pop(0)
    
    def get_smoothed_warp(self, window_size: int = 5) -> Optional[np.ndarray]:
        """Get smoothed warp matrix from recent history."""
        if not self.warp_history:
            return None
        
        if len(self.warp_history) < window_size:
            window_size = len(self.warp_history)
        
        # Get recent warps
        recent_warps = self.warp_history[-window_size:]
        
        # Average the warp matrices
        smoothed_warp = np.mean(recent_warps, axis=0)
        return smoothed_warp


def align_to_ref(frame: np.ndarray, 
                ref: np.ndarray, 
                model: str = "affine", 
                ecc_iters: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """Align frame to reference frame."""
    # Convert to grayscale for alignment
    if len(frame.shape) == 3:
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        frame_gray = frame.copy()
    
    if len(ref.shape) == 3:
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    else:
        ref_gray = ref.copy()
    
    # Ensure same dimensions
    if frame_gray.shape != ref_gray.shape:
        ref_gray = cv2.resize(ref_gray, (frame_gray.shape[1], frame_gray.shape[0]))
    
    if model == "affine":
        # Use ECC for affine transformation
        warp_matrix = _find_transform_ecc(frame_gray, ref_gray, ecc_iters)
        aligned = cv2.warpAffine(frame, warp_matrix, (ref_gray.shape[1], ref_gray.shape[0]))
        return aligned, warp_matrix
    
    elif model == "ecc":
        # Use ECC with more iterations
        warp_matrix = _find_transform_ecc(frame_gray, ref_gray, ecc_iters)
        aligned = cv2.warpAffine(frame, warp_matrix, (ref_gray.shape[1], ref_gray.shape[0]))
        return aligned, warp_matrix
    
    elif model == "homography":
        # Use feature matching for homography
        warp_matrix = _find_homography(frame_gray, ref_gray)
        if warp_matrix is not None:
            aligned = cv2.warpPerspective(frame, warp_matrix, (ref_gray.shape[1], ref_gray.shape[0]))
            return aligned, warp_matrix
        else:
            # Fallback to identity
            warp_matrix = np.eye(3, dtype=np.float32)
            return frame.copy(), warp_matrix
    
    else:
        raise ValueError(f"Unknown alignment model: {model}")


def _find_transform_ecc(frame_gray: np.ndarray, 
                       ref_gray: np.ndarray, 
                       max_iters: int) -> np.ndarray:
    """Find transformation matrix using ECC algorithm."""
    # Initialize transformation matrix
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    
    # Define termination criteria
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iters, 1e-8)
    
    try:
        # Find transformation
        _, warp_matrix = cv2.findTransformECC(ref_gray, frame_gray, warp_matrix, criteria)
    except cv2.error:
        # If ECC fails, return identity matrix
        warp_matrix = np.eye(2, 3, dtype=np.float32)
    
    return warp_matrix


def _find_homography(frame_gray: np.ndarray, ref_gray: np.ndarray) -> Optional[np.ndarray]:
    """Find homography matrix using feature matching."""
    # Detect keypoints and descriptors
    orb = cv2.ORB_create(nfeatures=1000)
    kp1, des1 = orb.detectAndCompute(frame_gray, None)
    kp2, des2 = orb.detectAndCompute(ref_gray, None)
    
    if des1 is None or des2 is None:
        return None
    
    # Match descriptors
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    
    if len(matches) < 4:
        return None
    
    # Sort matches by distance
    matches = sorted(matches, key=lambda x: x.distance)
    
    # Get matched keypoints
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches[:50]]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches[:50]]).reshape(-1, 1, 2)
    
    # Find homography
    try:
        homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        return homography
    except cv2.error:
        return None


def stabilize_frame(frame: np.ndarray, 
                  ref_manager: RefManager,
                  config: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Stabilize a single frame."""
    if not config.get("enabled", True):
        return frame.copy(), np.eye(2, 3, dtype=np.float32)
    
    # Check if we need a new reference frame
    if ref_manager.should_reset_reference(frame):
        ref_manager.set_reference(frame, 0)
        return frame.copy(), np.eye(2, 3, dtype=np.float32)
    
    # Align to reference
    method = config.get("method", "affine")
    ecc_iters = config.get("ecc_iterations", 50)
    
    aligned, warp_matrix = align_to_ref(
        frame, 
        ref_manager.reference_frame, 
        method, 
        ecc_iters
    )
    
    # Add to history
    ref_manager.add_warp(warp_matrix)
    
    # Apply smoothing if enabled
    if config.get("smoothing", False):
        smoothed_warp = ref_manager.get_smoothed_warp()
        if smoothed_warp is not None:
            aligned = cv2.warpAffine(frame, smoothed_warp, 
                                   (frame.shape[1], frame.shape[0]))
            warp_matrix = smoothed_warp
    
    return aligned, warp_matrix


def compute_stabilization_metrics(frame: np.ndarray, 
                                aligned: np.ndarray, 
                                warp_matrix: np.ndarray) -> Dict[str, Any]:
    """Compute metrics for stabilization quality."""
    # Compute motion magnitude
    motion_magnitude = np.sqrt(warp_matrix[0, 2]**2 + warp_matrix[1, 2]**2)
    
    # Compute rotation angle
    rotation_angle = np.arctan2(warp_matrix[1, 0], warp_matrix[0, 0])
    
    # Compute scale change
    scale_x = np.sqrt(warp_matrix[0, 0]**2 + warp_matrix[0, 1]**2)
    scale_y = np.sqrt(warp_matrix[1, 0]**2 + warp_matrix[1, 1]**2)
    scale_change = (scale_x + scale_y) / 2.0
    
    # Compute frame similarity
    if len(frame.shape) == 3:
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        frame_gray = frame
    
    if len(aligned.shape) == 3:
        aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    else:
        aligned_gray = aligned
    
    # Ensure same dimensions for comparison
    if frame_gray.shape != aligned_gray.shape:
        aligned_gray = cv2.resize(aligned_gray, (frame_gray.shape[1], frame_gray.shape[0]))
    
    # Compute similarity
    try:
        from skimage.metrics import structural_similarity
        similarity = structural_similarity(frame_gray, aligned_gray, data_range=255)
    except ImportError:
        # Fallback to correlation
        similarity = np.corrcoef(frame_gray.flatten(), aligned_gray.flatten())[0, 1]
        if np.isnan(similarity):
            similarity = 0.0
    
    return {
        "motion_magnitude": motion_magnitude,
        "rotation_angle": np.degrees(rotation_angle),
        "scale_change": scale_change,
        "similarity": similarity,
        "warp_matrix": warp_matrix.tolist()
    }
