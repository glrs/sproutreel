"""Frame deflickering and temporal consistency."""

import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict, Any
from collections import deque


class DeflickerProcessor:
    """Processes frames to reduce flickering."""
    
    def __init__(self, window_size: int = 5, percentile: float = 95.0):
        self.window_size = window_size
        self.percentile = percentile
        self.brightness_history = deque(maxlen=window_size)
        self.target_brightness = None
        self.smoothing_factor = 0.1
    
    def compute_frame_brightness(self, frame: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
        """Compute frame brightness, optionally using a mask."""
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        if mask is not None:
            # Use mask to compute brightness only on foreground
            masked_gray = gray[mask > 0]
            if len(masked_gray) == 0:
                # Fallback to whole frame if mask is empty
                masked_gray = gray.flatten()
        else:
            masked_gray = gray.flatten()
        
        # Compute percentile brightness
        brightness = np.percentile(masked_gray, self.percentile)
        return float(brightness)
    
    def update_target_brightness(self, brightness: float) -> None:
        """Update target brightness with smoothing."""
        if self.target_brightness is None:
            self.target_brightness = brightness
        else:
            # Smooth target brightness
            self.target_brightness = (1 - self.smoothing_factor) * self.target_brightness + self.smoothing_factor * brightness
    
    def compute_gain(self, current_brightness: float) -> float:
        """Compute gain to match target brightness."""
        if self.target_brightness is None or self.target_brightness == 0:
            return 1.0
        
        gain = self.target_brightness / current_brightness
        
        # Clamp gain to reasonable range
        gain = np.clip(gain, 0.5, 2.0)
        
        return gain
    
    def apply_gain(self, frame: np.ndarray, gain: float) -> np.ndarray:
        """Apply gain to frame."""
        # Convert to float for processing
        frame_float = frame.astype(np.float32)
        
        # Apply gain
        frame_gained = frame_float * gain
        
        # Clamp to valid range
        frame_gained = np.clip(frame_gained, 0, 255)
        
        return frame_gained.astype(np.uint8)
    
    def process_frame(self, frame: np.ndarray, 
                     config: dict,
                     mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Process a single frame for deflickering."""
        if not config.get("enabled", True):
            return frame.copy(), {}
        
        # Compute current brightness
        current_brightness = self.compute_frame_brightness(frame, mask)
        
        # Add to history
        self.brightness_history.append(current_brightness)
        
        # Update target brightness
        self.update_target_brightness(current_brightness)
        
        # Compute gain
        gain = self.compute_gain(current_brightness)
        
        # Apply gain
        processed_frame = self.apply_gain(frame, gain)
        
        # Compute metrics
        metrics = {
            "current_brightness": current_brightness,
            "target_brightness": self.target_brightness,
            "gain": gain,
            "history_length": len(self.brightness_history)
        }
        
        return processed_frame, metrics


def deflicker_simple(frame: np.ndarray, 
                    reference_brightness: float,
                    method: str = "percentile") -> np.ndarray:
    """Simple deflickering without state management."""
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    
    # Compute current brightness
    if method == "percentile":
        current_brightness = np.percentile(gray, 95)
    elif method == "mean":
        current_brightness = np.mean(gray)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Compute gain
    if reference_brightness > 0:
        gain = reference_brightness / current_brightness
        gain = np.clip(gain, 0.5, 2.0)
    else:
        gain = 1.0
    
    # Apply gain
    frame_float = frame.astype(np.float32)
    frame_gained = frame_float * gain
    frame_gained = np.clip(frame_gained, 0, 255)
    
    return frame_gained.astype(np.uint8)


def deflicker_temporal_smoothing(frames: List[np.ndarray], 
                               window_size: int = 5,
                               method: str = "median") -> List[np.ndarray]:
    """Apply temporal smoothing to reduce flickering."""
    if len(frames) < window_size:
        return frames.copy()
    
    processed_frames = []
    
    for i in range(len(frames)):
        # Get window of frames
        start_idx = max(0, i - window_size // 2)
        end_idx = min(len(frames), i + window_size // 2 + 1)
        window_frames = frames[start_idx:end_idx]
        
        if method == "median":
            # Stack frames and compute median
            frame_stack = np.stack(window_frames)
            processed = np.median(frame_stack, axis=0).astype(np.uint8)
        elif method == "mean":
            # Stack frames and compute mean
            frame_stack = np.stack(window_frames)
            processed = np.mean(frame_stack, axis=0).astype(np.uint8)
        elif method == "gaussian":
            # Apply Gaussian smoothing in time
            weights = np.exp(-0.5 * ((np.arange(len(window_frames)) - len(window_frames)//2) / (len(window_frames)/4))**2)
            weights = weights / np.sum(weights)
            
            processed = np.zeros_like(frames[i], dtype=np.float32)
            for j, (frame, weight) in enumerate(zip(window_frames, weights)):
                processed += frame.astype(np.float32) * weight
            
            processed = np.clip(processed, 0, 255).astype(np.uint8)
        else:
            processed = frames[i].copy()
        
        processed_frames.append(processed)
    
    return processed_frames


def compute_flicker_metrics(frames: List[np.ndarray], 
                           mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Compute flicker metrics for a sequence of frames."""
    if not frames:
        return {}
    
    brightness_values = []
    
    for frame in frames:
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        if mask is not None:
            masked_gray = gray[mask > 0]
            if len(masked_gray) == 0:
                masked_gray = gray.flatten()
        else:
            masked_gray = gray.flatten()
        
        brightness = np.percentile(masked_gray, 95)
        brightness_values.append(brightness)
    
    brightness_values = np.array(brightness_values)
    
    # Compute flicker metrics
    mean_brightness = np.mean(brightness_values)
    std_brightness = np.std(brightness_values)
    cv_brightness = std_brightness / mean_brightness if mean_brightness > 0 else 0
    
    # Compute temporal differences
    if len(brightness_values) > 1:
        temporal_diff = np.diff(brightness_values)
        max_temporal_diff = np.max(np.abs(temporal_diff))
        mean_temporal_diff = np.mean(np.abs(temporal_diff))
    else:
        temporal_diff = []
        max_temporal_diff = 0
        mean_temporal_diff = 0
    
    return {
        "mean_brightness": float(mean_brightness),
        "std_brightness": float(std_brightness),
        "cv_brightness": float(cv_brightness),
        "max_temporal_diff": float(max_temporal_diff),
        "mean_temporal_diff": float(mean_temporal_diff),
        "brightness_values": brightness_values.tolist(),
        "temporal_diff": temporal_diff.tolist()
    }


def process_frame_deflicker(frame: np.ndarray, 
                           config: dict,
                           mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Process a single frame for deflickering."""
    if not config.get("enabled", True):
        return frame.copy(), {}
    
    # Create processor
    processor = DeflickerProcessor(
        window_size=config.get("smoothing_window", 5),
        percentile=config.get("percentile", 95.0)
    )
    
    # Process frame
    processed_frame, metrics = processor.process_frame(
        frame, 
        config,
        mask if config.get("foreground_aware", True) else None
    )
    
    return processed_frame, metrics
