"""Image denoising and noise reduction."""

import cv2
import numpy as np
from typing import Tuple, Dict, Any


def denoise_bilateral(frame: np.ndarray, 
                     spatial_window: int = 9,
                     color_window: int = 75) -> np.ndarray:
    """Apply bilateral filtering for edge-preserving denoising."""
    # Ensure spatial window is odd
    if spatial_window % 2 == 0:
        spatial_window += 1
    
    # Apply bilateral filter
    denoised = cv2.bilateralFilter(frame, spatial_window, color_window, color_window)
    
    return denoised


def denoise_nlm(frame: np.ndarray, 
                h: float = 10.0,
                template_window: int = 7,
                search_window: int = 21) -> np.ndarray:
    """Apply non-local means denoising."""
    # Ensure windows are odd
    if template_window % 2 == 0:
        template_window += 1
    if search_window % 2 == 0:
        search_window += 1
    
    # Apply non-local means
    denoised = cv2.fastNlMeansDenoisingColored(
        frame, 
        None, 
        h, 
        h, 
        template_window, 
        search_window
    )
    
    return denoised


def denoise_gaussian(frame: np.ndarray, 
                    kernel_size: int = 5,
                    sigma: float = 1.0) -> np.ndarray:
    """Apply Gaussian filtering for denoising."""
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # Apply Gaussian filter
    denoised = cv2.GaussianBlur(frame, (kernel_size, kernel_size), sigma)
    
    return denoised


def denoise_median(frame: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply median filtering for denoising."""
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # Apply median filter
    denoised = cv2.medianBlur(frame, kernel_size)
    
    return denoised


def denoise_wavelet(frame: np.ndarray, 
                   wavelet: str = "db1",
                   level: int = 1,
                   threshold: float = 0.1) -> np.ndarray:
    """Apply wavelet-based denoising."""
    try:
        import pywt
        
        # Convert to float
        frame_float = frame.astype(np.float32) / 255.0
        
        # Apply wavelet transform to each channel
        denoised_channels = []
        for channel in range(frame_float.shape[2]):
            # Wavelet decomposition
            coeffs = pywt.wavedec2(frame_float[:, :, channel], wavelet, level=level)
            
            # Apply thresholding to detail coefficients
            for i in range(1, len(coeffs)):
                coeffs[i] = tuple(pywt.threshold(c, threshold, mode='soft') for c in coeffs[i])
            
            # Wavelet reconstruction
            denoised_channel = pywt.waverec2(coeffs, wavelet)
            
            # Ensure same dimensions
            if denoised_channel.shape != frame_float.shape[:2]:
                denoised_channel = cv2.resize(denoised_channel, 
                                            (frame_float.shape[1], frame_float.shape[0]))
            
            denoised_channels.append(denoised_channel)
        
        # Stack channels and convert back
        denoised = np.stack(denoised_channels, axis=2)
        denoised = np.clip(denoised, 0, 1.0) * 255
        
        return denoised.astype(np.uint8)
        
    except ImportError:
        # Fallback to Gaussian if pywt not available
        print("pywt not available, falling back to Gaussian denoising")
        return denoise_gaussian(frame, 5, 1.0)


def process_frame_denoise(frame: np.ndarray, config: dict) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Process a single frame for denoising."""
    if not config.get("enabled", True):
        return frame.copy(), {}
    
    method = config.get("method", "bilateral")
    strength = config.get("strength", 0.5)
    
    # Adjust parameters based on strength
    if method == "bilateral":
        spatial_window = int(3 + strength * 16)  # 3 to 19
        color_window = int(25 + strength * 150)  # 25 to 175
        
        denoised = denoise_bilateral(frame, spatial_window, color_window)
        
    elif method == "nlm":
        h = 5.0 + strength * 15.0  # 5 to 20
        template_window = 7
        search_window = 21
        
        denoised = denoise_nlm(frame, h, template_window, search_window)
        
    elif method == "gaussian":
        kernel_size = int(3 + strength * 18)  # 3 to 21
        sigma = 0.5 + strength * 2.5  # 0.5 to 3.0
        
        denoised = denoise_gaussian(frame, kernel_size, sigma)
        
    elif method == "median":
        kernel_size = int(3 + strength * 18)  # 3 to 21
        
        denoised = denoise_median(frame, kernel_size)
        
    elif method == "wavelet":
        threshold = 0.05 + strength * 0.15  # 0.05 to 0.2
        
        denoised = denoise_wavelet(frame, threshold=threshold)
        
    else:
        raise ValueError(f"Unknown denoising method: {method}")
    
    # Compute metrics
    metrics = {
        "method": method,
        "strength": strength,
        "noise_reduction": _compute_noise_reduction(frame, denoised)
    }
    
    return denoised, metrics


def _compute_noise_reduction(original: np.ndarray, denoised: np.ndarray) -> float:
    """Compute noise reduction metric."""
    # Convert to grayscale for comparison
    if len(original.shape) == 3:
        orig_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    else:
        orig_gray = original
    
    if len(denoised.shape) == 3:
        denoised_gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    else:
        denoised_gray = denoised
    
    # Compute high-frequency content (noise indicator)
    kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
    orig_high_freq = cv2.filter2D(orig_gray, -1, kernel)
    denoised_high_freq = cv2.filter2D(denoised_gray, -1, kernel)
    
    # Compute noise reduction
    orig_noise = np.std(orig_high_freq)
    denoised_noise = np.std(denoised_high_freq)
    
    if orig_noise > 0:
        noise_reduction = (orig_noise - denoised_noise) / orig_noise
        return float(np.clip(noise_reduction, 0, 1))
    else:
        return 0.0


def analyze_frame_noise(frame: np.ndarray) -> Dict[str, Any]:
    """Analyze frame noise characteristics."""
    # Convert to grayscale
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    
    # Compute high-frequency content
    kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
    high_freq = cv2.filter2D(gray, -1, kernel)
    
    # Compute noise statistics
    noise_stats = {
        "std": float(np.std(high_freq)),
        "mean": float(np.mean(high_freq)),
        "max": float(np.max(high_freq)),
        "min": float(np.min(high_freq)),
        "median": float(np.median(high_freq))
    }
    
    # Compute local variance as noise indicator
    kernel_var = np.ones((5, 5), np.float32) / 25
    local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel_var)
    local_var = cv2.filter2D((gray.astype(np.float32) - local_mean)**2, -1, kernel_var)
    
    noise_stats["local_variance_mean"] = float(np.mean(local_var))
    noise_stats["local_variance_std"] = float(np.std(local_var))
    
    # Estimate noise level
    noise_level = "low"
    if noise_stats["std"] > 20:
        noise_level = "high"
    elif noise_stats["std"] > 10:
        noise_level = "medium"
    
    noise_stats["estimated_level"] = noise_level
    
    return noise_stats
