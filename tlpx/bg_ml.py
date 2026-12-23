"""ML-based background removal using rembg."""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Union
import subprocess
import sys


def _check_rembg_available() -> bool:
    """Check if rembg is available."""
    try:
        import rembg
        return True
    except ImportError:
        return False

    # Also check for onnxruntime as it is a common missing dependency for rembg
    try:
        import onnxruntime
    except ImportError:
        print("Warning: rembg detected but onnxruntime missing. 'pip install onnxruntime' probably needed.")
        return False
        
    return True


def _run_rembg_subprocess(input_path: Union[str, Path], 
                         output_path: Union[str, Path],
                         confidence: float = 0.5) -> bool:
    """Run rembg as a subprocess."""
    try:
        cmd = [
            sys.executable, "-m", "rembg", "i",
            str(input_path), str(output_path),
            "--alpha-matting",
            "--alpha-matting-foreground-threshold", "240",
            "--alpha-matting-background-threshold", "10",
            "--alpha-matting-erode-size", "10"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"rembg subprocess failed: {e}")
        if e.stderr:
            print(f"STDERR: {e.stderr}")
        return False
    except FileNotFoundError:
        print("rembg command not found. Please install rembg: pip install rembg")
        return False


def remove_background_rembg(frame: np.ndarray, 
                           confidence: float = 0.5,
                           return_mask: bool = True) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Remove background using rembg library."""
    if not _check_rembg_available():
        raise ImportError("rembg not available. Install with: pip install rembg")
    
    try:
        import rembg
        
        # Convert BGR to RGB for rembg
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Remove background
        result = rembg.remove(
            frame_rgb,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10
        )
        
        if return_mask:
            # Extract alpha channel as mask
            if result.shape[2] == 4:  # RGBA
                mask = result[:, :, 3]
            else:
                # If no alpha, create mask from RGB
                mask = np.any(result > 0, axis=2).astype(np.uint8) * 255
            
            # Convert result back to BGR
            result_bgr = cv2.cvtColor(result[:, :, :3], cv2.COLOR_RGB2BGR)
            
            return result_bgr, mask
        else:
            # Return RGBA result
            result_bgr = cv2.cvtColor(result[:, :, :3], cv2.COLOR_RGB2BGR)
            return result_bgr
    except Exception as e:
        print(f"rembg processing failed: {e}")
        # Fallback: return original frame with full mask
        if return_mask:
            mask = np.ones(frame.shape[:2], dtype=np.uint8) * 255
            return frame, mask
        else:
            return frame


def remove_background_subprocess(frame: np.ndarray,
                               confidence: float = 0.5,
                               return_mask: bool = True) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Remove background using rembg subprocess."""
    import tempfile
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir = Path(temp_dir)
        
        # Save input frame
        input_path = temp_dir / "input.png"
        cv2.imwrite(str(input_path), frame)
        
        # Output path
        output_path = temp_dir / "output.png"
        
        # Run rembg
        success = _run_rembg_subprocess(input_path, output_path, confidence)
        
        if success and output_path.exists():
            # Load result
            result = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
            
            if return_mask:
                if result.shape[2] == 4:  # RGBA
                    mask = result[:, :, 3]
                else:
                    # If no alpha, create mask from RGB
                    mask = np.any(result > 0, axis=2).astype(np.uint8) * 255
                
                # Convert to BGR
                result_bgr = cv2.cvtColor(result[:, :, :3], cv2.COLOR_RGB2BGR)
                return result_bgr, mask
            else:
                result_bgr = cv2.cvtColor(result[:, :, :3], cv2.COLOR_RGB2BGR)
                return result_bgr
        else:
            # Fallback: return original frame with full mask
            if return_mask:
                mask = np.ones(frame.shape[:2], dtype=np.uint8) * 255
                return frame, mask
            else:
                return frame


def process_frame_ml(frame: np.ndarray, config: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Process a single frame using ML background removal."""
    confidence = config.get("ml_confidence", 0.5)
    return_mask = config.get("ml_return_mask", True)
    
    # Try direct import first, fallback to subprocess
    try:
        if return_mask:
            result, mask = remove_background_rembg(frame, confidence, return_mask=True)
        else:
            result = remove_background_rembg(frame, confidence, return_mask=False)
            mask = np.ones(frame.shape[:2], dtype=np.uint8) * 255
    except ImportError:
        # Fallback to subprocess
        if return_mask:
            result, mask = remove_background_subprocess(frame, confidence, return_mask=True)
        else:
            result = remove_background_subprocess(frame, confidence, return_mask=False)
            mask = np.ones(frame.shape[:2], dtype=np.uint8) * 255
    
    return result, mask


def create_composite_with_black(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Create composite image with black background."""
    # Create black background
    black_bg = np.zeros_like(frame)
    
    # Apply mask
    composite = frame.copy()
    composite[mask == 0] = black_bg[mask == 0]
    
    return composite


def batch_process_ml(input_dir: Path, 
                    output_dir: Path, 
                    config: dict,
                    use_subprocess: bool = False) -> None:
    """Batch process multiple frames using ML background removal."""
    from . import io
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for i, frame in io.load_frame_sequence(input_dir):
        try:
            if use_subprocess:
                result, mask = remove_background_subprocess(frame, 
                                                         config.get("ml_confidence", 0.5),
                                                         config.get("ml_return_mask", True))
            else:
                result, mask = remove_background_rembg(frame, 
                                                     config.get("ml_confidence", 0.5),
                                                     config.get("ml_return_mask", True))
            
            # Save result
            output_path = output_dir / f"frame_{i:06d}.png"
            io.save_image(output_path, result)
            
            # Save mask if requested
            if config.get("ml_return_mask", True):
                mask_path = output_dir / f"mask_{i:06d}.png"
                cv2.imwrite(str(mask_path), mask)
                
        except Exception as e:
            print(f"Failed to process frame {i}: {e}")
            continue


def get_rembg_info() -> dict:
    """Get information about rembg availability and version."""
    info = {
        "available": False,
        "version": None,
        "method": None
    }
    
    # Check direct import
    try:
        import rembg
        info["available"] = True
        info["version"] = getattr(rembg, "__version__", "unknown")
        info["method"] = "direct"
    except ImportError:
        pass
    
    # Check subprocess
    if not info["available"]:
        try:
            result = subprocess.run([sys.executable, "-m", "rembg", "--version"], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                info["available"] = True
                info["version"] = result.stdout.strip()
                info["method"] = "subprocess"
        except Exception:
            pass
    
    return info
