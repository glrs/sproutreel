#!/usr/bin/env python3
"""Create a sample frame for testing the timelapse pipeline."""

import numpy as np
import cv2
from pathlib import Path

def create_sample_frame():
    """Create a synthetic plant timelapse frame for testing."""
    # Create a 640x480 image
    height, width = 480, 640
    
    # Create background (dark soil-like)
    frame = np.full((height, width, 3), [40, 30, 20], dtype=np.uint8)
    
    # Add some texture to the background
    noise = np.random.randint(-10, 10, (height, width, 3), dtype=np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Add a green plant in the center
    center_x, center_y = width // 2, height // 2
    
    # Plant stem (vertical green line)
    cv2.line(frame, (center_x, center_y + 50), (center_x, center_y - 50), (0, 120, 0), 8)
    
    # Plant leaves (green circles)
    cv2.circle(frame, (center_x - 30, center_y - 30), 25, (0, 150, 0), -1)
    cv2.circle(frame, (center_x + 30, center_y - 20), 20, (0, 140, 0), -1)
    cv2.circle(frame, (center_x - 20, center_y + 20), 18, (0, 130, 0), -1)
    
    # Add some variation to the plant
    for i in range(5):
        x = center_x + np.random.randint(-40, 40)
        y = center_y + np.random.randint(-60, 60)
        radius = np.random.randint(8, 15)
        color = (0, np.random.randint(100, 160), 0)
        cv2.circle(frame, (x, y), radius, color, -1)
    
    # Add some lighting variation (simulate timelapse conditions)
    # Create a vignette effect
    y_coords, x_coords = np.ogrid[:height, :width]
    center_y_coord, center_x_coord = height // 2, width // 2
    dist_from_center = np.sqrt((x_coords - center_x_coord)**2 + (y_coords - center_y_coord)**2)
    max_dist = np.sqrt(center_x_coord**2 + center_y_coord**2)
    vignette = 1 - 0.3 * (dist_from_center / max_dist)
    vignette = np.clip(vignette, 0.7, 1.0)
    
    # Apply vignette to each channel
    for c in range(3):
        frame[:, :, c] = (frame[:, :, c].astype(np.float32) * vignette).astype(np.uint8)
    
    # Add some noise to simulate camera noise
    noise = np.random.randint(-5, 5, (height, width, 3), dtype=np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    return frame

def main():
    """Create and save the sample frame."""
    # Create examples directory if it doesn't exist
    examples_dir = Path("examples")
    examples_dir.mkdir(exist_ok=True)
    
    # Create sample frame
    frame = create_sample_frame()
    
    # Save the frame
    output_path = examples_dir / "sample_frame.jpg"
    cv2.imwrite(str(output_path), frame)
    
    print(f"Created sample frame: {output_path}")
    print(f"Frame shape: {frame.shape}")
    print(f"Frame dtype: {frame.dtype}")
    
    # Also create a few more frames for testing sequence processing
    for i in range(1, 4):
        # Add slight variations to simulate timelapse
        frame_var = frame.copy()
        
        # Slight color/brightness variations
        frame_var = cv2.convertScaleAbs(frame_var, alpha=0.9 + i * 0.05, beta=i * 2)
        
        # Slight position shift
        if i > 1:
            M = np.float32([[1, 0, i * 2], [0, 1, i * 1]])
            frame_var = cv2.warpAffine(frame_var, M, (frame_var.shape[1], frame_var.shape[0]))
        
        output_path = examples_dir / f"sample_frame_{i:03d}.jpg"
        cv2.imwrite(str(output_path), frame_var)
        print(f"Created frame {i}: {output_path}")

if __name__ == "__main__":
    main()
