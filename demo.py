#!/usr/bin/env python3
"""Demo script for Timelapse Xform."""

import numpy as np
from pathlib import Path
import tempfile
import shutil

from tlpx.presets import ProcessingPreset
from tlpx.pipeline import ProcessingPipeline
from tlpx import bg_smart, color_tone


def create_demo_image(width: int = 200, height: int = 200) -> np.ndarray:
    """Create a demo image with a green plant on a brown background."""
    # Create background (brown soil)
    image = np.full((height, width, 3), [139, 69, 19], dtype=np.uint8)  # Brown
    
    # Add some green plants
    # Plant 1: Circle
    center_x, center_y = width // 3, height // 2
    radius = 30
    y, x = np.ogrid[:height, :width]
    plant1_mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
    image[plant1_mask] = [34, 139, 34]  # Forest green
    
    # Plant 2: Rectangle
    x1, y1 = width * 2 // 3 - 25, height // 2 - 40
    x2, y2 = width * 2 // 3 + 25, height // 2 + 40
    image[y1:y2, x1:x2] = [50, 205, 50]  # Lime green
    
    # Add some noise
    noise = np.random.randint(-20, 20, image.shape, dtype=np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    return image


def demo_basic_processing():
    """Demonstrate basic image processing."""
    print("Creating demo image...")
    demo_image = create_demo_image()
    
    print("Creating smart threshold preset...")
    preset = ProcessingPreset.create_smart_threshold()
    
    print("Processing image with smart background isolation...")
    processed_image, mask = bg_smart.process_frame_smart(
        demo_image, preset.background.model_dump()
    )
    
    print("Applying color and tone adjustments...")
    final_image, _ = color_tone.process_frame_color_tone(
        processed_image, preset.color_tone.model_dump()
    )
    
    print("Processing completed!")
    print(f"Original image shape: {demo_image.shape}")
    print(f"Processed image shape: {final_image.shape}")
    
    return demo_image, final_image


def demo_pipeline():
    """Demonstrate the full processing pipeline."""
    print("\n" + "="*50)
    print("DEMONSTRATING FULL PROCESSING PIPELINE")
    print("="*50)
    
    # Create demo image
    demo_image = create_demo_image()
    
    # Create preset
    preset = ProcessingPreset.create_smart_threshold()
    
    # Create pipeline
    pipeline = ProcessingPipeline(preset)
    
    # Process single frame
    print("Processing frame through pipeline...")
    processed_image, metrics = pipeline.process_frame(demo_image, 0)
    
    print("Pipeline processing completed!")
    print(f"Metrics keys: {list(metrics.keys())}")
    print(f"Processing time: {metrics.get('processing_time', 'N/A')} seconds")
    
    return processed_image, metrics


def demo_preset_management():
    """Demonstrate preset creation and management."""
    print("\n" + "="*50)
    print("DEMONSTRATING PRESET MANAGEMENT")
    print("="*50)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        # Create different preset types
        presets = {
            "default": ProcessingPreset.create_default(),
            "smart": ProcessingPreset.create_smart_threshold(),
            "plate": ProcessingPreset.create_plate_subtraction(),
            "ml": ProcessingPreset.create_ml_cutout()
        }
        
        # Save presets
        for name, preset in presets.items():
            preset.name = f"Demo {name.title()} Preset"
            preset.description = f"Demo preset for {name} method"
            
            preset_file = temp_path / f"demo_{name}.yml"
            preset.save(preset_file)
            print(f"Saved {name} preset to {preset_file}")
        
        # Load and verify presets
        for name in presets.keys():
            preset_file = temp_path / f"demo_{name}.yml"
            loaded_preset = ProcessingPreset.load(preset_file)
            print(f"Loaded {name} preset: {loaded_preset.name}")
            assert loaded_preset.name == f"Demo {name.title()} Preset"


def main():
    """Run the demo."""
    print("Timelapse Xform Demo")
    print("=" * 50)
    
    try:
        # Basic processing demo
        demo_basic_processing()
        
        # Pipeline demo
        demo_pipeline()
        
        # Preset management demo
        demo_preset_management()
        
        print("\n" + "="*50)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("="*50)
        print("\nThe project is working correctly!")
        print("You can now:")
        print("1. Use the CLI: tlpx --help")
        print("2. Create presets: tlpx create-preset --type smart my_preset.yml")
        print("3. Process images: tlpx process ./frames preset.yml")
        print("4. Open tuning UI: tlpx tune image.jpg preset.yml")
        
    except Exception as e:
        print(f"\nDemo failed with error: {e}")
        print("Please check that all dependencies are installed correctly.")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
