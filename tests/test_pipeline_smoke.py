"""Smoke tests for the main processing pipeline."""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import shutil

from tlpx.presets import ProcessingPreset
from tlpx.pipeline import ProcessingPipeline


def create_test_image(width: int = 100, height: int = 100) -> np.ndarray:
    """Create a simple test image."""
    # Create a green circle on a black background
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Center coordinates
    center_x, center_y = width // 2, height // 2
    radius = min(width, height) // 3
    
    # Create circle mask
    y, x = np.ogrid[:height, :width]
    mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
    
    # Set green color for circle
    image[mask] = [0, 255, 0]
    
    return image


def test_preset_creation():
    """Test that presets can be created."""
    preset = ProcessingPreset.create_default()
    assert preset.name == "Default"
    assert preset.background.method == "smart"
    
    preset = ProcessingPreset.create_smart_threshold()
    assert preset.background.method == "smart"
    assert preset.background.smart_hsv_low_v == 0.3
    
    preset = ProcessingPreset.create_plate_subtraction()
    assert preset.background.method == "plate"
    assert preset.background.plate_channel == "lab_l"


def test_pipeline_initialization():
    """Test that pipeline can be initialized."""
    preset = ProcessingPreset.create_smart_threshold()
    pipeline = ProcessingPipeline(preset)
    
    assert pipeline.preset == preset
    assert pipeline.ref_manager is not None
    assert pipeline.deflicker_processor is not None


def test_single_frame_processing():
    """Test processing a single frame."""
    preset = ProcessingPreset.create_smart_threshold()
    pipeline = ProcessingPipeline(preset)
    
    # Create test image
    test_image = create_test_image(50, 50)
    
    # Process frame
    processed_image, mask, metrics = pipeline.process_frame(test_image, 0)
    
    # Check that processing completed
    assert processed_image is not None
    assert processed_image.shape == test_image.shape
    assert "frame_index" in metrics
    assert metrics["frame_index"] == 0


def test_pipeline_with_disabled_modules():
    """Test pipeline with some modules disabled."""
    preset = ProcessingPreset.create_smart_threshold()
    preset.stabilize.enabled = False
    preset.deflicker.enabled = False
    preset.color_tone.enabled = False
    preset.denoise.enabled = False
    preset.sharpen.enabled = False
    preset.crop_scale.enabled = False
    
    pipeline = ProcessingPipeline(preset)
    
    # Create test image
    test_image = create_test_image(50, 50)
    
    # Process frame
    processed_image, mask, metrics = pipeline.process_frame(test_image, 0)
    
    # Check that processing completed
    assert processed_image is not None
    assert processed_image.shape == test_image.shape


def test_preset_save_load():
    """Test saving and loading presets."""
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        preset_file = temp_path / "test_preset.yml"
        
        # Create and save preset
        preset = ProcessingPreset.create_smart_threshold()
        preset.name = "Test Preset"
        preset.save(preset_file)
        
        # Load preset
        loaded_preset = ProcessingPreset.load(preset_file)
        
        # Check that values are preserved
        assert loaded_preset.name == "Test Preset"
        assert loaded_preset.background.method == "smart"
        assert loaded_preset.background.smart_hsv_low_v == 0.3


def test_pipeline_metrics():
    """Test that pipeline generates metrics."""
    preset = ProcessingPreset.create_smart_threshold()
    pipeline = ProcessingPipeline(preset)
    
    # Process multiple frames
    test_image = create_test_image(50, 50)
    
    for i in range(3):
        pipeline.process_frame(test_image, i)
    
    # Check metrics
    assert len(pipeline.metrics_history) == 3
    
    for i, metrics in enumerate(pipeline.metrics_history):
        assert metrics["frame_index"] == i
        assert "processing_time" in metrics
        assert "original_dimensions" in metrics


def test_pipeline_error_handling():
    """Test pipeline error handling."""
    preset = ProcessingPreset.create_smart_threshold()
    pipeline = ProcessingPipeline(preset)
    
    # Test with invalid image (None)
    with pytest.raises(Exception):
        pipeline.process_frame(None, 0)


if __name__ == "__main__":
    pytest.main([__file__])
