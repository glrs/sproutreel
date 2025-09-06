"""Basic import tests to verify the project structure."""

import pytest


def test_core_imports():
    """Test that core modules can be imported."""
    from tlpx import presets, io, pipeline
    from tlpx import stabilize, deflicker, bg_plate, bg_smart, bg_ml
    from tlpx import color_tone, denoise, sharpen, crop_scale, encode
    
    assert presets is not None
    assert io is not None
    assert pipeline is not None
    assert stabilize is not None
    assert deflicker is not None
    assert bg_plate is not None
    assert bg_smart is not None
    assert bg_ml is not None
    assert color_tone is not None
    assert denoise is not None
    assert sharpen is not None
    assert crop_scale is not None
    assert encode is not None


def test_preset_imports():
    """Test that preset classes can be imported and instantiated."""
    from tlpx.presets import ProcessingPreset, StabilizeConfig, BackgroundConfig
    
    # Test basic instantiation
    preset = ProcessingPreset()
    assert preset.name == "Default"
    assert preset.background.method == "smart"
    
    # Test config classes
    stab_config = StabilizeConfig()
    assert stab_config.enabled is True
    
    bg_config = BackgroundConfig()
    assert bg_config.method == "smart"


def test_io_imports():
    """Test that I/O functions can be imported."""
    from tlpx.io import load_image, save_image, get_image_files
    
    assert load_image is not None
    assert save_image is not None
    assert get_image_files is not None


def test_background_methods():
    """Test that background isolation methods can be imported."""
    from tlpx.bg_smart import mask_smart, process_frame_smart
    from tlpx.bg_plate import build_background_plate, mask_plate
    
    assert mask_smart is not None
    assert process_frame_smart is not None
    assert build_background_plate is not None
    assert mask_plate is not None


def test_processing_modules():
    """Test that processing modules can be imported."""
    from tlpx.stabilize import RefManager, align_to_ref
    from tlpx.deflicker import DeflickerProcessor, deflicker_simple
    from tlpx.color_tone import apply_white_balance, apply_exposure
    from tlpx.denoise import denoise_bilateral, denoise_gaussian
    from tlpx.sharpen import sharpen_unsharp_mask, sharpen_laplacian
    
    assert RefManager is not None
    assert align_to_ref is not None
    assert DeflickerProcessor is not None
    assert deflicker_simple is not None
    assert apply_white_balance is not None
    assert apply_exposure is not None
    assert denoise_bilateral is not None
    assert denoise_gaussian is not None
    assert sharpen_unsharp_mask is not None
    assert sharpen_laplacian is not None


def test_pipeline_imports():
    """Test that pipeline classes can be imported."""
    from tlpx.pipeline import ProcessingPipeline, process_folder
    
    assert ProcessingPipeline is not None
    assert process_folder is not None


if __name__ == "__main__":
    pytest.main([__file__])
