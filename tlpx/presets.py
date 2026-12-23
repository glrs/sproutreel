"""Preset configuration models for timelapse processing."""

from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, validator


class StabilizeConfig(BaseModel):
    """Stabilization configuration."""
    
    enabled: bool = True
    method: Literal["affine", "ecc"] = "affine"
    ecc_iterations: int = Field(50, ge=1, le=1000)
    reset_threshold: float = Field(0.1, ge=0.01, le=1.0)
    reference_frame: Optional[int] = None


class DeflickerConfig(BaseModel):
    """Deflickering configuration."""
    
    enabled: bool = True
    method: Literal["percentile", "mean"] = "percentile"
    percentile: float = Field(95.0, ge=50.0, le=99.0)
    smoothing_window: int = Field(5, ge=1, le=21)
    foreground_aware: bool = True


class BackgroundConfig(BaseModel):
    """Background isolation configuration."""
    
    method: Literal["plate", "smart", "ml"] = "smart"
    
    # Plate method
    plate_path: Optional[Path] = None
    plate_channel: Literal["lab_l", "hsv_v", "gray"] = "lab_l"
    plate_threshold: Optional[float] = Field(None, ge=0.0, le=255.0)
    plate_alignment: bool = True
    
    # Smart method
    smart_hsv_low_v: float = Field(0.3, ge=0.0, le=1.0)
    smart_hsv_low_s: float = Field(0.2, ge=0.0, le=1.0)
    smart_green_margin: float = Field(0.1, ge=0.0, le=0.5)
    smart_morphology: bool = True
    smart_edge_pad: bool = False
    
    # ML method
    ml_confidence: float = Field(0.5, ge=0.0, le=1.0)
    ml_return_mask: bool = True


class ColorToneConfig(BaseModel):
    """Color and tone adjustment configuration."""
    
    enabled: bool = True
    white_balance: bool = True
    white_balance_method: Literal["simple", "gray_world"] = "simple"
    exposure: float = Field(0.0, ge=-2.0, le=2.0)
    contrast: float = Field(1.0, ge=0.1, le=3.0)
    saturation: float = Field(1.0, ge=0.0, le=3.0)
    vignette_fix: bool = False
    s_curve_strength: float = Field(0.0, ge=0.0, le=1.0)


class DenoiseConfig(BaseModel):
    """Denoising configuration."""
    
    enabled: bool = True
    method: Literal["bilateral", "nlm", "gaussian"] = "bilateral"
    strength: float = Field(0.5, ge=0.0, le=1.0)
    spatial_window: int = Field(9, ge=3, le=21)
    color_window: int = Field(75, ge=1, le=255)


class SharpenConfig(BaseModel):
    """Sharpening configuration."""
    
    enabled: bool = True
    method: Literal["unsharp_mask", "laplacian"] = "unsharp_mask"
    strength: float = Field(0.5, ge=0.0, le=2.0)
    radius: float = Field(1.0, ge=0.1, le=5.0)
    threshold: float = Field(0.0, ge=0.0, le=255.0)


class CropScaleConfig(BaseModel):
    """Cropping and scaling configuration."""
    
    enabled: bool = True
    crop_x: int = Field(0, ge=0)
    crop_y: int = Field(0, ge=0)
    crop_width: Optional[int] = Field(None, ge=1)
    crop_height: Optional[int] = Field(None, ge=1)
    scale_width: Optional[int] = Field(None, ge=1)
    scale_height: Optional[int] = Field(None, ge=1)
    maintain_aspect: bool = True
    interpolation: Literal["nearest", "bilinear", "bicubic", "lanczos"] = "lanczos"


class EncodeConfig(BaseModel):
    """Video encoding configuration."""

    enabled: bool = True
    codec: Literal["h264", "h265", "prores"] = "h264"
    crf: int = Field(23, ge=0, le=51)
    preset: Literal["fast", "medium", "slow"] = "medium"
    fps: float = Field(30.0, ge=1.0, le=120.0)
    output_path: Optional[Path] = None
    # Optional extras for hardware and scaling
    hardware: Literal["auto", "videotoolbox", "v4l2m2m", "software"] = "auto"
    bitrate: str = "6M"
    scale: Optional[tuple[int, int]] = None
    # Optional fast path pattern for frame sequences
    frame_pattern: str = "frame_%06d.png"


class ProcessingPreset(BaseModel):
    """Complete processing preset configuration."""
    
    name: str = "Default"
    description: str = "Default processing preset"
    version: int = 1
    
    stabilize: StabilizeConfig = StabilizeConfig()
    deflicker: DeflickerConfig = DeflickerConfig()
    background: BackgroundConfig = BackgroundConfig()
    color_tone: ColorToneConfig = ColorToneConfig()
    denoise: DenoiseConfig = DenoiseConfig()
    sharpen: SharpenConfig = SharpenConfig()
    crop_scale: CropScaleConfig = CropScaleConfig()
    encode: EncodeConfig = EncodeConfig()
    
    @validator("crop_width", "crop_height", "scale_width", "scale_height", check_fields=False)
    def validate_dimensions(cls, v, values):
        if v is not None and v <= 0:
            raise ValueError("Dimensions must be positive")
        return v
    
    @classmethod
    def load(cls, path: Path) -> "ProcessingPreset":
        """Load preset from YAML file."""
        import yaml
        
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)
    
    def save(self, path: Path) -> None:
        """Save preset to YAML file."""
        import yaml
        
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False, indent=2)
    
    @classmethod
    def create_default(cls) -> "ProcessingPreset":
        """Create a default preset with sensible values."""
        return cls()
    
    @classmethod
    def create_plate_subtraction(cls) -> "ProcessingPreset":
        """Create a preset optimized for plate subtraction."""
        preset = cls()
        preset.background.method = "plate"
        preset.background.plate_channel = "lab_l"
        preset.background.plate_threshold = 8.0
        preset.background.plate_alignment = True
        return preset
    
    @classmethod
    def create_smart_threshold(cls) -> "ProcessingPreset":
        """Create a preset optimized for smart thresholding."""
        preset = cls()
        preset.background.method = "smart"
        preset.background.smart_hsv_low_v = 0.3
        preset.background.smart_hsv_low_s = 0.2
        preset.background.smart_green_margin = 0.15
        preset.background.smart_morphology = True
        return preset
    
    @classmethod
    def create_ml_cutout(cls) -> "ProcessingPreset":
        """Create a preset optimized for ML-based cutout."""
        preset = cls()
        preset.background.method = "ml"
        preset.background.ml_confidence = 0.7
        preset.background.ml_return_mask = True
        return preset
