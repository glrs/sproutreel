# Timelapse Xform (tlpx)

A comprehensive Python toolkit for plant timelapse image processing with interchangeable background isolation methods, stabilization, deflickering, and more.

## Features

- **Three Background Isolation Methods**:
  - **Plate Subtraction**: Uses reference background images for precise isolation
  - **Smart Threshold**: HSV-based analysis optimized for plant detection
  - **ML Cutout**: AI-powered background removal using rembg

- **Complete Processing Pipeline**:
  - Frame stabilization and alignment
  - Temporal deflickering with foreground awareness
  - Color and tone adjustment
  - Noise reduction and sharpening
  - Cropping and scaling
  - Video encoding with ffmpeg

- **Preset-Driven Workflow**: YAML configuration files for reproducible processing
- **CLI Interface**: Full command-line tool with rich progress reporting
- **Qt GUI**: Interactive tuning application for parameter adjustment
- **Performance Optimized**: NumPy/OpenCV-based processing with hooks for future acceleration

## Quick Start

### Installation

```bash
# Basic installation
pip install tlpx

# With UI support
pip install tlpx[ui]

# With ML background removal
pip install tlpx[ml]

# With file watching capabilities
pip install tlpx[watch]

# Headless CI / servers (no GUI libs from OpenCV)
pip install tlpx[headless]
```

macOS quick start: `brew install ffmpeg`

Linux (Ubuntu/Debian): `sudo apt-get install ffmpeg`

Note: Hardware encoding selection via preset encode.hardware: `auto|videotoolbox|v4l2m2m|software`.

### Basic Usage

```bash
# Process a folder of frames
tlpx process ./input_frames preset_smart.yml

# Create a preview
tlpx preview ./input_frames preset_smart.yml --every 10

# Build final video
tlpx build ./processed_frames preset_smart.yml --output final.mp4

# Create background plate
tlpx make-plate ./bg_frames ./background_plate.jpg

# Open tuning UI
tlpx tune sample.jpg --preset preset.yml
```

## Architecture

The processing pipeline follows this order:

```
Input → Stabilize → Deflicker → Background → Color/Tone → Denoise → Sharpen → Crop/Scale → Encode
```

### Background Methods

1. **Plate Subtraction** (`bg_plate.py`)
   - Builds background plate from multiple frames
   - Aligns frames using ECC algorithm
   - Creates masks using channel differences

2. **Smart Threshold** (`bg_smart.py`)
   - HSV-based analysis with green plant protection
   - Morphological cleanup
   - Configurable thresholds

3. **ML Cutout** (`bg_ml.py`)
   - Wraps rembg library
   - Fallback to subprocess if import fails
   - Returns masks or RGBA images

### Core Modules

- **`stabilize.py`**: Frame alignment with reference management
- **`deflicker.py`**: Temporal consistency with foreground awareness
- **`color_tone.py`**: White balance, exposure, contrast, saturation
- **`denoise.py`**: Bilateral, NLM, Gaussian, and wavelet filtering
- **`sharpen.py`**: Unsharp mask, Laplacian, and adaptive sharpening
- **`crop_scale.py`**: Resizing with aspect preservation and padding
- **`encode.py`**: Video encoding using ffmpeg

## Preset Configuration

Presets are YAML files that control all processing parameters:

```yaml
name: "Smart Threshold Preset"
description: "Optimized for plant isolation"

background:
  method: "smart"
  smart_hsv_low_v: 0.3
  smart_hsv_low_s: 0.2
  smart_green_margin: 0.15

color_tone:
  enabled: true
  exposure: 0.0
  contrast: 1.1
  saturation: 1.2

denoise:
  enabled: true
  method: "bilateral"
  strength: 0.4
```

### Preset Types

- **`default`**: General purpose processing
- **`plate`**: Background plate subtraction
- **`smart`**: HSV-based thresholding
- **`ml`**: Machine learning cutout

## CLI Commands

### `tlpx process`
Process a folder of frames using a preset.

```bash
tlpx process ./input_frames preset.yml --output ./processed
```

### `tlpx preview`
Create a preview with sampled frames.

```bash
tlpx preview ./input_frames preset.yml --every 10 --max-frames 50
```

### `tlpx build`
Build final video from processed frames.

```bash
tlpx build ./processed_frames preset.yml --output final.mp4
```

### `tlpx make-plate`
Build background plate from frames.

```bash
tlpx make-plate ./bg_frames ./plate.jpg --method median
```

### `tlpx tune`
Open tuning UI for single image.

```bash
tlpx tune sample.jpg --preset preset.yml
```

### `tlpx info`
Show preset information.

```bash
tlpx info preset.yml
```

### `tlpx create-preset`
Create new preset.

```bash
tlpx create-preset --type smart --name "My Preset" preset.yml
```

## GUI Application

The Qt-based tuning application provides:

- **Split View**: Original vs. processed image comparison
- **Zoom & Pan**: Interactive image navigation
- **Real-time Processing**: Live parameter adjustment
- **Preset Management**: Load, edit, and save configurations

## Development

## Manifest-aware batch (MVP-0)

- Input: a folder of images plus a newline-delimited JSON manifest (JSONL), one object per frame, e.g.
  {"file":"timelapse-2025-09-20T23-53-59-817Z.jpg","ts":"2025-09-20T23:53:59.817Z","kind":"timelapse","temp":27.2,"rh":63}
- Deterministic ordering: if a manifest is present, order by ts (UTC) with filename tiebreak; otherwise fall back to file mtime, then EXIF capture time, then numeric filename sort.
- Idempotent and resumable: `tlpx process` writes processed/ with atomic writes (*.tmp → rename) and skips frames that are already processed.
- Observability: writes metrics.csv (index,file,ts,kind,temp,rh,mask_coverage,notes) and manifest.txt (ordered list of output files) into the output directory.
- Encoder integration: `tlpx build` prefers manifest.txt ordering when present; output is MP4 yuv420p with +faststart.

Quick start:

```bash
# Process with a preset (creates processed/, metrics.csv, manifest.txt)
tlpx process ./examples/packing preset.yml --output ./examples/packing/processed

# Build video preferring processed/ and manifest ordering
tlpx build ./examples/packing preset.yml --use-processed --output ./examples/packing/out.mp4
```

Notes:
- Missing manifest entries and extra files are detected; processing continues and warnings are recorded.
- If images with manual_ prefix are present, they are included by default for CLI; the UI may prompt in a future iteration.
- Timezones: ts values ending in Z are parsed as UTC without local-time conversion.

### Setup

```bash
# Clone repository
git clone https://github.com/glrs/sproutreel.git
cd timelapse-xform

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -e ".[dev,ui,ml]"
```

### Testing

```bash
# Run tests
pytest

# With coverage
pytest --cov=tlpx

# Linting
ruff check .
black --check .
mypy tlpx/
```

### Building

```bash
# Build package
python -m build

# Install from build
pip install dist/*.whl
```

## Dependencies

### Runtime
- `opencv-python` ≥ 4.8.0: Computer vision operations
- `numpy` ≥ 1.24.0: Numerical computing
- `pillow` ≥ 10.0.0: Image I/O
- `pyyaml` ≥ 6.0: Configuration files
- `typer[all]` ≥ 0.9.0: CLI framework
- `rich` ≥ 13.0.0: Terminal output
- `pydantic` ≥ 2.0.0: Data validation
- `tqdm` ≥ 4.65.0: Progress bars

### Optional
- `[watch]`: `watchdog` for file monitoring
- `[ml]`: `rembg` for AI background removal
- `[ui]`: `PySide6` for GUI application

### Development
- `pytest`: Testing framework
- `ruff`: Fast Python linter
- `black`: Code formatter
- `mypy`: Type checking

## Performance
- Hardware encoders are auto-detected when available (macOS: h264_videotoolbox, Linux: h264_v4l2m2m). Falling back to libx264 when not available.


- **Hot Paths**: Optimized with NumPy/OpenCV
- **Memory Efficient**: Streaming frame processing
- **Parallel Ready**: Hooks for future multiprocessing
- **GPU Ready**: OpenCV GPU acceleration support

## Limitations

- **ffmpeg Required**: Video encoding depends on system ffmpeg
- **Memory Usage**: Large sequences may require significant RAM
- **Processing Time**: ML background removal is computationally intensive
- **Platform Support**: UI requires PySide6 compatibility

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Run the test suite
6. Submit a pull request

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- OpenCV community for computer vision tools
- rembg developers for AI background removal
- PySide6 team for Qt bindings
- NumPy and SciPy communities for scientific computing

## Roadmap

- [ ] GPU acceleration for processing modules
- [ ] Batch processing with progress persistence
- [ ] Advanced stabilization algorithms
- [ ] More background isolation methods
- [ ] Web-based interface
- [ ] Plugin system for custom processing steps
