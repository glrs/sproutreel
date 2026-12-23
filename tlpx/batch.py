"""Batch processing orchestration: manifest-aware deterministic pipeline.

Exposes functions used by CLI and UI to process a folder in a resumable manner,
writing processed/ outputs, manifest.txt, and metrics.csv/json.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .pipeline import ProcessingPipeline
from .presets import ProcessingPreset


def process(
    input_dir: Path,
    preset_path: Path,
    output_dir: Optional[Path] = None,
    save_masks: bool = True,
    save_metrics: bool = True,
) -> bool:
    if output_dir is None:
        output_dir = input_dir / "processed"
    preset = ProcessingPreset.load(preset_path)
    pipe = ProcessingPipeline(preset)
    return pipe.process_sequence(input_dir, output_dir, save_masks, save_metrics)


def build(
    input_dir: Path,
    preset_path: Path,
    output_path: Optional[Path] = None,
    use_processed: bool = True,
) -> bool:
    if output_path is None:
        output_path = input_dir.with_suffix("") / f"{Path(input_dir).name}.mp4"
    preset = ProcessingPreset.load(preset_path)
    pipe = ProcessingPipeline(preset)
    return pipe.build_video(input_dir, output_path, use_processed)

