"""Main processing pipeline for timelapse images."""

import csv
import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)

from . import (
    bg_ml,
    bg_plate,
    bg_smart,
    color_tone,
    crop_scale,
    deflicker,
    denoise,
    encode,
    io,
    sharpen,
    stabilize,
)
from .presets import ProcessingPreset
from . import manifest as manifest_mod


class ProcessingPipeline:
    """Main processing pipeline for timelapse sequences."""

    def __init__(self, preset: ProcessingPreset):
        self.preset = preset
        self.ref_manager = stabilize.RefManager(reset_threshold=preset.stabilize.reset_threshold)
        self.deflicker_processor = deflicker.DeflickerProcessor(
            window_size=preset.deflicker.smoothing_window, percentile=preset.deflicker.percentile
        )
        self.metrics_history: list[dict[str, Any]] = []
        
        # Load background plate if needed
        self.plate_image = None
        if self.preset.background.method == "plate" and self.preset.background.plate_path:
            try:
                self.plate_image = io.load_image(self.preset.background.plate_path)
                logger.info(f"Loaded background plate from {self.preset.background.plate_path}")
            except Exception as e:
                logger.error(f"Failed to load background plate: {e}")

    def process_frame(
        self, frame: np.ndarray, frame_index: int, mask: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Process a single frame through the entire pipeline."""
        start_time = time.time()
        original_frame = frame.copy()
        current_frame = frame.copy()
        frame_metrics = {
            "frame_index": frame_index,
            "processing_time": 0.0,
            "original_dimensions": frame.shape[:2][::-1],  # (width, height)
            "final_dimensions": frame.shape[:2][::-1],
        }

        # Step 1: Stabilization
        if self.preset.stabilize.enabled:
            current_frame, warp_matrix = stabilize.stabilize_frame(
                current_frame, self.ref_manager, self.preset.stabilize.dict()
            )
            stab_metrics = stabilize.compute_stabilization_metrics(
                original_frame, current_frame, warp_matrix
            )
            frame_metrics["stabilization"] = stab_metrics

        # Step 2: Deflickering
        if self.preset.deflicker.enabled:
            # Use the persistent processor, not the module function
            current_frame, deflicker_metrics = self.deflicker_processor.process_frame(
                current_frame, self.preset.deflicker.dict(), mask
            )
            frame_metrics["deflicker"] = deflicker_metrics

        # Step 3: Background isolation
        mask = None
        if self.preset.background.method == "plate":
            if self.plate_image is not None:
                current_frame, mask = bg_plate.process_frame_with_plate(
                    current_frame, self.plate_image, self.preset.background.dict()
                )
                frame_metrics["background_method"] = "plate"
                frame_metrics["mask_created"] = True
                frame_metrics["mask_area"] = int(np.sum(mask > 0)) if mask is not None else 0
        elif self.preset.background.method == "smart":
            current_frame, mask = bg_smart.process_frame_smart(
                current_frame, self.preset.background.dict()
            )
            frame_metrics["background_method"] = "smart"
            frame_metrics["mask_created"] = True
            frame_metrics["mask_area"] = int(np.sum(mask > 0)) if mask is not None else 0
        elif self.preset.background.method == "ml":
            current_frame, mask = bg_ml.process_frame_ml(
                current_frame, self.preset.background.dict()
            )
            frame_metrics["background_method"] = "ml"
            frame_metrics["mask_created"] = True
            frame_metrics["mask_area"] = int(np.sum(mask > 0)) if mask is not None else 0

        # Step 4: Color and tone adjustment
        if self.preset.color_tone.enabled:
            current_frame, color_metrics = color_tone.process_frame_color_tone(
                current_frame, self.preset.color_tone.dict()
            )
            frame_metrics["color_tone"] = color_metrics

        # Step 5: Denoising
        if self.preset.denoise.enabled:
            current_frame, denoise_metrics = denoise.process_frame_denoise(
                current_frame, self.preset.denoise.dict()
            )
            frame_metrics["denoise"] = denoise_metrics

        # Step 6: Sharpening
        if self.preset.sharpen.enabled:
            current_frame, sharpen_metrics = sharpen.process_frame_sharpen(
                current_frame, self.preset.sharpen.dict()
            )
            frame_metrics["sharpen"] = sharpen_metrics

        # Step 7: Cropping and scaling
        if self.preset.crop_scale.enabled:
            current_frame, crop_scale_metrics = crop_scale.process_frame_crop_scale(
                current_frame, self.preset.crop_scale.dict()
            )
            frame_metrics["crop_scale"] = crop_scale_metrics
            frame_metrics["final_dimensions"] = crop_scale_metrics["final_dimensions"]

        # Step 8: Encoding (deferred, just for metrics)
        if self.preset.encode.enabled:
            _, encode_metrics = encode.process_frame_encode(
                current_frame, self.preset.encode.dict()
            )
            frame_metrics["encode"] = encode_metrics

        # Compute total processing time
        frame_metrics["processing_time"] = time.time() - start_time

        # Store metrics
        self.metrics_history.append(frame_metrics)

        return current_frame, mask, frame_metrics

    def process_sequence(
        self, input_dir: Path, output_dir: Path, save_masks: bool = True, save_metrics: bool = True
    ) -> bool:
        """Process entire sequence of frames deterministically and resumably.

        Behavior:
        - Order using manifest.jsonl if present, else fall back to mtime/exif/numeric.
        - Write outputs to processed/ with atomic writes and 1:1 basename mapping.
        - Skip frames that already have processed output (idempotent and restartable).
        - Emit manifest.txt (ordered list of output files) and metrics CSV/JSON.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        load = manifest_mod.load_and_order(input_dir)
        frames = load.frames
        if not frames:
            logger.warning(f"No frame files found in {input_dir}")
            return False

        # Decide inclusion of manual_ prefix images: for CLI we include them by default
        # The UI can later prompt; we record a note if present.
        include_manual = True

        # Emit warnings/summary fields
        if load.missing:
            logger.warning(f"Warning: {len(load.missing)} manifest-referenced files missing (skipped)")
        if load.had_invalid_lines:
            logger.warning(f"Warning: {load.had_invalid_lines} invalid JSONL lines in manifest")
        if load.had_duplicate_ts:
            logger.warning("Warning: duplicate timestamps detected; tie-broken by filename")
        extras_count = len(load.extras)
        if extras_count:
            logger.info(f"Info: {extras_count} files not referenced by manifest present")

        # Filter out manual_ if user chooses not to include; default True here
        if not include_manual:
            frames = [fr for fr in frames if not fr.file.startswith("manual_")]

        logger.info(f"Processing {len(frames)} frames...")

        # Prepare manifest list writer and metrics rows
        manifest_lines: list[str] = []
        batch_metrics: list[dict[str, object]] = []
        processed_count = 0
        skipped_count = 0
        
        # Incremental metrics headers
        metrics_csv_path = output_dir / "metrics.csv"
        metrics_headers = ["index", "file", "ts", "kind", "temp", "rh", "mask_coverage", "notes"]
        
        # Initialize CSV if new
        if not metrics_csv_path.exists():
             with open(metrics_csv_path, "w", newline="", encoding="utf-8") as f:
                 writer = csv.DictWriter(f, fieldnames=metrics_headers)
                 writer.writeheader()

        # Process each frame in order
        for i, fr in enumerate(tqdm(frames, desc="Processing frames")):
            try:
                # Determine output basename mapping to original name with .png extension
                stem = Path(fr.file).stem
                out_name = f"{stem}.png"
                out_path = output_dir / out_name

                # Skip if already exists (resume behavior)
                if out_path.exists():
                    manifest_lines.append(out_name)
                    # record minimal metric for skipped
                    skipped_count += 1
                    batch_metrics.append(
                        {
                            "index": i,
                            "file": fr.file,
                            "ts": fr.ts.isoformat() if fr.ts else None,
                            "kind": fr.meta.get("kind"),
                            "temp": fr.meta.get("temp"),
                            "rh": fr.meta.get("rh"),
                            "mask_coverage": None,
                            "notes": (
                                ",".join(fr.notes + ["skipped-existing"])
                                if fr.notes
                                else "skipped-existing"
                            ),
                        }
                    )
                    
                    # Also write skipped frame metric
                    skipped_metric = batch_metrics[-1]
                    try:
                        with open(metrics_csv_path, "a", newline="", encoding="utf-8") as f:
                             writer = csv.DictWriter(f, fieldnames=metrics_headers)
                             writer.writerow(skipped_metric)
                    except Exception:
                        pass
                    
                    continue

                # Load frame lazily
                try:
                    frame = io.load_image(fr.path)
                except Exception as e:
                    logger.error(f"Failed to load image {fr.path}: {e}")
                    raise

                # Process frame with full pipeline
                processed_frame, mask, metrics = self.process_frame(frame, i)

                # Atomic write: write to tmp then replace
                # Keep extension last so encoders/writers detect format
                tmp_path = out_path.with_name(f"{out_path.stem}.tmp{out_path.suffix}")
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except Exception:
                        pass
                io.save_image(tmp_path, processed_frame)
                tmp_path.replace(out_path)

                # Save mask if available and requested
                if (
                    save_masks
                    and mask is not None
                    and "mask_created" in metrics
                    and metrics["mask_created"]
                ):
                    mask_name = f"{stem}_mask.png"
                    mask_path = output_dir / mask_name
                    io.save_image(mask_path, mask)

                manifest_lines.append(out_name)
                processed_count += 1

                # Append metrics row for observability (requested CSV columns)
                mask_cov = None
                if mask is not None:
                    mask_cov = float((mask > 0).sum()) / float(mask.size)
                
                metric_row = {
                        "index": i,
                        "file": fr.file,
                        "ts": fr.ts.isoformat() if fr.ts else None,
                        "kind": fr.meta.get("kind"),
                        "temp": fr.meta.get("temp"),
                        "rh": fr.meta.get("rh"),
                        "mask_coverage": mask_cov,
                        "notes": ",".join(fr.notes) if fr.notes else "",
                    }
                batch_metrics.append(metric_row)
                
                # Incremental CSV write
                try:
                    with open(metrics_csv_path, "a", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=metrics_headers)
                        writer.writerow(metric_row)
                except Exception as e:
                    logger.warning(f"Warning: Failed to write metrics row: {e}")

            except Exception as e:
                logger.error(f"Failed to process frame {i} ({fr.file}): {e}", exc_info=True)
                self.metrics_history.append(
                    {
                        "frame_index": i,
                        "file": fr.file,
                        "ts": fr.ts.isoformat() if fr.ts else None,
                        "kind": fr.meta.get("kind"),
                        "temp": fr.meta.get("temp"),
                        "rh": fr.meta.get("rh"),
                        "mask_coverage": None,
                        "notes": f"error:{e}",
                    }
                )
                continue

        # Emit manifest list for encoder
        (output_dir / "manifest.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

        # Save metrics if requested
        if save_metrics:
            self.save_metrics(output_dir)

        # Summary log
        logger.info(
            f"Sequence processing completed. Output saved to {output_dir}. "
            f"used_manifest={load.used_manifest} missing={len(load.missing)} extras={extras_count}"
        )
        return True

    def save_metrics(self, output_dir: Path) -> None:
        """Save processing metrics to CSV and JSON."""
        if not self.metrics_history:
            return

        # Convert numpy types to Python native types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj

        # Convert metrics to JSON-serializable format
        json_metrics = convert_numpy_types(self.metrics_history)

        # Save as CSV
        csv_path = output_dir / "processing_metrics.csv"
        with open(csv_path, "w", newline="") as csvfile:
            if self.metrics_history:
                # Collect superset of all keys from all records to avoid ValueError
                all_keys = set()
                for m in self.metrics_history:
                    all_keys.update(m.keys())
                # Sort for consistent order, keeping 'frame_index' or 'index' first if possible
                fieldnames = sorted(list(all_keys))
                if "frame_index" in fieldnames:
                    fieldnames.remove("frame_index")
                    fieldnames.insert(0, "frame_index")
                elif "index" in fieldnames:
                    fieldnames.remove("index")
                    fieldnames.insert(0, "index")
                    
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.metrics_history)

        # Save as JSON
        json_path = output_dir / "processing_metrics.json"
        try:
            with open(json_path, "w") as jsonfile:
                json.dump(json_metrics, jsonfile, indent=2)
        except Exception as e:
            print(f"Failed to save JSON metrics: {e}")
            try:
                iterable_types = [type(item) for item in json_metrics]  # type: ignore[arg-type]
                print(f"Problematic data types: {iterable_types}")
            except Exception:
                print("Problematic data types: <uninspectable>")
            # Try to save a simplified version
            simplified_metrics = []
            try:
                iterator = iter(json_metrics)  # type: ignore[arg-type]
            except Exception:
                iterator = iter([])
            for metric in iterator:
                simplified = {}
                if isinstance(metric, dict):
                    items_iter = metric.items()
                else:
                    items_iter = []
                for key, value in items_iter:
                    try:
                        json.dumps({key: value})  # Test if this key-value pair is serializable
                        simplified[key] = value
                    except Exception:
                        print(f"Non-serializable key: {key}, value type: {type(value)}")
                        if isinstance(value, np.ndarray):
                            simplified[key] = f"numpy_array_{value.shape}_{value.dtype}"
                        else:
                            simplified[key] = str(value)
                simplified_metrics.append(simplified)

            with open(json_path, "w") as jsonfile:
                json.dump(simplified_metrics, jsonfile, indent=2)

        print(f"Metrics saved to {csv_path} and {json_path}")

    def create_preview(
        self, input_dir: Path, output_dir: Path, frame_interval: int = 10, max_frames: int = 50
    ) -> bool:
        """Create preview with sampled frames."""
        output_dir.mkdir(parents=True, exist_ok=True)

        # Get frame files
        frame_files = list(io.get_image_files(input_dir))
        if not frame_files:
            print(f"No frame files found in {input_dir}")
            return False

        # Sample frames
        sampled_files = frame_files[::frame_interval][:max_frames]
        print(f"Creating preview with {len(sampled_files)} frames...")

        # Process sampled frames
        for i, frame_file in enumerate(tqdm(sampled_files, desc="Creating preview")):
            try:
                frame = io.load_image(frame_file)
                processed_frame, _, _ = self.process_frame(frame, i)

                output_filename = f"preview_{i:06d}.png"
                output_path = output_dir / output_filename
                io.save_image(output_path, processed_frame)

            except Exception as e:
                print(f"Failed to process preview frame {i}: {e}")
                continue

        print(f"Preview created in {output_dir}")
        return True

    def build_video(self, input_dir: Path, output_path: Path, use_processed: bool = True) -> bool:
        """Build final video from frames, preferring manifest ordering if present.

        If use_processed is True, looks for input_dir/processed/ first, else uses input_dir.
        Uses manifest.txt if present; otherwise the encoder falls back to directory listing.
        """
        frames_dir = input_dir
        if use_processed:
            candidate = input_dir / "processed"
            if candidate.exists():
                frames_dir = candidate

        print(f"Building video from {frames_dir}...")

        # Encode video (encoder will prefer manifest.txt if present)
        success = encode.encode_video_ffmpeg(
            frames_dir, output_path, self.preset.encode.model_dump()
        )

        if success:
            print(f"Video built successfully: {output_path}")
        else:
            print("Failed to build video")

        return success


def process_folder(
    input_dir: Path,
    output_dir: Path,
    preset_path: Path,
    save_masks: bool = True,
    save_metrics: bool = True,
) -> bool:
    """Process a folder of frames using a preset."""
    try:
        # Load preset
        preset = ProcessingPreset.load(preset_path)
        logger.info(f"Loaded preset: {preset.name}")

        # Create pipeline
        pipeline = ProcessingPipeline(preset)

        # Process sequence
        success = pipeline.process_sequence(input_dir, output_dir, save_masks, save_metrics)

        return success

    except Exception as e:
        logger.error(f"Processing failed: {e}", exc_info=True)
        return False


def create_preview(
    input_dir: Path,
    output_dir: Path,
    preset_path: Path,
    frame_interval: int = 10,
    max_frames: int = 50,
) -> bool:
    """Create a preview using a preset."""
    try:
        # Load preset
        preset = ProcessingPreset.load(preset_path)
        logger.info(f"Loaded preset: {preset.name}")

        # Create pipeline
        pipeline = ProcessingPipeline(preset)

        # Create preview
        success = pipeline.create_preview(input_dir, output_dir, frame_interval, max_frames)

        return success

    except Exception as e:
        print(f"Preview creation failed: {e}")
        return False


def build_video(
    input_dir: Path, output_path: Path, preset_path: Path, use_processed: bool = True
) -> bool:
    """Build video from frames using a preset."""
    try:
        # Load preset
        preset = ProcessingPreset.load(preset_path)
        logger.info(f"Loaded preset: {preset.name}")

        # Create pipeline
        pipeline = ProcessingPipeline(preset)

        # Build video
        success = pipeline.build_video(input_dir, output_path, use_processed)

        return success

    except Exception as e:
        print(f"Video building failed: {e}")
        return False


def get_pipeline_info(preset_path: Path) -> dict[str, Any]:
    """Get information about a processing pipeline."""
    try:
        preset = ProcessingPreset.load(preset_path)

        info = {
            "preset_name": preset.name,
            "preset_description": preset.description,
            "modules": {
                "stabilize": {
                    "enabled": preset.stabilize.enabled,
                    "method": preset.stabilize.method,
                },
                "deflicker": {
                    "enabled": preset.deflicker.enabled,
                    "method": preset.deflicker.method,
                },
                "background": {"method": preset.background.method},
                "color_tone": {"enabled": preset.color_tone.enabled},
                "denoise": {"enabled": preset.denoise.enabled, "method": preset.denoise.method},
                "sharpen": {"enabled": preset.sharpen.enabled, "method": preset.sharpen.method},
                "crop_scale": {"enabled": preset.crop_scale.enabled},
                "encode": {"enabled": preset.encode.enabled, "codec": preset.encode.codec},
            },
        }

        return info

    except Exception as e:
        return {"error": str(e)}
