"""Main processing pipeline for timelapse images."""

import csv
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Generator, Tuple
from tqdm import tqdm
import time

from . import io
from . import stabilize
from . import deflicker
from . import bg_plate
from . import bg_smart
from . import bg_ml
from . import color_tone
from . import denoise
from . import sharpen
from . import crop_scale
from . import encode
from .presets import ProcessingPreset


class ProcessingPipeline:
    """Main processing pipeline for timelapse sequences."""
    
    def __init__(self, preset: ProcessingPreset):
        self.preset = preset
        self.ref_manager = stabilize.RefManager(
            reset_threshold=preset.stabilize.reset_threshold
        )
        self.deflicker_processor = deflicker.DeflickerProcessor(
            window_size=preset.deflicker.smoothing_window,
            percentile=preset.deflicker.percentile
        )
        self.metrics_history: List[Dict[str, Any]] = []
    
    def process_frame(self, frame: np.ndarray, 
                     frame_index: int,
                     mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Process a single frame through the entire pipeline."""
        start_time = time.time()
        original_frame = frame.copy()
        current_frame = frame.copy()
        frame_metrics = {
            "frame_index": frame_index,
            "processing_time": 0.0,
            "original_dimensions": frame.shape[:2][::-1],  # (width, height)
            "final_dimensions": frame.shape[:2][::-1]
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
            current_frame, deflicker_metrics = deflicker.process_frame_deflicker(
                current_frame, self.preset.deflicker.dict(), mask
            )
            frame_metrics["deflicker"] = deflicker_metrics
        
        # Step 3: Background isolation
        mask = None
        if self.preset.background.method == "plate":
            if self.preset.background.plate_path:
                current_frame, mask = bg_plate.process_frame_with_plate(
                    current_frame, self.preset.background.plate_path, 
                    self.preset.background.dict()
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
    
    def process_sequence(self, input_dir: Path, 
                        output_dir: Path,
                        save_masks: bool = True,
                        save_metrics: bool = True) -> bool:
        """Process entire sequence of frames."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get frame files
        frame_files = list(io.get_image_files(input_dir))
        if not frame_files:
            print(f"No frame files found in {input_dir}")
            return False
        
        print(f"Processing {len(frame_files)} frames...")
        
        # Process each frame
        processed_frames = []
        for i, frame_file in enumerate(tqdm(frame_files, desc="Processing frames")):
            try:
                # Load frame
                frame = io.load_image(frame_file)
                
                # Process frame
                processed_frame, mask, metrics = self.process_frame(frame, i)
                processed_frames.append(processed_frame)
                
                # Save processed frame
                output_filename = f"frame_{i:06d}.png"
                output_path = output_dir / output_filename
                io.save_image(output_path, processed_frame)
                
                # Save mask if available and requested
                if save_masks and mask is not None and "mask_created" in metrics and metrics["mask_created"]:
                    mask_filename = f"mask_{i:06d}.png"
                    mask_path = output_dir / mask_filename
                    io.save_image(mask_path, mask)
                
            except Exception as e:
                print(f"Failed to process frame {i} ({frame_file}): {e}")
                continue
        
        # Save metrics if requested
        if save_metrics:
            self.save_metrics(output_dir)
        
        print(f"Sequence processing completed. Output saved to {output_dir}")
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
        with open(csv_path, 'w', newline='') as csvfile:
            if self.metrics_history:
                fieldnames = self.metrics_history[0].keys()
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.metrics_history)
        
        # Save as JSON
        json_path = output_dir / "processing_metrics.json"
        try:
            with open(json_path, 'w') as jsonfile:
                json.dump(json_metrics, jsonfile, indent=2)
        except Exception as e:
            print(f"Failed to save JSON metrics: {e}")
            print(f"Problematic data types: {[type(item) for item in json_metrics]}")
            # Try to save a simplified version
            simplified_metrics = []
            for metric in json_metrics:
                simplified = {}
                for key, value in metric.items():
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
            
            with open(json_path, 'w') as jsonfile:
                json.dump(simplified_metrics, jsonfile, indent=2)
        
        print(f"Metrics saved to {csv_path} and {json_path}")
    
    def create_preview(self, input_dir: Path, 
                      output_dir: Path,
                      frame_interval: int = 10,
                      max_frames: int = 50) -> bool:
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
    
    def build_video(self, input_dir: Path, 
                   output_path: Path,
                   use_processed: bool = True) -> bool:
        """Build final video from processed frames."""
        if use_processed:
            # Use processed frames directory
            frames_dir = input_dir
        else:
            # Use original frames directory
            frames_dir = input_dir
        
        print(f"Building video from {frames_dir}...")
        
        # Encode video
        success = encode.encode_video_ffmpeg(
            frames_dir, output_path, self.preset.encode.model_dump()
        )
        
        if success:
            print(f"Video built successfully: {output_path}")
        else:
            print(f"Failed to build video")
        
        return success


def process_folder(input_dir: Path, 
                  output_dir: Path,
                  preset_path: Path,
                  save_masks: bool = True,
                  save_metrics: bool = True) -> bool:
    """Process a folder of frames using a preset."""
    try:
        # Load preset
        preset = ProcessingPreset.load(preset_path)
        print(f"Loaded preset: {preset.name}")
        
        # Create pipeline
        pipeline = ProcessingPipeline(preset)
        
        # Process sequence
        success = pipeline.process_sequence(
            input_dir, output_dir, save_masks, save_metrics
        )
        
        return success
        
    except Exception as e:
        print(f"Processing failed: {e}")
        return False


def create_preview(input_dir: Path, 
                  output_dir: Path,
                  preset_path: Path,
                  frame_interval: int = 10,
                  max_frames: int = 50) -> bool:
    """Create a preview using a preset."""
    try:
        # Load preset
        preset = ProcessingPreset.load(preset_path)
        print(f"Loaded preset: {preset.name}")
        
        # Create pipeline
        pipeline = ProcessingPipeline(preset)
        
        # Create preview
        success = pipeline.create_preview(
            input_dir, output_dir, frame_interval, max_frames
        )
        
        return success
        
    except Exception as e:
        print(f"Preview creation failed: {e}")
        return False


def build_video(input_dir: Path, 
               output_path: Path,
               preset_path: Path,
               use_processed: bool = True) -> bool:
    """Build video from frames using a preset."""
    try:
        # Load preset
        preset = ProcessingPreset.load(preset_path)
        print(f"Loaded preset: {preset.name}")
        
        # Create pipeline
        pipeline = ProcessingPipeline(preset)
        
        # Build video
        success = pipeline.build_video(input_dir, output_path, use_processed)
        
        return success
        
    except Exception as e:
        print(f"Video building failed: {e}")
        return False


def get_pipeline_info(preset_path: Path) -> Dict[str, Any]:
    """Get information about a processing pipeline."""
    try:
        preset = ProcessingPreset.load(preset_path)
        
        info = {
            "preset_name": preset.name,
            "preset_description": preset.description,
            "modules": {
                "stabilize": {
                    "enabled": preset.stabilize.enabled,
                    "method": preset.stabilize.method
                },
                "deflicker": {
                    "enabled": preset.deflicker.enabled,
                    "method": preset.deflicker.method
                },
                "background": {
                    "method": preset.background.method
                },
                "color_tone": {
                    "enabled": preset.color_tone.enabled
                },
                "denoise": {
                    "enabled": preset.denoise.enabled,
                    "method": preset.denoise.method
                },
                "sharpen": {
                    "enabled": preset.sharpen.enabled,
                    "method": preset.sharpen.method
                },
                "crop_scale": {
                    "enabled": preset.crop_scale.enabled
                },
                "encode": {
                    "enabled": preset.encode.enabled,
                    "codec": preset.encode.codec
                }
            }
        }
        
        return info
        
    except Exception as e:
        return {"error": str(e)}
