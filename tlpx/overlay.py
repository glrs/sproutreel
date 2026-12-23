"""Overlay system for rendering widgets on frames."""

import csv
import logging
from abc import ABC, abstractmethod
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field, validator

from . import io

logger = logging.getLogger(__name__)


# --- Configuration Models ---

class WidgetConfig(BaseModel):
    """Base configuration for a widget."""
    type: str
    x: int = 0
    y: int = 0
    width: int = 200
    height: int = 100
    color: str = "#FFFFFF"
    font_size: int = 24
    opacity: float = Field(1.0, ge=0.0, le=1.0)
    enabled: bool = True
    
    # Extra dict for widget-specific props
    props: Dict[str, Any] = Field(default_factory=dict)


class OverlayConfig(BaseModel):
    """Configuration for the overlay system."""
    width: int = 1920
    height: int = 1080
    font_path: Optional[str] = None  # None = default
    widgets: List[WidgetConfig] = Field(default_factory=list)


# --- Widget Logic ---

class BaseWidget(ABC):
    """Abstract base class for widgets."""
    
    def __init__(self, config: WidgetConfig):
        self.config = config
    
    @abstractmethod
    def render(self, draw: ImageDraw.ImageDraw, data: Dict[str, Any], context: Dict[str, Any]):
        """Render the widget onto the PIL ImageDraw context."""
        pass


class TextWidget(BaseWidget):
    """Widget that renders text with data formatting."""
    
    def render(self, draw: ImageDraw.ImageDraw, data: Dict[str, Any], context: Dict[str, Any]):
        template = self.config.props.get("template", "Text")
        font = context.get("font")
        
        # Format text using data
        try:
            # Safe basic formatting
            # We assume data keys are available directly
            text = template.format(**data)
        except KeyError:
            # Fallback if key missing
            text = template
        except Exception as e:
            text = f"Error: {e}"
        
        # Position
        pos = (self.config.x, self.config.y)
        
        # Color (hex)
        fill = self.config.color
        
        # Draw text
        draw.text(pos, text, font=font, fill=fill)


class DayCounterWidget(BaseWidget):
    """Widget that calculates Day X from timestamp."""
    
    def render(self, draw: ImageDraw.ImageDraw, data: Dict[str, Any], context: Dict[str, Any]):
        start_ts_str = self.config.props.get("start_ts")
        current_ts_str = data.get("ts")
        
        if not start_ts_str or not current_ts_str:
            text = "Day --"
        else:
            try:
                # Basic ISO format parsing
                start_dt = datetime.fromisoformat(start_ts_str)
                curr_dt = datetime.fromisoformat(current_ts_str)
                delta = curr_dt - start_dt
                days = delta.days + 1 # Day 1 is start
                text = f"Day {days}"
            except Exception:
                text = "Day ??"
        
        template = self.config.props.get("template", "{text}")
        # Merge calculated text with row data for formatting
        fmt_data = data.copy()
        fmt_data["text"] = text
        try:
            text = template.format(**fmt_data)
        except KeyError:
            # Fallback if keys missing
            pass
        
        # Draw
        pos = (self.config.x, self.config.y)
        fill = self.config.color
        font = context.get("font")
        draw.text(pos, text, font=font, fill=fill)


class GaugeWidget(BaseWidget):
    """Simple linear or circular gauge."""
    
    def render(self, draw: ImageDraw.ImageDraw, data: Dict[str, Any], context: Dict[str, Any]):
        # Implementation of a simple bar gauge
        key = self.config.props.get("key", "temp")
        val = data.get(key)
        
        try:
            val = float(val)
        except (ValueError, TypeError):
            val = 0.0
            
        min_val = self.config.props.get("min", 0.0)
        max_val = self.config.props.get("max", 100.0)
        
        # Normalize 0..1
        norm = (val - min_val) / (max_val - min_val) if max_val > min_val else 0
        norm = max(0.0, min(1.0, norm))
        
        style = self.config.props.get("style", "linear")
        x, y = self.config.x, self.config.y
        w, h = self.config.width, self.config.height
        
        if style == "circular":
            # Draw circular gauge (arc)
            # Box for the arc must be square-ish, or we fit it
            diameter = min(w, h)
            # Center it
            cx, cy = x + w / 2, y + h / 2
            bbox = [cx - diameter/2, cy - diameter/2, cx + diameter/2, cy + diameter/2]
            
            start_angle = 135
            end_angle = 405
            extent = end_angle - start_angle
            
            # Background arc
            draw.arc(bbox, start=start_angle, end=end_angle, fill=self.config.color, width=4)
            
            # Value arc
            val_end = start_angle + (extent * norm)
            # Simulate thicker line by drawing multiple arcs or just one separate color if supported
            # PIL arc has separate start/end
            # Draw filled pie slice if we want filled, or just another arc?
            # Let's do a slightly thicker arc for value, or same width but different color/brightness
            # If color is hex, we can't easily darken it without parsing. 
            # We will just draw a second arc over it, but maybe slightly inset or same? 
            # Actually, standard way is background dim, foreground bright.
            # Since we only have one color in config, let's assume config is Foreground, and we dim it for BG?
            # Or just draw FG over BG.
            
            # Draw val arc
            if norm > 0:
                draw.arc(bbox, start=start_angle, end=val_end, fill=self.config.color, width=8)
                
            # Render value text in center
            label = f"{val:.1f}"
            font = context.get("font")
            # We need to center text. PIL defaults to top-left.
            # rudimentary centering:
            text_bbox = draw.textbbox((0, 0), label, font=font)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            draw.text((cx - text_w/2, cy - text_h/2), label, fill=self.config.color, font=font)
            
        else:
            # Linear Bar
            # Background
            draw.rectangle([x, y, x+w, y+h], outline=self.config.color, width=2)
            
            # Fill
            fill_w = int(w * norm)
            if fill_w > 0:
                draw.rectangle([x, y, x+fill_w, y+h], fill=self.config.color)
            
            # Label
            label = self.config.props.get("label", "")
            if label:
                font = context.get("font")
                draw.text((x, y - self.config.font_size - 5), label, fill=self.config.color, font=font)


# --- Engine ---

class OverlayEngine:
    """Engine to render overlays on frames."""
    
    def __init__(self, config: OverlayConfig):
        self.config = config
        self.widgets = self._init_widgets()
        self.font = self._load_font()
        
    def _init_widgets(self) -> List[BaseWidget]:
        widgets = []
        mapping = {
            "text": TextWidget,
            "day_counter": DayCounterWidget,
            "gauge": GaugeWidget
        }
        
        for wc in self.config.widgets:
            if not wc.enabled:
                continue
            cls = mapping.get(wc.type)
            if cls:
                widgets.append(cls(wc))
        return widgets
        
    def _load_font(self) -> ImageFont.ImageFont:
        # Load a default font
        # If config.font_path is set, try that
        # Fallback to default
        path = self.config.font_path
        size = 20 # Base size, ignored as widgets have own size? 
        # Actually widgets should have own font instance if sizes differ
        # For simplicity, we create one font per size, or cache
        return None # Managed in render_frame dynamically
        
    def get_font(self, size: int) -> ImageFont.ImageFont:
        # Simple cache could be added
        if self.config.font_path:
             try:
                 return ImageFont.truetype(self.config.font_path, size)
             except IOError:
                 pass
        try:
            return ImageFont.truetype("arial.ttf", size)
        except IOError:
             return ImageFont.load_default()

    def render_frame(self, frame: np.ndarray, data: Dict[str, Any]) -> np.ndarray:
        """Apply overlay to a CV2 BGR frame."""
        # Convert BGR to RGB PIL
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil, "RGBA")
        
        context = {}
        
        for widget in self.widgets:
            # create context for this widget
            f = self.get_font(widget.config.font_size)
            context["font"] = f
            
            widget.render(draw, data, context)
            
        # Convert back to BGR
        res = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        return res

    def process_video(self, input_path: Path, output_path: Path, metrics_path: Path):
        """Process an entire video file, overlaying data from metrics CSV."""
        if not input_path.exists():
            raise FileNotFoundError(f"Input video not found: {input_path}")
        if not metrics_path.exists():
            raise FileNotFoundError(f"Metrics CSV not found: {metrics_path}")
            
        # Load metrics
        metrics = []
        with open(metrics_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            metrics = list(reader)
            
        if not metrics:
            logger.warning("No metrics found.")
            return

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
             raise IOError(f"Failed to open video: {input_path}")
             
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Prepare writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Get data row
            # If metrics has fewer rows than video, repeat last? or empty?
            # User warning: 1:1 mapping assumed
            row = metrics[idx] if idx < len(metrics) else {}
            
            # Render
            frame_out = self.render_frame(frame, row)
            
            out.write(frame_out)
            idx += 1
            if idx % 50 == 0:
                print(f"Overlay processing: {idx}/{total_frames}", end='\r')
                
        cap.release()
        out.release()
        logger.info(f"Finished overlay processing. Output: {output_path}")
