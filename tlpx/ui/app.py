"""Main PySide6 application for timelapse tuning."""

import sys
import numpy as np
from pathlib import Path
from typing import Optional
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QLabel, QPushButton, QFileDialog, QMessageBox,
    QTabWidget, QGroupBox, QSlider, QCheckBox, QComboBox,
    QSpinBox, QDoubleSpinBox, QScrollArea, QFrame
)
from PySide6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PySide6.QtGui import QPixmap, QImage, QPainter, QPen, QColor

from .. import io
from .. import bg_smart
from .. import bg_plate
from .. import bg_ml
from .. import color_tone
from ..presets import ProcessingPreset


class ImageViewer(QWidget):
    """Image viewer widget with zoom and pan support."""
    
    def __init__(self, title: str = "Image"):
        super().__init__()
        self.title = title
        self.image = None
        self.scale_factor = 1.0
        self.pan_offset = [0, 0]
        self.last_mouse_pos = None
        
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the UI components."""
        layout = QVBoxLayout(self)
        
        # Title
        title_label = QLabel(self.title)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title_label)
        
        # Image label
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(400, 300)
        self.image_label.setStyleSheet("border: 1px solid gray; background-color: black;")
        self.image_label.mousePressEvent = self.mouse_press_event
        self.image_label.mouseMoveEvent = self.mouse_move_event
        self.image_label.mouseReleaseEvent = self.mouse_release_event
        self.image_label.wheelEvent = self.wheel_event
        
        layout.addWidget(self.image_label)
        
        # Zoom controls
        zoom_layout = QHBoxLayout()
        
        zoom_out_btn = QPushButton("-")
        zoom_out_btn.clicked.connect(self.zoom_out)
        zoom_layout.addWidget(zoom_out_btn)
        
        self.zoom_label = QLabel("100%")
        self.zoom_label.setAlignment(Qt.AlignCenter)
        zoom_layout.addWidget(self.zoom_label)
        
        zoom_in_btn = QPushButton("+")
        zoom_in_btn.clicked.connect(self.zoom_in)
        zoom_layout.addWidget(zoom_in_btn)
        
        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(self.reset_view)
        zoom_layout.addWidget(reset_btn)
        
        layout.addLayout(zoom_layout)
    
    def set_image(self, image: np.ndarray):
        """Set the image to display."""
        self.image = image
        self.update_display()
    
    def update_display(self):
        """Update the image display (downscale to fit widget for speed)."""
        if self.image is None:
            return

        # Convert numpy array to QPixmap
        height, width = self.image.shape[:2]
        bytes_per_line = 3 * width

        # Convert BGR to RGB
        rgb_image = self.image[:, :, ::-1].copy()

        q_image = QImage(rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)

        # Base fit to the label size, then apply user scale factor
        target_size = self.image_label.size()
        if target_size.width() <= 0 or target_size.height() <= 0:
            target_size = pixmap.size()
        base_pixmap = pixmap.scaled(target_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        scaled_pixmap = base_pixmap.scaled(
            int(base_pixmap.width() * self.scale_factor),
            int(base_pixmap.height() * self.scale_factor),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )

        # Create final pixmap with panning
        final_pixmap = QPixmap(scaled_pixmap.size())
        final_pixmap.fill(Qt.transparent)

        painter = QPainter(final_pixmap)
        painter.drawPixmap(int(self.pan_offset[0]), int(self.pan_offset[1]), scaled_pixmap)
        painter.end()

        self.image_label.setPixmap(final_pixmap)
        self.zoom_label.setText(f"{int(self.scale_factor * 100)}%")

    def zoom_in(self):
        """Zoom in by 25%."""
        self.scale_factor *= 1.25
        self.update_display()
    
    def zoom_out(self):
        """Zoom out by 25%."""
        self.scale_factor /= 1.25
        self.update_display()
    
    def reset_view(self):
        """Reset zoom and pan."""
        self.scale_factor = 1.0
        self.pan_offset = [0, 0]
        self.update_display()
    
    def mouse_press_event(self, event):
        """Handle mouse press for panning."""
        if event.button() == Qt.LeftButton:
            self.last_mouse_pos = event.pos()
    
    def mouse_move_event(self, event):
        """Handle mouse move for panning."""
        if self.last_mouse_pos is not None:
            delta = event.pos() - self.last_mouse_pos
            self.pan_offset[0] += delta.x()
            self.pan_offset[1] += delta.y()
            self.last_mouse_pos = event.pos()
            self.update_display()
    
    def mouse_release_event(self, event):
        """Handle mouse release."""
        self.last_mouse_pos = None
    
    def wheel_event(self, event):
        """Handle mouse wheel for zooming."""
        if event.angleDelta().y() > 0:
            self.zoom_in()
        else:
            self.zoom_out()


class PresetEditor(QWidget):
    """Widget for editing processing presets."""

    params_changed = pyqtSignal()

    def __init__(self, preset: ProcessingPreset):
        super().__init__()
        self.preset = preset
        self.setup_ui()

    def setup_ui(self):
        """Setup the UI components."""
        layout = QVBoxLayout(self)
        
        # Create scrollable area
        scroll = QScrollArea()
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)
        
        # Background settings
        bg_group = QGroupBox("Background Isolation")
        bg_layout = QVBoxLayout(bg_group)
        
        # Method selection
        method_layout = QHBoxLayout()
        method_layout.addWidget(QLabel("Method:"))
        self.method_combo = QComboBox()
        self.method_combo.addItems(["smart", "plate", "ml"])
        self.method_combo.setCurrentText(self.preset.background.method)
        self.method_combo.currentTextChanged.connect(self.on_method_changed)
        method_layout.addWidget(self.method_combo)
        bg_layout.addLayout(method_layout)
        
        # Smart threshold settings
        self.smart_group = QGroupBox("Smart Threshold Settings")
        smart_layout = QVBoxLayout(self.smart_group)
        
        # HSV Low V
        hsv_v_layout = QHBoxLayout()
        hsv_v_layout.addWidget(QLabel("HSV Low V:"))
        self.hsv_v_slider = QSlider(Qt.Horizontal)
        self.hsv_v_slider.setRange(0, 100)
        self.hsv_v_slider.setValue(int(self.preset.background.smart_hsv_low_v * 100))
        self.hsv_v_slider.valueChanged.connect(self.on_hsv_v_changed)
        self.hsv_v_slider.sliderReleased.connect(lambda: self.debounce_timer.start(120))
        hsv_v_layout.addWidget(self.hsv_v_slider)
        self.hsv_v_label = QLabel(f"{self.preset.background.smart_hsv_low_v:.2f}")
        hsv_v_layout.addWidget(self.hsv_v_label)
        smart_layout.addLayout(hsv_v_layout)
        
        # HSV Low S
        hsv_s_layout = QHBoxLayout()
        hsv_s_layout.addWidget(QLabel("HSV Low S:"))
        self.hsv_s_slider = QSlider(Qt.Horizontal)
        self.hsv_s_slider.setRange(0, 100)
        self.hsv_s_slider.setValue(int(self.preset.background.smart_hsv_low_s * 100))
        self.hsv_s_slider.valueChanged.connect(self.on_hsv_s_changed)
        self.hsv_s_slider.sliderReleased.connect(lambda: self.debounce_timer.start(120))
        hsv_s_layout.addWidget(self.hsv_s_slider)
        self.hsv_s_label = QLabel(f"{self.preset.background.smart_hsv_low_s:.2f}")
        hsv_s_layout.addWidget(self.hsv_s_label)
        smart_layout.addLayout(hsv_s_layout)
        
        # Green margin
        green_margin_layout = QHBoxLayout()
        green_margin_layout.addWidget(QLabel("Green Margin:"))
        self.green_margin_slider = QSlider(Qt.Horizontal)
        self.green_margin_slider.setRange(0, 50)
        self.green_margin_slider.setValue(int(self.preset.background.smart_green_margin * 100))
        self.green_margin_slider.valueChanged.connect(self.on_green_margin_changed)
        self.green_margin_slider.sliderReleased.connect(lambda: self.debounce_timer.start(120))
        green_margin_layout.addWidget(self.green_margin_slider)
        self.green_margin_label = QLabel(f"{self.preset.background.smart_green_margin:.2f}")
        green_margin_layout.addWidget(self.green_margin_label)
        smart_layout.addLayout(green_margin_layout)
        
        # Morphology checkbox
        self.morphology_checkbox = QCheckBox("Apply Morphology")
        self.morphology_checkbox.setChecked(self.preset.background.smart_morphology)
        self.morphology_checkbox.toggled.connect(self.on_morphology_changed)
        smart_layout.addWidget(self.morphology_checkbox)
        
        bg_layout.addWidget(self.smart_group)
        
        # Color and tone settings
        color_group = QGroupBox("Color & Tone")
        color_layout = QVBoxLayout(color_group)
        
        # Exposure
        exposure_layout = QHBoxLayout()
        exposure_layout.addWidget(QLabel("Exposure:"))
        self.exposure_slider = QSlider(Qt.Horizontal)
        self.exposure_slider.setRange(-200, 200)
        self.exposure_slider.setValue(int(self.preset.color_tone.exposure * 100))
        self.exposure_slider.valueChanged.connect(self.on_exposure_changed)
        self.exposure_slider.sliderReleased.connect(lambda: self.debounce_timer.start(120))
        exposure_layout.addWidget(self.exposure_slider)
        self.exposure_label = QLabel(f"{self.preset.color_tone.exposure:.2f}")
        exposure_layout.addWidget(self.exposure_label)
        color_layout.addLayout(exposure_layout)
        
        # Contrast
        contrast_layout = QHBoxLayout()
        contrast_layout.addWidget(QLabel("Contrast:"))
        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(10, 300)
        self.contrast_slider.setValue(int(self.preset.color_tone.contrast * 100))
        self.contrast_slider.valueChanged.connect(self.on_contrast_changed)
        self.contrast_slider.sliderReleased.connect(lambda: self.debounce_timer.start(120))
        contrast_layout.addWidget(self.contrast_slider)
        self.contrast_label = QLabel(f"{self.preset.color_tone.contrast:.2f}")
        contrast_layout.addWidget(self.contrast_label)
        color_layout.addLayout(contrast_layout)
        
        # Saturation
        saturation_layout = QHBoxLayout()
        saturation_layout.addWidget(QLabel("Saturation:"))
        self.saturation_slider = QSlider(Qt.Horizontal)
        self.saturation_slider.setRange(0, 300)
        self.saturation_slider.setValue(int(self.preset.color_tone.saturation * 100))
        self.saturation_slider.valueChanged.connect(self.on_saturation_changed)
        self.saturation_slider.sliderReleased.connect(lambda: self.debounce_timer.start(120))
        saturation_layout.addWidget(self.saturation_slider)
        self.saturation_label = QLabel(f"{self.preset.color_tone.saturation:.2f}")
        saturation_layout.addWidget(self.saturation_label)
        color_layout.addLayout(saturation_layout)
        
        bg_layout.addWidget(color_group)
        
        # Add groups to scroll layout
        scroll_layout.addWidget(bg_group)
        scroll_layout.addStretch()
        
        scroll.setWidget(scroll_widget)
        layout.addWidget(scroll)
        
        # Update method-specific UI
        self.on_method_changed(self.preset.background.method)
    
    def on_method_changed(self, method: str):
        """Handle method selection change."""
        self.preset.background.method = method
        self.smart_group.setVisible(method == "smart")
        self.params_changed.emit()

    def on_hsv_v_changed(self, value: int):
        """Handle HSV V slider change."""
        self.preset.background.smart_hsv_low_v = value / 100.0
        self.hsv_v_label.setText(f"{self.preset.background.smart_hsv_low_v:.2f}")
        self.params_changed.emit()

    def on_hsv_s_changed(self, value: int):
        """Handle HSV S slider change."""
        self.preset.background.smart_hsv_low_s = value / 100.0
        self.hsv_s_label.setText(f"{self.preset.background.smart_hsv_low_s:.2f}")

    def on_green_margin_changed(self, value: int):
        """Handle green margin slider change."""
        self.preset.background.smart_green_margin = value / 100.0
        self.green_margin_label.setText(f"{self.preset.background.smart_green_margin:.2f}")

    def on_morphology_changed(self, checked: bool):
        """Handle morphology checkbox change."""
        self.preset.background.smart_morphology = checked
        self.debounce_timer.start(120)

    def on_exposure_changed(self, value: int):
        """Handle exposure slider change."""
        self.preset.color_tone.exposure = value / 100.0
        self.exposure_label.setText(f"{self.preset.color_tone.exposure:.2f}")

    def on_contrast_changed(self, value: int):
        """Handle contrast slider change."""
        self.preset.color_tone.contrast = value / 100.0
        self.contrast_label.setText(f"{self.preset.color_tone.contrast:.2f}")

    def on_saturation_changed(self, value: int):
        """Handle saturation slider change."""
        self.preset.color_tone.saturation = value / 100.0
        self.saturation_label.setText(f"{self.preset.color_tone.saturation:.2f}")


class ProcessingThread(QThread):
    """Background thread for image processing."""

    finished = pyqtSignal(np.ndarray)
    error = pyqtSignal(str)

    def __init__(self, image: np.ndarray, preset: ProcessingPreset):
        super().__init__()
        self.image = image
        self.preset = preset

    def run(self):
        """Run the processing."""
        try:
            method = self.preset.background.method
            if method == "smart":
                processed_image, _ = bg_smart.process_frame_smart(
                    self.image, self.preset.background.model_dump()
                )
            elif method == "plate":
                # Stub: use plate subtraction if configured, else fallback to smart
                plate_path = self.preset.background.plate_path
                if plate_path:
                    processed_image, _ = bg_plate.process_frame_with_plate(
                        self.image, plate_path, self.preset.background.model_dump()
                    )
                else:
                    processed_image, _ = bg_smart.process_frame_smart(
                        self.image, self.preset.background.model_dump()
                    )
            elif method == "ml":
                processed_image, _ = bg_ml.process_frame_ml(
                    self.image, self.preset.background.model_dump()
                )
            else:
                processed_image = self.image.copy()

            # Apply color and tone adjustments
            processed_image, _ = color_tone.process_frame_color_tone(
                processed_image, self.preset.color_tone.model_dump()
            )

            self.finished.emit(processed_image)

        except Exception as e:
            self.error.emit(str(e))


class TuningApp(QMainWindow):
    """Main tuning application window."""
    
    def __init__(self, image_path: Path, preset: Optional[ProcessingPreset] = None,
                 preset_path: Optional[Path] = None, output_path: Optional[Path] = None):
        super().__init__()
        self.image_path = image_path
        self.preset = preset or ProcessingPreset.create_smart_threshold()
        self.preset_path = preset_path
        self.output_path = output_path
        
        self.original_image = None
        self.processed_image = None
        self.processing_thread = None
        
        # Debounce timer for auto-processing
        self.debounce_timer = QTimer(self)
        self.debounce_timer.setSingleShot(True)
        self.debounce_timer.timeout.connect(self.process_image)

        self.setup_ui()
        self.load_image()

    def setup_ui(self):
        """Setup the main UI."""
        self.setWindowTitle("Timelapse Xform - Tuning")
        self.setGeometry(100, 100, 1200, 800)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout(central_widget)
        
        # Left panel - preset editor
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # Preset controls
        preset_controls = QHBoxLayout()
        
        load_btn = QPushButton("Load Preset")
        load_btn.clicked.connect(self.load_preset)
        preset_controls.addWidget(load_btn)
        
        save_btn = QPushButton("Save Preset")
        save_btn.clicked.connect(self.save_preset)
        preset_controls.addWidget(save_btn)
        
        left_layout.addLayout(preset_controls)
        
        # Preset editor
        self.preset_editor = PresetEditor(self.preset)
        left_layout.addWidget(self.preset_editor)
        
        # Processing controls
        process_btn = QPushButton("Process Image")
        process_btn.clicked.connect(self.process_image)
        left_layout.addWidget(process_btn)
        
        # Save output button
        if self.output_path:
            save_output_btn = QPushButton("Save Output")
            save_output_btn.clicked.connect(self.save_output)
            left_layout.addWidget(save_output_btn)
        
        left_layout.addStretch()
        
        # Right panel - image viewers
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # Split view
        splitter = QSplitter(Qt.Horizontal)
        
        # Original image viewer
        self.original_viewer = ImageViewer("Original")
        splitter.addWidget(self.original_viewer)
        
        # Processed image viewer
        self.processed_viewer = ImageViewer("Processed")
        splitter.addWidget(self.processed_viewer)
        
        right_layout.addWidget(splitter)
        
        # Add panels to main layout
        main_layout.addWidget(left_panel, 1)
        main_layout.addWidget(right_panel, 2)
    
    def load_image(self):
        """Load the input image."""
        try:
            self.original_image = io.load_image(self.image_path)
            self.original_viewer.set_image(self.original_image)
            self.processed_viewer.set_image(self.original_image)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load image: {e}")
    
    def load_preset(self):
        """Load a preset file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Preset", "", "YAML files (*.yml *.yaml)"
        )
        if file_path:
            try:
                self.preset = ProcessingPreset.load(Path(file_path))
                self.preset_editor = PresetEditor(self.preset)
                # Replace the old editor in the layout
                old_editor = self.centralWidget().layout().itemAt(0).widget().layout().itemAt(1).widget()
                self.centralWidget().layout().itemAt(0).widget().layout().replaceWidget(old_editor, self.preset_editor)
                old_editor.deleteLater()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load preset: {e}")
    
    def save_preset(self):
        """Save the current preset."""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Preset", "", "YAML files (*.yml *.yaml)"
        )
        if file_path:
            try:
                self.preset.save(Path(file_path))
                QMessageBox.information(self, "Success", "Preset saved successfully!")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save preset: {e}")
    
    def process_image(self):
        """Process the image with current settings."""
        if self.original_image is None:
            return
        
        # Disable process button
        sender = self.sender()
        sender.setEnabled(False)
        sender.setText("Processing...")
        
        # Create and start processing thread
        self.processing_thread = ProcessingThread(self.original_image, self.preset)
        self.processing_thread.finished.connect(self.on_processing_finished)
        self.processing_thread.error.connect(self.on_processing_error)
        self.processing_thread.start()
    
    def on_processing_finished(self, processed_image: np.ndarray):
        """Handle processing completion."""
        self.processed_image = processed_image
        self.processed_viewer.set_image(processed_image)

        # Re-enable process button if available
        try:
            sender = self.centralWidget().layout().itemAt(0).widget().layout().itemAt(2).widget()
            sender.setEnabled(True)
            sender.setText("Process Image")
        except Exception:
            pass

    def on_processing_error(self, error_message: str):
        """Handle processing error."""
        QMessageBox.critical(self, "Processing Error", f"Failed to process image: {error_message}")
        
        # Re-enable process button
        sender = self.centralWidget().layout().itemAt(0).widget().layout().itemAt(2).widget()
        sender.setEnabled(True)
        sender.setText("Process Image")
    
    def save_output(self):
        """Save the processed output."""
        if self.processed_image is None:
            QMessageBox.warning(self, "Warning", "No processed image to save!")
            return
        
        try:
            io.save_image(self.output_path, self.processed_image)
            QMessageBox.information(self, "Success", f"Output saved to {self.output_path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save output: {e}")
    
    def run(self):
        """Run the application."""
        app = QApplication.instance() or QApplication(sys.argv)
        app.setAttribute(Qt.AA_UseHighDpiPixmaps)
        self.show()
        return app.exec()


def main():
    """Main entry point for the UI application."""
    app = QApplication.instance() or QApplication(sys.argv)
    # Enable HiDPI pixmaps (safe to call before show)
    app.setAttribute(Qt.AA_UseHighDpiPixmaps)

    # Create a default preset for testing
    preset = ProcessingPreset.create_smart_threshold()

    # Create and run the main window
    window = TuningApp(Path("sample.jpg"), preset)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
