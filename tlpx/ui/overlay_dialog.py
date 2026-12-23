"""Overlay editor dialog for visual configuration."""

import copy
import logging
from typing import Optional, List, Dict, Any

from PySide6.QtCore import Qt, Signal, QRectF, QPointF, QSize
from PySide6.QtGui import (
    QColor, QBrush, QPen, QImage, QPixmap, QPainter, QAction, QFont,
    QMouseEvent, QWheelEvent, QResizeEvent
)
from PySide6.QtWidgets import (
    QDialog, QGraphicsView, QGraphicsScene, QGraphicsRectItem, QGraphicsItem,
    QGraphicsTextItem, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QComboBox, QSpinBox, QDoubleSpinBox, QColorDialog, QSplitter,
    QWidget, QGroupBox, QFormLayout, QLineEdit, QCheckBox, QListWidget, 
    QMessageBox, QGraphicsSceneMouseEvent
)

from .. import overlay

logger = logging.getLogger(__name__)

# --- Custom Graphics View for Zoom/Pan ---

class OverlayView(QGraphicsView):
    """Graphics view with zoom and pan support."""
    
    def __init__(self, scene: QGraphicsScene, parent=None):
        super().__init__(scene, parent)
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.TextAntialiasing)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self._panning = False
        self._last_pan_pos = QPointF()

    def wheelEvent(self, event: QWheelEvent):
        """Zoom on wheel."""
        if event.modifiers() & Qt.ControlModifier:
            # Zoom
            zoom_factor = 1.15
            if event.angleDelta().y() < 0:
                zoom_factor = 1.0 / zoom_factor
            self.scale(zoom_factor, zoom_factor)
            event.accept()
        else:
            super().wheelEvent(event)

    def mousePressEvent(self, event: QMouseEvent):
        """Start pan on middle click or space+click."""
        if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and event.modifiers() & Qt.ShiftModifier):
            self._panning = True
            self._last_pan_pos = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        """Pan."""
        if self._panning:
            delta = event.position() - self._last_pan_pos
            self._last_pan_pos = event.position()
            # Translate view
            hs = self.horizontalScrollBar()
            vs = self.verticalScrollBar()
            hs.setValue(hs.value() - delta.x())
            vs.setValue(vs.value() - delta.y())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        """Stop pan."""
        if self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            event.accept()
        else:
            super().mouseReleaseEvent(event)


# --- Draggable/Resizable Widget Item ---

class OverlayWidgetItem(QGraphicsRectItem):
    """
    Interactive item representing a widget.
    Draws a WYSIWYG preview of the widget content.
    """
    
    # Handle size
    HANDLE_SIZE = 8
    
    def __init__(self, config: overlay.WidgetConfig, parent=None):
        # Initialize rect (x, y, w, h)
        super().__init__(0, 0, config.width, config.height, parent)
        self.config = config
        self.setPos(config.x, config.y)
        
        self.setFlags(
            QGraphicsItem.ItemIsMovable | 
            QGraphicsItem.ItemIsSelectable | 
            QGraphicsItem.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        
        # Resizing state
        self._resizing = False
        self._resize_handle = None # 'br' (bottom-right) only for now for simplicity, or implement all
        
    def paint(self, painter: QPainter, option, widget=None):
        """Custom WYSIWYG painting."""
        
        # 1. Draw Selection/Hover border
        rect = self.rect()
        is_selected = self.isSelected()
        
        # Background fill (simulate opacity?)
        c = QColor(self.config.color)
        c.setAlphaF(self.config.opacity)
        
        # Draw widget content based on type
        painter.save()
        
        # Clip to rect
        painter.setClipRect(rect)
        
        if self.config.type == "gauge":
             self._paint_gauge(painter, rect, c)
        elif self.config.type == "day_counter":
             self._paint_text(painter, rect, c, sample="Day 42")
        else: # text
             sample_text = self.config.props.get("template", "Sample Text")
             # rudimentary variable substitution for preview
             try:
                 preview_text = sample_text.format(
                     temp=24.5, rh=60.2, ts="2025-10-06 12:00:00", text="Day 42"
                 )
             except Exception:
                 preview_text = sample_text
                 
             self._paint_text(painter, rect, c, sample=preview_text)
             
        painter.restore()

        # 2. Draw border/handles if selected
        if is_selected:
            pen = QPen(Qt.DashLine)
            pen.setColor(Qt.red)
            pen.setWidth(2)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(rect)
            
            # Draw Resize Handle (Bottom-Right)
            self._draw_handle(painter, rect.bottomRight())
            
    def _draw_handle(self, painter, pos):
        """Draw a resize handle at pos."""
        h = self.HANDLE_SIZE
        r = QRectF(pos.x() - h, pos.y() - h, h, h)
        painter.setBrush(Qt.red)
        painter.setPen(Qt.black)
        painter.drawRect(r)

    def _paint_text(self, painter: QPainter, rect: QRectF, color: QColor, sample: str):
        painter.setPen(color)
        # Font size approximation (PIL pts vs Qt pts)
        font = QFont("Arial", self.config.font_size)
        painter.setFont(font)
        # Align top-left usually
        try:
             painter.drawText(rect, Qt.AlignLeft | Qt.AlignTop, sample)
        except Exception:
             painter.drawText(rect, Qt.AlignLeft | Qt.AlignTop, "Text")
        
    def _paint_gauge(self, painter: QPainter, rect: QRectF, color: QColor):
        style = self.config.props.get("style", "linear")
        painter.setPen(QPen(color, 2))
        
        if style == "circular":
            # Draw circle gauge
            w, h = rect.width(), rect.height()
            diam = min(w, h)
            
            # Center
            center = rect.center()
            r = QRectF(center.x() - diam/2 + 2, center.y() - diam/2 + 2, diam - 4, diam - 4)
            
            # Background arc (135 to 405) -> Qt uses 16ths of degree
            # Start 135 deg corresponds to 225 deg in Qt? No, standard angles.
            # 0 is 3 o'clock. 
            # We want bottom-left (135) to bottom-right (45/405).
            # Span = 270 degrees.
            # Start angle in Qt: Positive is counter-clockwise.
            # 225 deg is bottom left. 
            # -45 deg is bottom right.
            start_angle = 225 * 16
            span_angle = -270 * 16
            
            painter.setBrush(Qt.NoBrush)
            painter.drawArc(r, start_angle, span_angle)
            
            # Fill arc (sample 75%)
            painter.setPen(QPen(color, 4))
            val_span = -270 * 0.75 * 16
            painter.drawArc(r, start_angle, val_span)
            
            # Text
            painter.setPen(color)
            font = QFont("Arial", max(8, int(diam/4)))
            painter.setFont(font)
            painter.drawText(rect, Qt.AlignCenter, "24.5")
            
        else:
            # Linear
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(rect)
            
            # Fill 75%
            fill_w = rect.width() * 0.75
            fill_rect = QRectF(rect.x(), rect.y(), fill_w, rect.height())
            painter.setBrush(color)
            painter.setPen(Qt.NoPen)
            painter.drawRect(fill_rect)
            
            # Label
            label = self.config.props.get("label", "")
            if label:
                painter.setPen(color)
                painter.setFont(QFont("Arial", 10))
                # Draw label above
                painter.drawText(rect.x(), rect.y() - 5, label)

    # --- Interaction ---

    def hoverMoveEvent(self, event):
        """Check for hover over handles."""
        if self.isSelected():
            pos = event.pos()
            rect = self.rect()
            
            # Check bottom-right handle
            # Local coordinates: rect.bottomRight() is (w, h) relative to item origin (0,0)
            # wait, rect is (0,0,w,h) in local coords
            br = rect.bottomRight()
            if (br.x() - self.HANDLE_SIZE <= pos.x() <= br.x() and 
                br.y() - self.HANDLE_SIZE <= pos.y() <= br.y()):
                self.setCursor(Qt.SizeFDiagCursor)
                self._resize_handle = 'br'
            else:
                self.setCursor(Qt.SizeAllCursor) # Move cursor
                self._resize_handle = None
        else:
            self.setCursor(Qt.ArrowCursor)
            
        super().hoverMoveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self._resize_handle:
                self._resizing = True
                event.accept()
            else:
                super().mousePressEvent(event)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._resizing:
            # Handle resizing
            pos = event.pos() # Local pos
            new_w = max(10, pos.x())
            new_h = max(10, pos.y())
            
            # Update rect
            self.prepareGeometryChange()
            self.setRect(0, 0, new_w, new_h)
            
            # Update config
            self.config.width = int(new_w)
            self.config.height = int(new_h)
            
            # Trigger scene update (to notify dialog)
            if self.scene():
                 # We can't easily emit from item, but we can trigger a changed signal on scene if we selected it
                 # Use ItemSendsGeometryChanges to trigger itemChange?
                 pass
            
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._resizing = False
        super().mouseReleaseEvent(event)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionChange:
            # Update config when moved
            # Value is new pos
            new_pos = value
            # Snap logic here if desired
            scene = self.scene()
            if scene and hasattr(scene, "grid_size") and scene.grid_size > 0:
                gs = scene.grid_size
                x = round(new_pos.x() / gs) * gs
                y = round(new_pos.y() / gs) * gs
                value = QPointF(x, y)
                new_pos = value # Use snapped

            self.config.x = int(new_pos.x())
            self.config.y = int(new_pos.y())
            
            # Notify scene? itemPositionChange happens before paint.
            # We rely on scene.selectionChanged or explicit interaction. 
            
            return value
            
        if change == QGraphicsItem.ItemSelectedHasChanged:
            # Force repaint to show/hide handles
            self.update()
            
        return super().itemChange(change, value)


class OverlayScene(QGraphicsScene):
    """Graphics scene for overlay editing."""
    
    # Custom signal to notify when an item is visually manipulated (moved/resized)
    item_manipulated = Signal(OverlayWidgetItem)
    
    def __init__(self, width: int, height: int):
        super().__init__(0, 0, width, height)
        self.grid_size = 20
        self.show_grid = True
        self.bg_image_pixmap: Optional[QGraphicsItem] = None
        
    def drawBackground(self, painter: QPainter, rect: QRectF):
        # Background is handled by pixmap item, just draw grid here
        
        # Grid
        if self.show_grid and self.grid_size > 0:
            left = int(rect.left())
            top = int(rect.top())
            right = int(rect.right())
            bottom = int(rect.bottom())
            
            first_left = left - (left % self.grid_size)
            first_top = top - (top % self.grid_size)
            
            lines = []
            # Create lines covering view rect
            for x in range(first_left, right + self.grid_size, self.grid_size):
                lines.append(QPointF(x, top))
                lines.append(QPointF(x, bottom))
            for y in range(first_top, bottom + self.grid_size, self.grid_size):
                lines.append(QPointF(left, y))
                lines.append(QPointF(right, y))
                
            painter.setPen(QPen(QColor(200, 200, 200, 50)))
            painter.drawLines(lines)

    def set_background_image(self, image: QImage):
        # Remove old if exists
        if self.bg_image_pixmap:
            self.removeItem(self.bg_image_pixmap)
            
        pix = QPixmap.fromImage(image)
        self.bg_image_pixmap = self.addPixmap(pix)
        self.bg_image_pixmap.setZValue(-100)
        self.bg_image_pixmap.setPos(0, 0)
        
        # Update scene rect to match image
        self.setSceneRect(0, 0, pix.width(), pix.height())


class OverlayEditorDialog(QDialog):
    """Dialog to edit overlay configuration."""
    
    def __init__(self, initial_config: Optional[overlay.OverlayConfig] = None, 
                 background_image: Optional[QImage] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Overlay Editor - [Shift+Drag to Pan, Ctrl+Scroll to Zoom]")
        self.resize(1400, 900)
        
        self.config = initial_config or overlay.OverlayConfig()
        # Work on a deep copy
        self.editing_config = copy.deepcopy(self.config)
        self.background_image = background_image
        
        self.selected_item: Optional[OverlayWidgetItem] = None
        
        self.setup_ui()
        self.populate_scene()
        
        # Timer to poll for dragged items movement (since signals from Items are tricky)
        # OR we can just rely on mouse release? 
        # Better: hook into scene changed signal.
        self.scene.changed.connect(self.on_scene_changed)
        
    def setup_ui(self):
        layout = QHBoxLayout(self)
        
        # Left: Graphics View
        self.scene = OverlayScene(self.editing_config.width, self.editing_config.height)
        if self.background_image:
            self.scene.set_background_image(self.background_image)
            
        self.view = OverlayView(self.scene)
        layout.addWidget(self.view, 1)
        
        # Right: Controls Panel
        right_panel = QWidget()
        right_panel.setFixedWidth(350)
        right_layout = QVBoxLayout(right_panel)
        
        # --- Widget List ---
        right_layout.addWidget(QLabel("Widgets:"))
        self.widget_list = QListWidget()
        self.widget_list.itemSelectionChanged.connect(self.on_list_selection_changed)
        right_layout.addWidget(self.widget_list)
        
        # Add/Remove
        btn_layout = QHBoxLayout()
        add_btn = QPushButton("Add Widget")
        add_btn.clicked.connect(self.add_widget)
        del_btn = QPushButton("Remove")
        del_btn.clicked.connect(self.remove_widget)
        btn_layout.addWidget(add_btn)
        btn_layout.addWidget(del_btn)
        right_layout.addLayout(btn_layout)
        
        # Load Config
        load_btn = QPushButton("Load Config")
        load_btn.clicked.connect(self.load_config)
        right_layout.addWidget(load_btn)
        
        # --- Properties ---
        self.props_group = QGroupBox("Properties")
        props_layout = QFormLayout(self.props_group)
        
        # Type
        self.prop_type = QComboBox()
        self.prop_type.addItems(["text", "gauge", "day_counter"])
        self.prop_type.currentTextChanged.connect(self.on_prop_changed)
        props_layout.addRow("Type:", self.prop_type)

        # Style (for gauge)
        self.prop_style_label = QLabel("Style:")
        self.prop_style = QComboBox()
        self.prop_style.addItems(["linear", "circular"])
        self.prop_style.currentTextChanged.connect(self.on_prop_changed)
        props_layout.addRow(self.prop_style_label, self.prop_style)
        
        # Geometry
        self.prop_x = QSpinBox()
        self.prop_x.setRange(-1000, 10000)
        self.prop_x.valueChanged.connect(self.on_prop_changed)
        props_layout.addRow("X:", self.prop_x)
        
        self.prop_y = QSpinBox()
        self.prop_y.setRange(-1000, 10000)
        self.prop_y.valueChanged.connect(self.on_prop_changed)
        props_layout.addRow("Y:", self.prop_y)
        
        self.prop_w = QSpinBox()
        self.prop_w.setRange(10, 5000)
        self.prop_w.valueChanged.connect(self.on_prop_changed)
        props_layout.addRow("Width:", self.prop_w)
        
        self.prop_h = QSpinBox()
        self.prop_h.setRange(10, 5000)
        self.prop_h.valueChanged.connect(self.on_prop_changed)
        props_layout.addRow("Height:", self.prop_h)
        
        # Opacity
        self.prop_opacity = QDoubleSpinBox()
        self.prop_opacity.setRange(0.0, 1.0)
        self.prop_opacity.setSingleStep(0.1)
        self.prop_opacity.valueChanged.connect(self.on_prop_changed)
        props_layout.addRow("Opacity:", self.prop_opacity)

        # Font Size
        self.prop_fs = QSpinBox()
        self.prop_fs.setRange(8, 200)
        self.prop_fs.valueChanged.connect(self.on_prop_changed)
        props_layout.addRow("Font Size:", self.prop_fs)
        
        # Color
        self.prop_color = QPushButton("Pick Color")
        self.prop_color.clicked.connect(self.pick_color)
        props_layout.addRow("Color:", self.prop_color)
        
        # Text/Template
        self.prop_template = QLineEdit()
        self.prop_template.setToolTip("Format string with vars: {temp}, {rh}, {ts}, {date}, etc.")
        self.prop_template.textChanged.connect(self.on_prop_changed)
        props_layout.addRow("Template:", self.prop_template)
        
         # Label (for gauges)
        self.prop_label = QLineEdit()
        self.prop_label.textChanged.connect(self.on_prop_changed)
        props_layout.addRow("Label:", self.prop_label)
        
        right_layout.addWidget(self.props_group)
        
        # --- Settings ---
        settings_group = QGroupBox("Editor Settings")
        sett_layout = QVBoxLayout(settings_group)
        self.snap_check = QCheckBox("Snap to Grid")
        self.snap_check.setChecked(True)
        self.snap_check.toggled.connect(self.toggle_snap)
        sett_layout.addWidget(self.snap_check)
        
        right_layout.addWidget(settings_group)
        right_layout.addStretch()
        
        # --- Control Buttons ---
        dialog_btns = QHBoxLayout()
        save_btn = QPushButton("Save & Close")
        save_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        dialog_btns.addWidget(save_btn)
        dialog_btns.addWidget(cancel_btn)
        right_layout.addLayout(dialog_btns)
        
        layout.addWidget(right_panel)
        
        # Scene events
        self.scene.selectionChanged.connect(self.on_scene_selection_changed)
        
    def populate_scene(self):
        """Re-populate scene from editing_config."""
        # Clear items but keep background
        for item in self.scene.items():
            if isinstance(item, OverlayWidgetItem):
                self.scene.removeItem(item)
                
        self.widget_list.clear() 
        
        # Add widgets
        for i, wc in enumerate(self.editing_config.widgets):
            item = OverlayWidgetItem(wc)
            item.setData(0, i) # Store index relative to current list
            self.scene.addItem(item)
            self._add_list_item(i, wc)
            
    def _add_list_item(self, idx: int, config: overlay.WidgetConfig):
        name = f"Widget {idx+1}: {config.type}"
        self.widget_list.addItem(name)
            
    def _update_list_names(self):
        """Refresh list names."""
        self.widget_list.blockSignals(True)
        self.widget_list.clear()
        for i, wc in enumerate(self.editing_config.widgets):
            self._add_list_item(i, wc)
            
        # Reselect if needed
        if self.selected_item:
            idx = self.selected_item.data(0)
            if idx < self.widget_list.count():
                self.widget_list.setCurrentRow(idx)
        self.widget_list.blockSignals(False)
            
    def add_widget(self):
        # Determine better default position (center of view)
        view_center = self.view.mapToScene(self.view.viewport().rect().center())
        
        wc = overlay.WidgetConfig(
            type="text", 
            x=int(view_center.x()) - 100, 
            y=int(view_center.y()) - 50, 
            width=200, 
            height=100,
            props={"template": "Text Value"}
        )
        self.editing_config.widgets.append(wc)
        
        item = OverlayWidgetItem(wc)
        index = len(self.editing_config.widgets) - 1
        item.setData(0, index)
        self.scene.addItem(item)
        self._add_list_item(index, wc)
        
        self.scene.clearSelection()
        item.setSelected(True)
        
    def remove_widget(self):
        if not self.selected_item:
             QMessageBox.warning(self, "No Selection", "Please select a widget to remove.")
             return
             
        index = self.selected_item.data(0)
        
        # Remove from config
        self.editing_config.widgets.pop(index)
        
        # Rebuild scene to fix indices (simplest reliable way)
        self.populate_scene()
        self.selected_item = None
        self.props_group.setEnabled(False)
        
    def on_scene_selection_changed(self):
        items = self.scene.selectedItems()
        if not items:
            self.selected_item = None
            self.props_group.setEnabled(False)
            return
            
        # Only handle single selection primarily
        item = items[0]
        if isinstance(item, OverlayWidgetItem):
            self.selected_item = item
            self.props_group.setEnabled(True)
            self.load_props(item.config)
            
            # Sync List
            idx = item.data(0)
            self.widget_list.blockSignals(True)
            self.widget_list.setCurrentRow(idx)
            self.widget_list.blockSignals(False)
            
    def on_list_selection_changed(self):
        row = self.widget_list.currentRow()
        if row < 0: return
        
        # Find item with data index == row
        for item in self.scene.items():
            if isinstance(item, OverlayWidgetItem) and item.data(0) == row:
                self.scene.clearSelection()
                item.setSelected(True)
                break
                
    def on_scene_changed(self, region):
        """Called when scene changes (e.g. item moved via mouse)."""
        if getattr(self, "_updating_from_ui", False):
            return
            
        if self.selected_item:
            # If moved via mouse, update props UI
            if not getattr(self, "_programmatic_change", False):
                self.load_props(self.selected_item.config)
                
    def load_props(self, config: overlay.WidgetConfig):
        self._programmatic_change = True
        
        self.prop_x.setValue(config.x)
        self.prop_y.setValue(config.y)
        self.prop_w.setValue(config.width)
        self.prop_h.setValue(config.height)
        self.prop_type.setCurrentText(config.type)
        self.prop_opacity.setValue(config.opacity)
        self.prop_fs.setValue(config.font_size)
        
        # Style
        style = config.props.get("style", "linear")
        self.prop_style.setCurrentText(style)
        
        # Template
        self.prop_template.setText(config.props.get("template", ""))
        
        # Label
        self.prop_label.setText(config.props.get("label", ""))
        
        # Color btn
        self.prop_color.setStyleSheet(f"background-color: {config.color}")
        
        # Visibility logic
        is_gauge = config.type == "gauge"
        self.prop_style.setVisible(is_gauge)
        self.prop_style_label.setVisible(is_gauge)
        self.prop_label.setVisible(is_gauge)
        
        self._programmatic_change = False
        
    def on_prop_changed(self):
        if getattr(self, "_programmatic_change", False):
            return
        if not self.selected_item:
            return
            
        self._updating_from_ui = True
        try:
            cfg = self.selected_item.config
            
            # Update config
            cfg.x = self.prop_x.value()
            cfg.y = self.prop_y.value()
            cfg.width = self.prop_w.value()
            cfg.height = self.prop_h.value()
            
            old_type = cfg.type
            cfg.type = self.prop_type.currentText()
            cfg.opacity = self.prop_opacity.value()
            cfg.font_size = self.prop_fs.value()
            
            # Props dict updates
            cfg.props["style"] = self.prop_style.currentText()
            cfg.props["template"] = self.prop_template.text()
            cfg.props["label"] = self.prop_label.text()
            
            # Update Item
            self.selected_item.setPos(cfg.x, cfg.y)
            self.selected_item.setRect(0, 0, cfg.width, cfg.height)
            self.selected_item.update() # Repaint
            
            # If type changed, list name might need update
            if old_type != cfg.type:
                # Update list item text
                row = self.widget_list.currentRow()
                if row >= 0:
                    self.widget_list.item(row).setText(f"Widget {row+1}: {cfg.type}")
                
                # Toggle visibility of type-specific controls
                self.load_props(cfg) # Refresh UI state safely
        finally:
             self._updating_from_ui = False
            
    def pick_color(self):
        if not self.selected_item: return
        c = QColorDialog.getColor(QColor(self.selected_item.config.color), self)
        if c.isValid():
            self.selected_item.config.color = c.name()
            self.selected_item.update()
            self.prop_color.setStyleSheet(f"background-color: {c.name()}")
            
    def toggle_snap(self, checked):
        self.scene.show_grid = checked
        self.scene.grid_size = 20 if checked else 0
        self.scene.update()
        
    def get_config(self) -> overlay.OverlayConfig:
        return self.editing_config

    def load_config(self):
        """Load overlay config from file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Overlay Config", "", "YAML files (*.yml *.yaml)"
        )
        if file_path:
            try:
                import yaml
                with open(file_path, "r") as f:
                    data = yaml.safe_load(f)
                
                # Reload config
                self.editing_config = overlay.OverlayConfig(**data)
                self.populate_scene()
                
            except Exception as e:
                 QMessageBox.critical(self, "Error", f"Failed to load config: {e}")

    def closeEvent(self, event):
        """Clean up scene to prevent Segfaults."""
        self.scene.clear()
        self.scene = None
        super().closeEvent(event)
