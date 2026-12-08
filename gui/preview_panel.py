"""
Preview Panel - Bill image preview and details with zoom/pan support.
"""

import sys
from pathlib import Path
from typing import Optional
import cv2
import numpy as np

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QScrollArea,
    QPushButton, QLineEdit, QFrame, QGroupBox, QGridLayout,
    QSizePolicy, QTabWidget, QSlider, QApplication, QStackedWidget,
    QComboBox, QSplitter, QMenu, QColorDialog, QCheckBox
)
from PySide6.QtCore import Qt, Signal, Slot, QPoint, QSize, QEvent
from PySide6.QtGui import QPixmap, QImage, QMouseEvent, QWheelEvent, QCursor, QPainter, QPen, QColor, QAction, QTransform

# Add parent for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from dollar_detective.pattern_engine_v3 import PatternEngineV3 as PatternEngine

from dollar_detective.settings_manager import get_settings
from dollar_detective.debug_logger import dlog
from dollar_detective.serial_overlay import draw_serial_overlay


def _load_crosshair_settings():
    """Load crosshair settings from user settings."""
    settings = get_settings()
    color_hex = settings.ui.crosshair_color
    # Convert hex to QColor with alpha
    color = QColor(color_hex)
    color.setAlpha(180)
    return color, settings.ui.crosshair_thickness


class ZoomScrollArea(QScrollArea):
    """QScrollArea that doesn't intercept middle mouse button, allowing child to handle zoom."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._child_widget = None
        self._middle_dragging = False
        self._zoom_start_y = 0

    def setWidget(self, widget):
        """Override to track the child widget."""
        super().setWidget(widget)
        self._child_widget = widget

    def mousePressEvent(self, event):
        """Intercept middle mouse for zoom instead of pan."""
        if event.button() == Qt.MiddleButton and self._child_widget:
            self._middle_dragging = True
            self._zoom_start_y = event.globalPosition().y()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        """Handle middle mouse drag for zoom."""
        if self._middle_dragging and self._child_widget:
            current_y = event.globalPosition().y()
            delta_y = current_y - self._zoom_start_y

            # Zoom based on vertical movement
            if abs(delta_y) > 5:
                viewer = getattr(self._child_widget, '_viewer', None)
                if viewer:
                    if delta_y < 0:
                        viewer.zoom_in()
                    else:
                        viewer.zoom_out()
                self._zoom_start_y = current_y
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        """End middle mouse zoom drag."""
        if event.button() == Qt.MiddleButton:
            self._middle_dragging = False
            event.accept()
            return
        super().mouseReleaseEvent(event)


class PannableImageLabel(QLabel):
    """Label that displays an image with pan support via mouse drag and optional crosshair."""

    # Class-level crosshair settings (shared across all instances)
    # These will be initialized from settings on first use
    _crosshair_color = None
    _crosshair_thickness = None
    _settings_loaded = False

    @classmethod
    def _ensure_settings_loaded(cls):
        """Load crosshair settings from user settings if not already loaded."""
        if not cls._settings_loaded:
            cls._crosshair_color, cls._crosshair_thickness = _load_crosshair_settings()
            cls._settings_loaded = True

    def __init__(self, parent=None):
        super().__init__(parent)
        # Ensure crosshair settings are loaded from user settings
        PannableImageLabel._ensure_settings_loaded()
        self.setAlignment(Qt.AlignCenter)
        self.setMouseTracking(True)
        self._drag_start_global = None  # Use global/screen coordinates
        self._scroll_area = None
        self._viewer = None  # Reference to parent viewer
        self._crosshair_enabled = False
        self._mouse_pos = None  # Track mouse position for crosshair
        self._zoom_start_global = None  # For middle-mouse zoom drag
        self._is_zoom_dragging = False
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_crosshair_menu)

    def set_scroll_area(self, scroll_area: QScrollArea):
        """Set the parent scroll area for panning."""
        self._scroll_area = scroll_area

    def set_viewer(self, viewer):
        """Set the parent viewer to notify about pan state."""
        self._viewer = viewer

    def set_crosshair_enabled(self, enabled: bool):
        """Enable or disable crosshair overlay."""
        self._crosshair_enabled = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CrossCursor))
        else:
            self.setCursor(QCursor(Qt.OpenHandCursor))
        self.update()

    def mousePressEvent(self, event: QMouseEvent):
        """Start panning on mouse press, or zooming on middle mouse."""
        if event.button() == Qt.LeftButton and not self._crosshair_enabled:
            # Use global position to avoid jitter from widget movement
            self._drag_start_global = event.globalPosition().toPoint()
            self.setCursor(QCursor(Qt.ClosedHandCursor))
            if self._viewer:
                self._viewer._is_panning = True
            super().mousePressEvent(event)
        elif event.button() == Qt.MiddleButton:
            # Middle mouse button for zoom (ThinkPad trackpoint style)
            # Accept event to prevent scroll area from using it for panning
            self._zoom_start_global = event.globalPosition().toPoint()
            self._is_zoom_dragging = True
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        """Pan the image while dragging, zoom with middle mouse, or update crosshair."""
        # Update mouse position for crosshair
        self._mouse_pos = event.position().toPoint()

        if self._crosshair_enabled:
            self.update()  # Trigger repaint to update crosshair
            super().mouseMoveEvent(event)
        elif self._is_zoom_dragging and self._zoom_start_global and self._viewer:
            # Middle mouse drag for zoom (TrackPoint style)
            current_global = event.globalPosition().toPoint()
            delta_y = current_global.y() - self._zoom_start_global.y()

            # Zoom based on vertical movement: up = zoom in, down = zoom out
            # Use small increments for smooth zooming
            if abs(delta_y) > 5:  # Threshold to avoid tiny movements
                if delta_y < 0:
                    self._viewer.zoom_in()
                else:
                    self._viewer.zoom_out()
                # Reset start position for continuous zooming
                self._zoom_start_global = current_global
            # Accept event to prevent scroll area from panning
            event.accept()
        elif self._drag_start_global and self._scroll_area:
            # Calculate delta using global coordinates (stable during scroll)
            current_global = event.globalPosition().toPoint()
            delta = current_global - self._drag_start_global

            h_bar = self._scroll_area.horizontalScrollBar()
            v_bar = self._scroll_area.verticalScrollBar()
            h_bar.setValue(h_bar.value() - delta.x())
            v_bar.setValue(v_bar.value() - delta.y())

            # Update start position for next move
            self._drag_start_global = current_global
            super().mouseMoveEvent(event)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        """End panning or zooming on mouse release."""
        if event.button() == Qt.LeftButton and not self._crosshair_enabled:
            self._drag_start_global = None
            self.setCursor(QCursor(Qt.OpenHandCursor))
            if self._viewer:
                self._viewer._is_panning = False
            super().mouseReleaseEvent(event)
        elif event.button() == Qt.MiddleButton:
            self._zoom_start_global = None
            self._is_zoom_dragging = False
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        """Clear crosshair when mouse leaves."""
        self._mouse_pos = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        """Paint the image and optional crosshair."""
        super().paintEvent(event)

        if self._crosshair_enabled and self._mouse_pos is not None:
            painter = QPainter(self)

            # Use class-level crosshair settings
            pen = QPen(PannableImageLabel._crosshair_color)
            pen.setStyle(Qt.DashLine)
            pen.setWidth(PannableImageLabel._crosshair_thickness)
            painter.setPen(pen)

            # Draw vertical line
            painter.drawLine(self._mouse_pos.x(), 0, self._mouse_pos.x(), self.height())
            # Draw horizontal line
            painter.drawLine(0, self._mouse_pos.y(), self.width(), self._mouse_pos.y())

            painter.end()

    def _show_crosshair_menu(self, pos):
        """Show context menu for crosshair settings."""
        if not self._crosshair_enabled:
            return

        menu = QMenu(self)

        # Color submenu
        color_menu = menu.addMenu("Crosshair Color")
        colors = [
            ("Red", QColor(255, 0, 0, 180)),
            ("Green", QColor(0, 255, 0, 180)),
            ("Blue", QColor(0, 100, 255, 180)),
            ("Yellow", QColor(255, 255, 0, 180)),
            ("Cyan", QColor(0, 255, 255, 180)),
            ("Magenta", QColor(255, 0, 255, 180)),
            ("White", QColor(255, 255, 255, 200)),
            ("Black", QColor(0, 0, 0, 200)),
        ]
        for name, color in colors:
            action = color_menu.addAction(name)
            action.setData(color)
            if color.rgb() == PannableImageLabel._crosshair_color.rgb():
                action.setCheckable(True)
                action.setChecked(True)
        color_menu.addSeparator()
        custom_color_action = color_menu.addAction("Custom...")

        # Thickness submenu
        thickness_menu = menu.addMenu("Line Thickness")
        for t in [1, 2, 3, 4, 5]:
            action = thickness_menu.addAction(f"{t}px")
            action.setData(t)
            if t == PannableImageLabel._crosshair_thickness:
                action.setCheckable(True)
                action.setChecked(True)

        # Execute menu
        action = menu.exec(self.mapToGlobal(pos))
        if action:
            if action == custom_color_action:
                color = QColorDialog.getColor(
                    PannableImageLabel._crosshair_color,
                    self,
                    "Select Crosshair Color"
                )
                if color.isValid():
                    color.setAlpha(180)
                    PannableImageLabel._crosshair_color = color
                    self._save_crosshair_settings()
                    self.update()
            elif action.parent() == color_menu:
                PannableImageLabel._crosshair_color = action.data()
                self._save_crosshair_settings()
                self.update()
            elif action.parent() == thickness_menu:
                PannableImageLabel._crosshair_thickness = action.data()
                self._save_crosshair_settings()
                self.update()

    def _save_crosshair_settings(self):
        """Save crosshair settings to user settings."""
        settings = get_settings()
        color = PannableImageLabel._crosshair_color
        # Save as hex (without alpha)
        settings.ui.crosshair_color = color.name()  # Returns #rrggbb
        settings.ui.crosshair_thickness = PannableImageLabel._crosshair_thickness
        settings.save()


def _rotate_pixmap(pixmap: QPixmap, coarse: int) -> QPixmap:
    """Apply a known 0/90/180/270 clockwise turn (from vertical-feed recovery)
    to a pixmap instantly. Qt's rotate is clockwise for positive angles, which
    matches process_production.rotate_coarse (verified for 90/180/270). Used so
    a portrait scan shows landscape the moment it loads, before Auto-Align runs.
    """
    if coarse and pixmap is not None and not pixmap.isNull():
        return pixmap.transformed(QTransform().rotate(coarse), Qt.SmoothTransformation)
    return pixmap


class ScrollableImageViewer(QWidget):
    """Image viewer with zoom and pan capabilities."""

    zoom_changed = Signal(int)  # Emits zoom percentage

    def __init__(self, parent=None):
        super().__init__(parent)
        self.original_pixmap = None
        self.zoom_factor = 1.0
        self._is_panning = False  # Track if user is panning
        self._setup_ui()

    def _setup_ui(self):
        """Setup the scrollable image viewer."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Scroll area for panning
        self.scroll_area = ZoomScrollArea()
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        self.scroll_area.setStyleSheet("QScrollArea { background-color: #2d2d2d; }")

        # Image label
        self.image_label = PannableImageLabel()
        self.image_label.set_scroll_area(self.scroll_area)
        self.image_label.set_viewer(self)  # Connect for pan state tracking
        self.image_label.setCursor(QCursor(Qt.OpenHandCursor))
        self.scroll_area.setWidget(self.image_label)

        layout.addWidget(self.scroll_area, 1)

        # Zoom controls (compact - use Ctrl+scroll or middle-drag for smooth zoom)
        zoom_layout = QHBoxLayout()

        self.zoom_fit_btn = QPushButton("Fit")
        self.zoom_fit_btn.clicked.connect(self._zoom_fit)
        zoom_layout.addWidget(self.zoom_fit_btn)

        self.zoom_out_btn = QPushButton("-")
        self.zoom_out_btn.clicked.connect(self._zoom_out)
        zoom_layout.addWidget(self.zoom_out_btn)

        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.clicked.connect(self._zoom_in)
        zoom_layout.addWidget(self.zoom_in_btn)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setMinimumWidth(45)
        zoom_layout.addWidget(self.zoom_label)

        zoom_layout.addStretch()

        layout.addLayout(zoom_layout)

    def set_image(self, path: str, preserve_zoom: bool = False, coarse: int = 0):
        """Load and display an image from file path.

        ``coarse`` is a known 0/90/180/270 clockwise turn from vertical-feed
        recovery, applied instantly (no YOLO) so a portrait scan shows landscape
        right away instead of flashing sideways before Auto-Align refines it.
        """
        if not path or not Path(path).exists():
            self.original_pixmap = None
            self.image_label.clear()
            self.image_label.setText("No image")
            return

        pixmap = QPixmap(path)
        if pixmap.isNull():
            self.original_pixmap = None
            self.image_label.clear()
            self.image_label.setText("Failed to load image")
            return

        # Instant coarse de-rotation so a portrait scan shows landscape at once.
        pixmap = _rotate_pixmap(pixmap, coarse)

        self.original_pixmap = pixmap
        if not preserve_zoom:
            self._zoom_fit()
        else:
            self._update_display()

    def set_pixmap(self, pixmap: QPixmap, preserve_zoom: bool = False):
        """Set a pixmap directly (for combined images)."""
        if pixmap is None or pixmap.isNull():
            self.original_pixmap = None
            self.image_label.clear()
            self.image_label.setText("No image")
            return

        self.original_pixmap = pixmap
        if not preserve_zoom:
            self._zoom_fit()
        else:
            self._update_display()

    def _update_display(self):
        """Update the displayed image based on zoom level."""
        if self.original_pixmap is None:
            return

        new_size = self.original_pixmap.size() * self.zoom_factor
        scaled = self.original_pixmap.scaled(
            new_size,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled)
        self.image_label.resize(scaled.size())

        # Update zoom label
        percent = int(self.zoom_factor * 100)
        self.zoom_label.setText(f"{percent}%")

        self.zoom_changed.emit(percent)

    def _zoom_fit(self):
        """Fit image to viewport."""
        if self.original_pixmap is None:
            return

        viewport_size = self.scroll_area.viewport().size()
        img_size = self.original_pixmap.size()

        # Calculate scale to fit
        scale_w = viewport_size.width() / img_size.width()
        scale_h = viewport_size.height() / img_size.height()
        self.zoom_factor = min(scale_w, scale_h) * 0.95  # 95% to leave margin

        self._update_display()

    def _zoom_in(self):
        """Zoom in by 25%."""
        self.zoom_factor = min(4.0, self.zoom_factor * 1.25)
        self._update_display()

    def _zoom_out(self):
        """Zoom out by 25%."""
        self.zoom_factor = max(0.1, self.zoom_factor / 1.25)
        self._update_display()

    def set_zoom(self, factor: float):
        """Set zoom factor directly."""
        self.zoom_factor = max(0.1, min(4.0, factor))
        self._update_display()

    def wheelEvent(self, event: QWheelEvent):
        """Handle mouse wheel for zooming (Ctrl+wheel or middle button+trackpoint)."""
        # Zoom with Ctrl+wheel or middle mouse button (ThinkPad trackpoint)
        if event.modifiers() == Qt.ControlModifier or event.buttons() & Qt.MiddleButton:
            delta = event.angleDelta().y()
            # Use smaller zoom steps for smoother trackpoint zooming
            if event.buttons() & Qt.MiddleButton:
                # Trackpoint generates many small events, use gentler zoom
                if delta > 0:
                    self.zoom_factor = min(4.0, self.zoom_factor * 1.05)
                elif delta < 0:
                    self.zoom_factor = max(0.1, self.zoom_factor / 1.05)
                self._update_display()
            else:
                # Regular Ctrl+wheel zoom
                if delta > 0:
                    self._zoom_in()
                else:
                    self._zoom_out()
            event.accept()
        else:
            super().wheelEvent(event)

    def resizeEvent(self, event):
        """Handle resize - refit if at fit zoom and not panning."""
        super().resizeEvent(event)
        # Only auto-fit if we're close to fit zoom and not currently panning
        if self.original_pixmap and self.zoom_factor < 1.0 and not self._is_panning:
            self._zoom_fit()

    def set_crosshair_enabled(self, enabled: bool):
        """Enable or disable crosshair overlay on the image."""
        self.image_label.set_crosshair_enabled(enabled)


class ImagePane(QWidget):
    """Simple image pane without zoom controls, for use in synced split view."""

    pan_changed = Signal(float, float)  # Emits scroll position as fraction (0-1)
    zoom_requested = Signal(object, str)  # Emits (self, 'in'|'out') for zoom delegation

    def __init__(self, parent=None):
        super().__init__(parent)
        self.original_pixmap = None
        self.zoom_factor = 1.0
        self._is_panning = False
        self._syncing = False  # Prevent sync loops
        # Take keyboard focus when clicked so Left/Right keep cycling the overlay
        # (handled by PreviewPanel.eventFilter) instead of leaking to whatever
        # widget was last focused (e.g. the gas-pump slider).
        self.setFocusPolicy(Qt.ClickFocus)
        self._setup_ui()

    def _setup_ui(self):
        """Setup the image pane."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Scroll area for panning (no scrollbars - use drag panning only)
        self.scroll_area = ZoomScrollArea()
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setFrameShape(QFrame.NoFrame)
        self.scroll_area.setStyleSheet("QScrollArea { background-color: #2d2d2d; border: none; }")

        # Connect scroll bars for sync
        self.scroll_area.horizontalScrollBar().valueChanged.connect(self._on_scroll_changed)
        self.scroll_area.verticalScrollBar().valueChanged.connect(self._on_scroll_changed)

        # Image label with panning
        self.image_label = PannableImageLabel()
        self.image_label.set_scroll_area(self.scroll_area)
        self.image_label.set_viewer(self)
        self.image_label.setCursor(QCursor(Qt.OpenHandCursor))
        self.scroll_area.setWidget(self.image_label)

        # Keep focus on the ImagePane itself (not the inner scroll area/label) so a
        # click lands focus where the arrow-key overlay cycling is handled.
        self.scroll_area.setFocusPolicy(Qt.NoFocus)
        self.image_label.setFocusPolicy(Qt.NoFocus)

        layout.addWidget(self.scroll_area, 1)

    def _on_scroll_changed(self):
        """Emit pan position when scrolling."""
        if self._syncing:
            return

        h_bar = self.scroll_area.horizontalScrollBar()
        v_bar = self.scroll_area.verticalScrollBar()

        # Calculate position as fraction (0-1)
        h_frac = h_bar.value() / max(1, h_bar.maximum()) if h_bar.maximum() > 0 else 0
        v_frac = v_bar.value() / max(1, v_bar.maximum()) if v_bar.maximum() > 0 else 0

        self.pan_changed.emit(h_frac, v_frac)

    def sync_pan_to(self, h_frac: float, v_frac: float):
        """Sync pan position from another pane."""
        self._syncing = True
        h_bar = self.scroll_area.horizontalScrollBar()
        v_bar = self.scroll_area.verticalScrollBar()

        h_bar.setValue(int(h_frac * h_bar.maximum()))
        v_bar.setValue(int(v_frac * v_bar.maximum()))
        self._syncing = False

    def set_image(self, path: str, coarse: int = 0):
        """Load and display an image. ``coarse`` applies a known vertical-feed
        90-deg turn instantly (no YOLO) so portrait scans show landscape at once."""
        if not path or not Path(path).exists():
            self.original_pixmap = None
            self.image_label.clear()
            self.image_label.setText("No image")
            return

        pixmap = QPixmap(path)
        if pixmap.isNull():
            self.original_pixmap = None
            self.image_label.clear()
            self.image_label.setText("Failed to load")
            return

        self.original_pixmap = _rotate_pixmap(pixmap, coarse)
        self._update_display()

    def set_zoom(self, factor: float):
        """Set zoom factor."""
        self.zoom_factor = max(0.1, min(4.0, factor))
        self._update_display()

    def _update_display(self):
        """Update the displayed image based on zoom level."""
        if self.original_pixmap is None:
            return

        new_size = self.original_pixmap.size() * self.zoom_factor
        scaled = self.original_pixmap.scaled(
            new_size,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled)
        self.image_label.resize(scaled.size())

    def zoom_fit(self):
        """Fit image to viewport."""
        if self.original_pixmap is None:
            return 1.0

        viewport_size = self.scroll_area.viewport().size()
        img_size = self.original_pixmap.size()

        scale_w = viewport_size.width() / img_size.width()
        scale_h = viewport_size.height() / img_size.height()
        self.zoom_factor = min(scale_w, scale_h) * 0.95

        self._update_display()
        return self.zoom_factor

    def wheelEvent(self, event: QWheelEvent):
        """Forward Ctrl+wheel or middle button+wheel to parent for zoom."""
        if event.modifiers() == Qt.ControlModifier or event.buttons() & Qt.MiddleButton:
            # Let parent handle zoom
            event.ignore()
        else:
            super().wheelEvent(event)

    def zoom_in(self):
        """Delegate zoom in request to parent SyncedSplitViewer."""
        self.zoom_requested.emit(self, 'in')

    def zoom_out(self):
        """Delegate zoom out request to parent SyncedSplitViewer."""
        self.zoom_requested.emit(self, 'out')

    def set_crosshair_enabled(self, enabled: bool):
        """Enable or disable crosshair overlay."""
        self.image_label.set_crosshair_enabled(enabled)


class SyncedSplitViewer(QWidget):
    """Split view with two synced image panes and shared zoom controls.

    Supports a sync lock toggle: when locked (default), pan and zoom are
    synchronized between panes. When unlocked, each pane can be
    independently panned/zoomed, with controls targeting the active pane.
    """

    def __init__(self, orientation: Qt.Orientation = Qt.Vertical, parent=None):
        super().__init__(parent)
        self.orientation = orientation
        self.zoom_factor = 1.0
        self._sync_locked = True
        self._active_pane = None  # Set after panes are created
        self._setup_ui()
        self._active_pane = self.front_pane

    def _setup_ui(self):
        """Setup the split viewer."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # Splitter with two image panes - minimal handle for tight spacing
        self.splitter = QSplitter(self.orientation)
        self.splitter.setHandleWidth(4)  # Minimal but still grabbable
        self.splitter.setStyleSheet("""
            QSplitter::handle {
                background-color: #555;
            }
            QSplitter::handle:hover {
                background-color: #888;
            }
        """)

        # Front pane (no labels - minimal gap)
        self.front_pane = ImagePane()
        self.front_pane.pan_changed.connect(self._sync_pan_from_front)
        self.front_pane.zoom_requested.connect(self._on_pane_zoom_requested)
        self.splitter.addWidget(self.front_pane)

        # Back pane
        self.back_pane = ImagePane()
        self.back_pane.pan_changed.connect(self._sync_pan_from_back)
        self.back_pane.zoom_requested.connect(self._on_pane_zoom_requested)
        self.splitter.addWidget(self.back_pane)

        # Install event filter on panes for mouse-enter focus tracking
        self.front_pane.installEventFilter(self)
        self.back_pane.installEventFilter(self)

        # Equal split by default
        self.splitter.setSizes([100, 100])

        layout.addWidget(self.splitter, 1)

        # Shared zoom controls (compact - use Ctrl+scroll or middle-drag for smooth zoom)
        zoom_layout = QHBoxLayout()

        self.zoom_fit_btn = QPushButton("Fit")
        self.zoom_fit_btn.clicked.connect(self._zoom_fit)
        zoom_layout.addWidget(self.zoom_fit_btn)

        self.zoom_out_btn = QPushButton("-")
        self.zoom_out_btn.clicked.connect(self._zoom_out)
        zoom_layout.addWidget(self.zoom_out_btn)

        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.clicked.connect(self._zoom_in)
        zoom_layout.addWidget(self.zoom_in_btn)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setMinimumWidth(45)
        zoom_layout.addWidget(self.zoom_label)

        # Sync lock toggle button
        self.sync_btn = QPushButton("Sync")
        self.sync_btn.setCheckable(True)
        self.sync_btn.setChecked(True)
        self.sync_btn.setToolTip("Lock/unlock pan and zoom sync between panes")
        self.sync_btn.toggled.connect(self._on_sync_toggled)
        self._update_sync_btn_style()
        zoom_layout.addWidget(self.sync_btn)

        zoom_layout.addStretch()

        layout.addLayout(zoom_layout)

    def eventFilter(self, obj, event):
        """Track mouse entering a pane to set it as active, and keep Left/Right
        cycling the overlay when a pane (the overlay area) has keyboard focus."""
        if obj is self.front_pane or obj is self.back_pane:
            if event.type() == QEvent.Enter:
                self._set_active_pane(obj)
            elif event.type() == QEvent.KeyPress and event.modifiers() == Qt.NoModifier:
                key = event.key()
                if key in (Qt.Key_Left, Qt.Key_Right):
                    self._cycle_pattern_overlay(1 if key == Qt.Key_Right else -1)
                    return True  # consume so it doesn't scroll/leak to the slider
        return super().eventFilter(obj, event)

    def _set_active_pane(self, pane):
        """Update the active pane and refresh visual indicators."""
        if pane is self._active_pane:
            return
        self._active_pane = pane
        self._update_pane_borders()
        self._update_zoom_label()

    def _update_pane_borders(self):
        """Update pane border styling based on lock state and active pane."""
        if self._sync_locked:
            # No borders when locked (clean look)
            self.front_pane.setStyleSheet("")
            self.back_pane.setStyleSheet("")
        else:
            # Green border on active, subtle on inactive
            active_style = "ImagePane { border: 2px solid #4CAF50; }"
            inactive_style = "ImagePane { border: 1px solid #444; }"
            if self._active_pane is self.front_pane:
                self.front_pane.setStyleSheet(active_style)
                self.back_pane.setStyleSheet(inactive_style)
            else:
                self.front_pane.setStyleSheet(inactive_style)
                self.back_pane.setStyleSheet(active_style)

    def _update_sync_btn_style(self):
        """Update sync button appearance based on checked state."""
        if self.sync_btn.isChecked():
            self.sync_btn.setStyleSheet(
                "QPushButton { background-color: #4CAF50; color: white; "
                "border: 1px solid #388E3C; border-radius: 3px; padding: 2px 8px; }"
                "QPushButton:hover { background-color: #66BB6A; }"
            )
        else:
            self.sync_btn.setStyleSheet("")

    def _update_zoom_label(self):
        """Update the zoom label to reflect the active pane's zoom."""
        if self._sync_locked:
            percent = int(self.zoom_factor * 100)
        else:
            pane = self._active_pane or self.front_pane
            percent = int(pane.zoom_factor * 100)
        self.zoom_label.setText(f"{percent}%")

    def _on_sync_toggled(self, checked):
        """Handle sync button toggle."""
        self._sync_locked = checked
        self._update_sync_btn_style()
        self._update_pane_borders()

        if checked:
            # Re-locking: sync the non-active pane to match the active pane
            active = self._active_pane or self.front_pane
            other = self.back_pane if active is self.front_pane else self.front_pane
            self.zoom_factor = active.zoom_factor
            other.set_zoom(self.zoom_factor)
            # Sync pan position from active to other
            h_bar = active.scroll_area.horizontalScrollBar()
            v_bar = active.scroll_area.verticalScrollBar()
            h_frac = h_bar.value() / max(1, h_bar.maximum()) if h_bar.maximum() > 0 else 0
            v_frac = v_bar.value() / max(1, v_bar.maximum()) if v_bar.maximum() > 0 else 0
            other.sync_pan_to(h_frac, v_frac)

        self._update_zoom_label()

    def _on_pane_zoom_requested(self, pane, direction):
        """Handle zoom request from a pane (middle-mouse drag)."""
        if not self._sync_locked:
            self._set_active_pane(pane)
        if direction == 'in':
            self._zoom_in()
        else:
            self._zoom_out()

    def set_images(self, front_path: str, back_path: str, preserve_zoom: bool = False,
                   front_coarse: int = 0, back_coarse: int = 0):
        """Set both images. front_coarse/back_coarse apply each side's known
        vertical-feed turn instantly so portrait scans show landscape at once."""
        self.front_pane.set_image(front_path, coarse=front_coarse)
        self.back_pane.set_image(back_path, coarse=back_coarse)
        if not preserve_zoom:
            self._zoom_fit()
        else:
            self._update_zoom()

    def _sync_pan_from_front(self, h_frac: float, v_frac: float):
        """Sync back pane to front pane's pan position."""
        if self._sync_locked:
            self.back_pane.sync_pan_to(h_frac, v_frac)

    def _sync_pan_from_back(self, h_frac: float, v_frac: float):
        """Sync front pane to back pane's pan position."""
        if self._sync_locked:
            self.front_pane.sync_pan_to(h_frac, v_frac)

    def _update_zoom(self):
        """Apply current zoom to panes based on lock state."""
        if self._sync_locked:
            self.front_pane.set_zoom(self.zoom_factor)
            self.back_pane.set_zoom(self.zoom_factor)
        else:
            pane = self._active_pane or self.front_pane
            pane.set_zoom(pane.zoom_factor)

        self._update_zoom_label()

    def _zoom_fit(self):
        """Fit images to viewport(s)."""
        if self._sync_locked:
            # Get the smaller fit factor from both panes
            front_factor = self.front_pane.zoom_fit()
            back_factor = self.back_pane.zoom_fit()
            # Use the smaller factor so both fit
            self.zoom_factor = min(front_factor, back_factor) if front_factor and back_factor else 1.0
            self._update_zoom()
        else:
            pane = self._active_pane or self.front_pane
            pane.zoom_fit()
            self._update_zoom_label()

    def _zoom_in(self):
        """Zoom in by 25%."""
        if self._sync_locked:
            self.zoom_factor = min(4.0, self.zoom_factor * 1.25)
            self._update_zoom()
        else:
            pane = self._active_pane or self.front_pane
            pane.zoom_factor = min(4.0, pane.zoom_factor * 1.25)
            pane._update_display()
            self._update_zoom_label()

    def _zoom_out(self):
        """Zoom out by 25%."""
        if self._sync_locked:
            self.zoom_factor = max(0.1, self.zoom_factor / 1.25)
            self._update_zoom()
        else:
            pane = self._active_pane or self.front_pane
            pane.zoom_factor = max(0.1, pane.zoom_factor / 1.25)
            pane._update_display()
            self._update_zoom_label()

    def wheelEvent(self, event: QWheelEvent):
        """Handle Ctrl+wheel or middle button+wheel for zoom."""
        if event.modifiers() == Qt.ControlModifier or event.buttons() & Qt.MiddleButton:
            # When unlocked, detect which pane the cursor is over
            if not self._sync_locked:
                pos = event.position().toPoint()
                global_pos = self.mapToGlobal(pos)
                for pane in (self.front_pane, self.back_pane):
                    pane_rect = pane.rect()
                    pane_topleft = pane.mapToGlobal(pane_rect.topLeft())
                    pane_global_rect = pane_rect.translated(pane_topleft)
                    if pane_global_rect.contains(global_pos):
                        self._set_active_pane(pane)
                        break

            delta = event.angleDelta().y()
            # Use smaller zoom steps for trackpoint
            if event.buttons() & Qt.MiddleButton:
                if self._sync_locked:
                    if delta > 0:
                        self.zoom_factor = min(4.0, self.zoom_factor * 1.05)
                    elif delta < 0:
                        self.zoom_factor = max(0.1, self.zoom_factor / 1.05)
                    self._update_zoom()
                else:
                    pane = self._active_pane or self.front_pane
                    if delta > 0:
                        pane.zoom_factor = min(4.0, pane.zoom_factor * 1.05)
                    elif delta < 0:
                        pane.zoom_factor = max(0.1, pane.zoom_factor / 1.05)
                    pane._update_display()
                    self._update_zoom_label()
            else:
                if delta > 0:
                    self._zoom_in()
                else:
                    self._zoom_out()
            event.accept()
        else:
            super().wheelEvent(event)

    def set_crosshair_enabled(self, enabled: bool):
        """Enable or disable crosshair overlay on both panes."""
        self.front_pane.set_crosshair_enabled(enabled)
        self.back_pane.set_crosshair_enabled(enabled)


class ClickableLabel(QLabel):
    """A QLabel that emits a signal when clicked."""

    clicked = Signal()

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class ImageLabel(QLabel):
    """Simple label for small images like serial region.
    Left-click: cycle through pattern overlays
    Left-click hold: show pattern selection menu
    Right-click: rotate 180°
    """

    # Signal emitted when user selects/cycles a pattern
    pattern_selected = Signal(str)  # pattern name or "__all__" or "__gas_pump__" or "__none__"

    # Long press threshold in milliseconds
    LONG_PRESS_MS = 400

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 60)
        self.original_pixmap = None
        self.is_rotated = False
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Left-click: cycle overlays | Hold left-click: menu | Right-click: flip 180°")
        self._matched_patterns = []  # List of (internal_name, display_name) tuples
        # Patterns this bill matched but that declare Overlay: none (nothing to
        # draw on the digits). Shown greyed/read-only in the menu so they're
        # discoverable -- NOT added to the click-cycle. (internal, display) tuples.
        self._excluded_patterns = []
        self._current_pattern_index = 0  # For cycling: 0=lowest-tier pattern, then gas_pump, then none (last)

        # For long-press detection
        self._right_press_time = None
        self._left_press_pos = None
        from PySide6.QtCore import QTimer
        self._long_press_timer = QTimer(self)
        self._long_press_timer.setSingleShot(True)
        self._long_press_timer.timeout.connect(self._on_long_press)

    def set_matched_patterns(self, patterns: list):
        """Set the list of matched patterns for context menu.

        Args:
            patterns: List of (internal_name, display_name) tuples
        """
        # Filter out GAS_PUMP pattern since __gas_pump__ already provides that functionality
        # with the interactive threshold slider
        self._matched_patterns = [
            (name, display) for name, display in (patterns or [])
            if name != "GAS_PUMP"
        ]
        self._current_pattern_index = 0  # Reset to lowest-tier pattern when patterns change

    def set_excluded_patterns(self, patterns: list):
        """Set the matched-but-non-overlay patterns (shown greyed in the menu).

        Args:
            patterns: List of (internal_name, display_name) tuples.
        """
        self._excluded_patterns = [
            (name, display) for name, display in (patterns or [])
            if name != "GAS_PUMP"
        ]

    def _get_cycle_options(self):
        """Get the list of internal pattern names to cycle through."""
        # Order: lowest-tier overlay first -> ... -> No Overlay (last) -> (wrap).
        # _matched_patterns arrives tier-sorted (rarest first) from
        # _split_overlay_patterns and already includes the __gas_pump__ overlay
        # ranked by its own tier.
        options = [name for name, _ in self._matched_patterns]
        options.append("__none__")
        return options

    def _cycle_next(self):
        """Cycle to the next pattern overlay option."""
        options = self._get_cycle_options()
        self._current_pattern_index = (self._current_pattern_index + 1) % len(options)
        selected = options[self._current_pattern_index]
        self.pattern_selected.emit(selected)

    def _on_long_press(self):
        """Show context menu on long press."""
        if self._left_press_pos is not None:
            self._show_context_menu(self._left_press_pos)
            self._left_press_pos = None  # Prevent cycle on release

    def _show_context_menu(self, pos):
        """Show context menu for pattern overlay selection."""
        from PySide6.QtWidgets import QMenu
        menu = QMenu(self)

        # Cyclable overlays in tier order. Gas Pump is included here as
        # __gas_pump__ (ranked by its own tier), not pinned to the top.
        for internal_name, display_name in self._matched_patterns:
            action = menu.addAction(display_name)
            action.setData(internal_name)

        # Matched-but-no-overlay patterns (e.g. STAR, SEAL_SHIFT): shown greyed
        # and non-selectable so it's clear the bill DID match them -- they're just
        # excluded from the overlay because there's nothing to draw on the digits.
        # This is discoverability only; they never enter the click-cycle.
        if self._excluded_patterns:
            menu.addSeparator()
            for _internal_name, display_name in self._excluded_patterns:
                action = menu.addAction(f"{display_name} — no overlay")
                action.setEnabled(False)

        menu.addSeparator()

        # Add "No Overlay" option
        none_action = menu.addAction("No Overlay")
        none_action.setData("__none__")

        # Show menu and handle selection
        action = menu.exec(self.mapToGlobal(pos))
        if action:
            # Update current index to match selection
            options = self._get_cycle_options()
            selected = action.data()
            if selected in options:
                self._current_pattern_index = options.index(selected)
            self.pattern_selected.emit(selected)

    def set_image(self, path: str):
        """Load and display an image."""
        if not path or not Path(path).exists():
            self.clear()
            self.setText("No image")
            return

        pixmap = QPixmap(path)
        if pixmap.isNull():
            self.clear()
            self.setText("Failed to load image")
            return

        self.original_pixmap = pixmap
        self.is_rotated = False  # Reset rotation when new image loaded
        self._update_display()

    def set_pixmap(self, pixmap: QPixmap):
        """Set a pixmap directly."""
        if pixmap is None or pixmap.isNull():
            self.clear()
            return
        self.original_pixmap = pixmap
        self.is_rotated = False  # Reset rotation when new image loaded
        self._update_display()

    def _update_display(self):
        """Update the displayed image scaled to fit."""
        if self.original_pixmap is None:
            return

        pixmap = self.original_pixmap

        # Apply 180° rotation if toggled
        if self.is_rotated:
            transform = QTransform()
            transform.rotate(180)
            pixmap = pixmap.transformed(transform, Qt.SmoothTransformation)

        scaled = pixmap.scaled(
            self.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.setPixmap(scaled)

    def mousePressEvent(self, event):
        """Handle click to toggle 180° rotation or start left-click detection for patterns."""
        if event.button() == Qt.RightButton and self.original_pixmap:
            # Right click: rotate 180°
            self.is_rotated = not self.is_rotated
            self._update_display()
        elif event.button() == Qt.LeftButton:
            # Left click: start long press detection for pattern menu
            self._left_press_pos = event.pos()
            self._long_press_timer.start(self.LONG_PRESS_MS)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        """Handle left-click release - cycle patterns if it was a quick click."""
        if event.button() == Qt.LeftButton:
            self._long_press_timer.stop()
            # If pos is still set, it was a quick click (not long press)
            if self._left_press_pos is not None:
                self._cycle_next()
                self._left_press_pos = None
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event):
        """Handle resize to update image scaling."""
        super().resizeEvent(event)
        if self.original_pixmap:
            self._update_display()


class PreviewPanel(QWidget):
    """Panel showing bill preview and correction interface."""

    # Signals
    prev_requested = Signal()  # Request to navigate to previous bill
    next_requested = Signal()  # Request to navigate to next bill
    align_requested = Signal(str)  # Request alignment for image path
    px_dev_updated = Signal(int, float)  # (position, fresh_px_dev) - emitted when viewing a bill
    crop_requested = Signal()  # Request to crop the current bill
    overlay_colors_requested = Signal()  # Request to open the Overlay Colors tool

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_result: Optional[dict] = None
        self.pattern_engine = PatternEngine()
        self._current_front_file = ""
        self._current_back_file = ""
        # Preserved zoom/pan state for navigation
        self._preserved_zoom: Optional[float] = None
        self._preserved_scroll_h: Optional[float] = None  # as fraction 0-1
        self._preserved_scroll_v: Optional[float] = None  # as fraction 0-1
        self._aligned_front_pixmap: Optional[QPixmap] = None  # Cache for aligned front image
        self._aligned_back_pixmap: Optional[QPixmap] = None  # Cache for aligned back image
        self._is_showing_aligned = False
        self._batch_processing_active = False  # Skip heavy ops during batch processing
        self._auto_align_enabled = True  # Auto-align images when selected
        self._setup_ui()

    def _setup_ui(self):
        """Setup the UI layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Image preview area - custom header instead of QGroupBox
        preview_container = QWidget()
        preview_layout = QVBoxLayout(preview_container)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(4)

        # Header row: "Bill Preview" | view buttons | spacer | nav buttons
        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)

        title_label = QLabel("Bill Preview")
        title_label.setStyleSheet("font-weight: bold;")
        header_layout.addWidget(title_label)

        header_layout.addSpacing(10)

        # View mode buttons
        self.view_buttons = []
        # Labels are short (shortcut lives in the tooltip) so the row fits narrow
        # screens; the numeric/letter shortcuts still work via QShortcut.
        view_modes = [
            ("Front", "front", "View front of bill (1)"),
            ("Back", "back", "View back of bill (2)"),
            ("Stitched", "stitched", "View front and back stitched together (3)"),
            ("Split V", "split_v", "View front and back side by side vertically (4)"),
            ("Split H", "split_h", "View front and back side by side horizontally (5)"),
        ]
        _compact = "QPushButton{padding:3px 7px;}"  # keep the button row narrow
        for label, mode, tooltip in view_modes:
            btn = QPushButton(label)
            btn.setToolTip(tooltip)
            btn.setCheckable(True)
            btn.setStyleSheet(_compact)
            btn.clicked.connect(lambda checked, m=mode: self._on_view_mode_clicked(m))
            header_layout.addWidget(btn)
            self.view_buttons.append((btn, mode))

        # Select "Front" by default
        self.view_buttons[0][0].setChecked(True)
        self._current_view_mode = "front"
        # Instant vertical-feed display turns for the current bill (front/back);
        # applied to every view so portrait scans never flash sideways.
        self._front_coarse = 0
        self._back_coarse = 0

        header_layout.addSpacing(15)

        # Tool buttons
        self.align_btn = QPushButton("Auto-Align")
        self.align_btn.setToolTip("Toggle auto-alignment using YOLO bill detection (A)")
        self.align_btn.setCheckable(True)
        self.align_btn.setChecked(self._auto_align_enabled)
        self.align_btn.setStyleSheet("""
            QPushButton {
                font-weight: bold;
                padding: 3px 7px;
            }
            QPushButton:checked {
                background-color: #4CAF50;
                color: white;
            }
        """)
        self.align_btn.clicked.connect(self._on_align_toggled)
        header_layout.addWidget(self.align_btn)

        self.crosshair_btn = QPushButton("Crosshair")
        self.crosshair_btn.setStyleSheet(_compact)
        self.crosshair_btn.setToolTip("Toggle crosshair overlay for alignment checking (X)")
        self.crosshair_btn.setCheckable(True)
        self.crosshair_btn.clicked.connect(self._on_crosshair_toggled)
        header_layout.addWidget(self.crosshair_btn)

        self._crosshair_active = False

        self.crop_btn = QPushButton("Crop")
        self.crop_btn.setStyleSheet(_compact)
        self.crop_btn.setToolTip("Generate crops for current bill (C)")
        self.crop_btn.clicked.connect(self.crop_requested.emit)
        header_layout.addWidget(self.crop_btn)

        self.magnifier_btn = QPushButton("Plates")
        self.magnifier_btn.setStyleSheet(_compact)
        self.magnifier_btn.setToolTip("Toggle plate magnifier for mule comparison (M)")
        self.magnifier_btn.clicked.connect(self.show_plate_magnifier)
        header_layout.addWidget(self.magnifier_btn)

        header_layout.addStretch()

        # Navigation buttons
        self.prev_btn = QPushButton("Prev")
        self.prev_btn.setStyleSheet(_compact)
        self.prev_btn.setToolTip("Previous bill (Page Up / P)")
        self.prev_btn.clicked.connect(self.prev_requested.emit)
        header_layout.addWidget(self.prev_btn)

        self.next_btn = QPushButton("Next")
        self.next_btn.setStyleSheet(_compact)
        self.next_btn.setToolTip("Next bill (Page Down / N)")
        self.next_btn.clicked.connect(self.next_requested.emit)
        header_layout.addWidget(self.next_btn)

        preview_layout.addLayout(header_layout)

        # Stacked widget to hold all view modes
        self.view_stack = QStackedWidget()

        # === Front view (index 0) ===
        self.front_viewer = ScrollableImageViewer()
        self.view_stack.addWidget(self.front_viewer)

        # === Back view (index 1) ===
        self.back_viewer = ScrollableImageViewer()
        self.view_stack.addWidget(self.back_viewer)

        # === Stitched view (index 2) ===
        self.combined_viewer = ScrollableImageViewer()
        self.view_stack.addWidget(self.combined_viewer)

        # === Split Vertical view (index 3) ===
        self.split_v_viewer = SyncedSplitViewer(Qt.Vertical)
        self.view_stack.addWidget(self.split_v_viewer)

        # === Split Horizontal view (index 4) ===
        self.split_h_viewer = SyncedSplitViewer(Qt.Horizontal)
        self.view_stack.addWidget(self.split_h_viewer)

        # === Watch-mode page (index 5): takes over the preview while collecting
        # scans, since the app isn't usable until the batch is filed + processed.
        self.watch_page = QWidget()
        _wl = QVBoxLayout(self.watch_page)
        _wl.setAlignment(Qt.AlignCenter)
        _wl.setSpacing(6)
        self._watch_head = QLabel("Collecting scans")
        self._watch_head.setAlignment(Qt.AlignCenter)
        self._watch_head.setStyleSheet("font-size: 15px; color: #2a82da; letter-spacing: 1px;")
        self.watch_count_label = QLabel("0")
        self.watch_count_label.setAlignment(Qt.AlignCenter)
        self.watch_count_label.setStyleSheet("font-size: 72px; font-weight: bold; color: #2a82da;")
        self.watch_sub_label = QLabel("bills scanned")
        self.watch_sub_label.setAlignment(Qt.AlignCenter)
        self.watch_sub_label.setStyleSheet("font-size: 16px; color: gray;")
        self.watch_scan_label = QLabel("0 scans (front & back)")
        self.watch_scan_label.setAlignment(Qt.AlignCenter)
        self.watch_scan_label.setStyleSheet("font-size: 12px; color: gray;")
        self._watch_msg = QLabel(
            "Feed your whole strap through the scanner — as many passes as you "
            "need.\nWhen it's all through, click Stop to file and process the strap.")
        self._watch_msg.setAlignment(Qt.AlignCenter)
        self._watch_msg.setWordWrap(True)
        self._watch_msg.setStyleSheet("font-size: 14px; margin-top: 22px; max-width: 460px;")
        for _w in (self._watch_head, self.watch_count_label, self.watch_sub_label,
                   self.watch_scan_label, self._watch_msg):
            _wl.addWidget(_w)
        self.view_stack.addWidget(self.watch_page)
        self._watch_page_index = self.view_stack.count() - 1
        self._pre_watch_index = 0

        preview_layout.addWidget(self.view_stack, 1)

        # Serial region images (toggleable via View menu)
        # Shows both serial number regions side by side with bounding boxes
        # Plus a control bar below for color, overlay toggle, and threshold
        self.serial_frame = QFrame()
        serial_main_layout = QVBoxLayout(self.serial_frame)
        serial_main_layout.setContentsMargins(0, 0, 0, 0)
        serial_main_layout.setSpacing(4)

        # Top row: label and two serial images
        serial_images_layout = QHBoxLayout()
        serial_images_layout.setSpacing(8)

        serial_label = QLabel("Serials:")
        serial_images_layout.addWidget(serial_label)

        # Two serial region images (2x zoomed) with pattern mode label between
        self.serial_image_1 = ImageLabel()
        # Modest min width so the results/preview divider has real travel -- two
        # serial images sit side by side, so a large min here made the preview
        # side ~750px wide and the splitter barely moved. They stretch to fill.
        self.serial_image_1.setMinimumSize(170, 80)
        self.serial_image_1.setMaximumHeight(120)
        self.serial_image_1.pattern_selected.connect(self._on_pattern_overlay_selected)
        serial_images_layout.addWidget(self.serial_image_1, 1)

        # Pattern mode label (between the two serial images) - clickable to cycle
        self.pattern_mode_label = ClickableLabel("Gas Pump")
        self.pattern_mode_label.setAlignment(Qt.AlignCenter)
        self.pattern_mode_label.setStyleSheet("""
            QLabel {
                color: #000;
                font-size: 9pt;
                padding: 2px 4px;
                background: #f0f0f0;
                border-radius: 3px;
            }
            QLabel:hover {
                background: #e0e0e0;
            }
        """)
        self.pattern_mode_label.setMinimumWidth(80)
        # Grow with the name up to a sensible cap, then WRAP rather than truncate,
        # so long display names ("True Flipper/Rotator", "3 Digit Bookend"...) stay
        # fully readable instead of being cut off.
        self.pattern_mode_label.setMaximumWidth(200)
        self.pattern_mode_label.setWordWrap(True)
        self.pattern_mode_label.setToolTip("Click to cycle through pattern overlays")
        # Nothing to cycle until a bill is shown (it read "Gas Pump" on an empty
        # window). _update_overlay_label shows it; clear() hides it again.
        self.pattern_mode_label.setVisible(False)
        self.pattern_mode_label.clicked.connect(self._cycle_pattern_overlay)
        serial_images_layout.addWidget(self.pattern_mode_label)

        self.serial_image_2 = ImageLabel()
        self.serial_image_2.setMinimumSize(170, 80)
        self.serial_image_2.setMaximumHeight(120)
        self.serial_image_2.pattern_selected.connect(self._on_pattern_overlay_selected)
        serial_images_layout.addWidget(self.serial_image_2, 1)

        # Pattern overlay filter: "__gas_pump__", specific pattern, or "__none__"
        # _pattern_overlay_filter is what is rendered for the CURRENT bill;
        # _sticky_overlay is the user's last explicit choice, re-applied to each
        # new bill when that bill also has the pattern (so it can be scanned down
        # the list). None means no explicit choice yet, so each bill defaults to
        # its lowest-tier pattern (see _sync_overlay_to_bill).
        self._pattern_overlay_filter = "__none__"
        self._sticky_overlay = None

        serial_main_layout.addLayout(serial_images_layout)

        # Bottom row: control bar
        control_bar = QHBoxLayout()
        control_bar.setSpacing(12)

        # Overlay palette editor -- retune the pattern-overlay colors (eyestrain).
        self.overlay_colors_btn = QPushButton("Overlay Colors…")
        self.overlay_colors_btn.setToolTip("Retune the overlay palette colors (e.g. darken orange, lighten blue)")
        self.overlay_colors_btn.clicked.connect(lambda: self.overlay_colors_requested.emit())
        control_bar.addWidget(self.overlay_colors_btn)

        control_bar.addSpacing(20)

        # Pattern overlay checkbox - load saved state from settings
        settings = get_settings()
        self.pattern_overlay_checkbox = QCheckBox("Pattern Overlay")
        self.pattern_overlay_checkbox.setToolTip(
            "Show colored boxes around digits:\n"
            "• Gas pump: green=normal, red=shifted\n"
            "• Flipper: purple outline\n"
            "• Binary: blue outline\n"
            "• Radar: orange pairs\n"
            "• And more..."
        )
        self.pattern_overlay_checkbox.setChecked(settings.ui.gas_pump_overlay_enabled)
        self.pattern_overlay_checkbox.toggled.connect(self._on_pattern_overlay_toggled)
        control_bar.addWidget(self.pattern_overlay_checkbox)

        control_bar.addSpacing(20)

        # Threshold slider with label and value display
        gp_tooltip = (
            "Gas Pump threshold — how far a digit must sit above or below the\n"
            "others (in pixels) before the bill is flagged as a Gas Pump.\n\n"
            "• Lower = more sensitive: catches slight shifts, but more false hits\n"
            "   (e.g. from a slightly crooked scan).\n"
            "• Higher = stricter: only clearly shifted digits are flagged.\n\n"
            "Dragging it switches the overlay to Gas Pump so you can see the effect.\n"
            "Click Re-classify to apply the new threshold to this bill's results."
        )
        threshold_label = QLabel("Gas Pump Threshold:")
        threshold_label.setToolTip(gp_tooltip)
        control_bar.addWidget(threshold_label)

        # Read initial value from pattern config
        initial_threshold = self.pattern_engine.get_gas_pump_threshold()
        self._gas_pump_threshold = initial_threshold

        self.gp_threshold_slider = QSlider(Qt.Horizontal)
        self.gp_threshold_slider.setMinimum(5)   # 0.5 px
        self.gp_threshold_slider.setMaximum(100)  # 10.0 px
        self.gp_threshold_slider.setValue(int(initial_threshold * 10))
        self.gp_threshold_slider.setSingleStep(1)  # 0.1 px per step
        self.gp_threshold_slider.setPageStep(2)    # Click on track: 0.2 px
        # Drag-adjusted only: don't take keyboard focus, or a click near it would
        # hijack Left/Right (which cycle overlays) to nudge the threshold instead.
        self.gp_threshold_slider.setFocusPolicy(Qt.NoFocus)
        self.gp_threshold_slider.setMinimumWidth(150)
        self.gp_threshold_slider.setToolTip(gp_tooltip)
        self.gp_threshold_slider.valueChanged.connect(self._on_gp_threshold_changed)
        control_bar.addWidget(self.gp_threshold_slider)

        self.gp_threshold_value_label = QLabel(f"{initial_threshold:.1f} px")
        self.gp_threshold_value_label.setMinimumWidth(45)
        self.gp_threshold_value_label.setToolTip(gp_tooltip)
        control_bar.addWidget(self.gp_threshold_value_label)

        control_bar.addStretch()

        self._pattern_overlay_enabled = settings.ui.gas_pump_overlay_enabled
        serial_main_layout.addLayout(control_bar)

        preview_layout.addWidget(self.serial_frame)

        # Zoom tip
        zoom_tip = QLabel("Tip: Ctrl+Scroll to zoom, drag to pan")
        zoom_tip.setStyleSheet("color: gray;")
        preview_layout.addWidget(zoom_tip)

        # Details section (toggleable via View menu)
        self.details_group = QGroupBox("Bill Details")
        details_layout = QGridLayout(self.details_group)

        # Serial number
        details_layout.addWidget(QLabel("Serial:"), 0, 0)
        self.serial_label = QLabel("-")
        self.serial_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.serial_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        details_layout.addWidget(self.serial_label, 0, 1)

        # Patterns with Re-classify button
        details_layout.addWidget(QLabel("Patterns:"), 1, 0)
        patterns_layout = QHBoxLayout()
        patterns_layout.setContentsMargins(0, 0, 0, 0)
        patterns_layout.setSpacing(8)
        self.patterns_label = QLabel("-")
        self.patterns_label.setWordWrap(True)
        self.patterns_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        # The whole Bill Details block is inside a scroll area (details_scroll),
        # so let the match list expand naturally here -- overflow scrolls together
        # with the rest of Details rather than in a tiny nested box.
        patterns_layout.addWidget(self.patterns_label, 1)
        self.reclassify_btn = QPushButton("Re-classify")
        self.reclassify_btn.setToolTip("Re-run pattern matching with current patterns (useful after adding new patterns)")
        # No width cap -- 80px clipped the text to "e-classi". Let it size to fit;
        # keep it from stretching so it stays compact next to the patterns list.
        self.reclassify_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.reclassify_btn.clicked.connect(self._on_reclassify)
        patterns_layout.addWidget(self.reclassify_btn, 0, Qt.AlignTop)
        patterns_widget = QWidget()
        patterns_widget.setLayout(patterns_layout)
        details_layout.addWidget(patterns_widget, 1, 1)

        # Rarity/Odds
        details_layout.addWidget(QLabel("Rarity:"), 2, 0)
        self.odds_label = QLabel("-")
        self.odds_label.setWordWrap(True)
        self.odds_label.setStyleSheet("color: #1976D2; font-weight: bold;")
        details_layout.addWidget(self.odds_label, 2, 1)

        # Price Range
        details_layout.addWidget(QLabel("Est. Price:"), 3, 0)
        self.price_label = QLabel("-")
        self.price_label.setWordWrap(True)
        self.price_label.setStyleSheet("color: #2e7d32; font-weight: bold;")
        details_layout.addWidget(self.price_label, 3, 1)

        # Confidence
        details_layout.addWidget(QLabel("Confidence:"), 4, 0)
        self.confidence_label = QLabel("-")
        details_layout.addWidget(self.confidence_label, 4, 1)

        # Status
        details_layout.addWidget(QLabel("Status:"), 5, 0)
        self.status_label = QLabel("-")
        details_layout.addWidget(self.status_label, 5, 1)

        # File info
        details_layout.addWidget(QLabel("File:"), 6, 0)
        self.file_label = QLabel("-")
        self.file_label.setWordWrap(True)
        details_layout.addWidget(self.file_label, 6, 1)

        # Wrap Bill Details in a scroll area so the block has a SMALL minimum
        # height regardless of content. A QGroupBox's effective minimum is the max
        # of its own minimum and its layout's minimum, so a bill with many matches
        # (tall Rarity/Price lists) would otherwise force the splitter open and
        # steal height from the preview. Inside a scroll area the minimum stays
        # small and tall content scrolls within its slice instead of growing.
        self.details_scroll = QScrollArea()
        self.details_scroll.setWidgetResizable(True)
        self.details_scroll.setFrameShape(QScrollArea.NoFrame)
        self.details_scroll.setWidget(self.details_group)
        self.details_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.details_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.details_scroll.setMinimumHeight(0)

        # Preview (+ serial) and Details live in a vertical splitter so the
        # divider between them is user-draggable (drag Details down to a sliver)
        # and, crucially, the split holds its pixel sizes as you arrow through
        # bills -- the preview no longer jumps when a bill's Details block grows
        # or shrinks (many matches, wrapped Rarity/Price/File lines).
        self.content_splitter = QSplitter(Qt.Vertical)
        self.content_splitter.addWidget(preview_container)
        self.content_splitter.addWidget(self.details_scroll)
        # Preview absorbs any resize growth; Details keeps whatever height the
        # user dragged it to. Details is collapsible to a sliver; preview is not.
        self.content_splitter.setStretchFactor(0, 1)
        self.content_splitter.setStretchFactor(1, 0)
        self.content_splitter.setCollapsible(0, False)
        self.content_splitter.setCollapsible(1, True)
        self.content_splitter.setSizes([650, 220])
        layout.addWidget(self.content_splitter, 1)

    def show_watch_overlay(self):
        """Take over the preview area with the watch-mode page (remembers the
        current view so it can be restored on stop)."""
        cur = self.view_stack.currentIndex()
        if cur != self._watch_page_index:
            self._pre_watch_index = cur
        try:
            from dollar_detective.debug_logger import dlog
            dlog("view.overlay_show", which="watch", captured_pre_watch_index=self._pre_watch_index,
                 current_view_mode=getattr(self, "_current_view_mode", "?"), cur=cur)
        except Exception:
            pass
        self._watch_head.setText("Collecting scans")
        # Reset the sub-line style (the processing overlay recolors it green).
        self.watch_scan_label.setStyleSheet("font-size: 12px; color: gray;")
        self.set_watch_count(0)
        self.view_stack.setCurrentIndex(self._watch_page_index)

    def set_watch_count(self, n: int):
        """Update the watch page from a SCAN count. Shows bills (a duplex scan is
        2 images = 1 bill) prominently, with the raw scan count below."""
        bills = n // 2
        self.watch_count_label.setText(str(bills))
        self.watch_sub_label.setText("bill scanned" if bills == 1 else "bills scanned")
        self.watch_scan_label.setText(f"{n} scan{'s' if n != 1 else ''} (front & back)")

    def hide_watch_overlay(self):
        """Restore the normal preview view after watching/processing stops.

        Restore the view the user actually chose (the mode the buttons show), NOT
        the stack index captured when the overlay opened. The captured index could
        be Front (0) if the overlay opened before the saved view mode had been
        applied to the stack -- which made processing snap back to Front while the
        Split H button stayed selected (confirmed on the FIL's machine)."""
        _m2i = {"front": 0, "back": 1, "stitched": 2, "split_v": 3, "split_h": 4}
        idx = _m2i.get(getattr(self, "_current_view_mode", "front"), 0)
        stale = getattr(self, "_pre_watch_index", 0)
        try:
            from dollar_detective.debug_logger import dlog
            dlog("view.overlay_hide", restore_index=idx,
                 current_view_mode=getattr(self, "_current_view_mode", "?"),
                 pre_watch_index=stale, corrected=(stale != idx))
        except Exception:
            pass
        self.view_stack.setCurrentIndex(idx)

    def show_processing_overlay(self, first_run_init: bool = False):
        """Reuse the overlay page during a manual Process run: images aren't ready
        until the batch finishes, so take over the preview with a big live count
        instead of leaving a stale bill on screen.

        ``first_run_init`` (first Process after an install/update) replaces the
        heading/message with a one-time notice that the GPU engine is initializing,
        so the ~90s cold model-load reads as expected setup rather than a hang. The
        first real progress update (set_processing_progress) overwrites it."""
        cur = self.view_stack.currentIndex()
        if cur != self._watch_page_index:
            self._pre_watch_index = cur
        try:
            from dollar_detective.debug_logger import dlog
            dlog("view.overlay_show", which="processing", captured_pre_watch_index=self._pre_watch_index,
                 current_view_mode=getattr(self, "_current_view_mode", "?"), cur=cur,
                 first_run_init=first_run_init)
        except Exception:
            pass
        if first_run_init:
            self._watch_head.setText("Initializing GPU engine")
            self.watch_count_label.setText("…")
            self.watch_sub_label.setText("first run after update")
            self._watch_msg.setText(
                "Preparing the GPU engine on the first run after an install or update.\n"
                "This one-time step can take up to a minute or so — later runs are fast.")
        else:
            self._watch_head.setText("Processing")
            self.watch_count_label.setText("0")
            self.watch_sub_label.setText("bills processed")
            self._watch_msg.setText(
                "Reading serials and matching patterns…\n"
                "Bill images appear here when the batch finishes.")
        self.watch_scan_label.setText("")
        # Fancy tally stands out: bigger + fancy-green (vs the small gray scan line).
        self.watch_scan_label.setStyleSheet(
            "font-size: 22px; font-weight: bold; color: #4caf50;")
        self.view_stack.setCurrentIndex(self._watch_page_index)

    def set_processing_progress(self, current: int, total: int, fancy: int,
                                head: Optional[str] = None, sub: Optional[str] = None):
        """Update the processing overlay's big count + fancy tally.

        ``head``/``sub`` name the current step (e.g. verifying vs processing) so
        the count restarting between phases doesn't look like a second run. When
        omitted, the existing heading is kept and the default 'bills processed'
        sub-line is used."""
        if head is not None:
            self._watch_head.setText(head)
        self.watch_count_label.setText(f"{current} / {total}" if total else str(current))
        if sub is not None:
            self.watch_sub_label.setText(sub)
        else:
            self.watch_sub_label.setText("bill processed" if current == 1 else "bills processed")
        self.watch_scan_label.setText(
            f"{fancy} fancy found so far" if fancy else "")

    def set_live_progress(self, scans_in: int, processed: int, fancy: int):
        """Live-scan overlay: the big number stays the bills collected so far, with
        a prominent 'X processed · Y fancy' line so the user can SEE that live
        processing has kicked in (rather than only the status bar showing it)."""
        bills = scans_in // 2
        self._watch_head.setText("Scanning (live)")
        self.watch_count_label.setText(str(bills))
        self.watch_sub_label.setText("bill scanned" if bills == 1 else "bills scanned")
        line = f"{processed} processed"
        if fancy:
            line += f"   ·   {fancy} fancy"
        self.watch_scan_label.setText(line)
        # Stand out (bold + fancy-green) so it reads as active work, not the gray
        # "N scans" collecting line.
        self.watch_scan_label.setStyleSheet(
            "font-size: 18px; font-weight: bold; color: #4caf50;")

    def _on_view_mode_clicked(self, mode: str):
        """Handle view mode button click."""
        # Update button states
        for btn, btn_mode in self.view_buttons:
            btn.setChecked(btn_mode == mode)

        self._current_view_mode = mode

        # Remember the chosen view mode so the app reopens in it next time.
        try:
            s = get_settings()
            if s.ui.view_mode != mode:
                s.ui.view_mode = mode
                s.save()
        except Exception:
            pass

        # Map mode to stack index
        mode_to_index = {
            "front": 0,
            "back": 1,
            "stitched": 2,
            "split_v": 3,
            "split_h": 4,
        }
        index = mode_to_index.get(mode, 0)
        self.view_stack.setCurrentIndex(index)
        try:
            from dollar_detective.debug_logger import dlog
            dlog("view.mode_set", mode=mode, index=index)
        except Exception:
            pass

        # Refresh views when switching modes
        # Use aligned images if we're currently showing aligned view
        if self._is_showing_aligned and self._aligned_front_pixmap:
            self._refresh_aligned_views()
        elif mode == "stitched":
            self._update_combined_view()
        elif mode in ("split_v", "split_h"):
            self._update_split_views()

    def _update_split_views(self, preserve_zoom: bool = False):
        """Update split viewers with current images."""
        self.split_v_viewer.set_images(self._current_front_file, self._current_back_file,
                                        preserve_zoom=preserve_zoom,
                                        front_coarse=self._front_coarse, back_coarse=self._back_coarse)
        self.split_h_viewer.set_images(self._current_front_file, self._current_back_file,
                                       preserve_zoom=preserve_zoom,
                                       front_coarse=self._front_coarse, back_coarse=self._back_coarse)

    def _create_combined_pixmap(self, front_path: str, back_path: str) -> Optional[QPixmap]:
        """Create a combined pixmap with front on top, back on bottom, edge-to-edge."""
        front_pixmap = None
        back_pixmap = None

        # Load front image (instant vertical-feed de-rotation, like the other views)
        if front_path and Path(front_path).exists():
            front_pixmap = _rotate_pixmap(QPixmap(front_path), self._front_coarse)
            if front_pixmap.isNull():
                front_pixmap = None

        # Load back image
        if back_path and Path(back_path).exists():
            back_pixmap = _rotate_pixmap(QPixmap(back_path), self._back_coarse)
            if back_pixmap.isNull():
                back_pixmap = None

        # Handle cases
        if front_pixmap is None and back_pixmap is None:
            return None
        if front_pixmap is None:
            return back_pixmap
        if back_pixmap is None:
            return front_pixmap

        # Both images exist - combine them
        # Scale back image to match front image width for seamless stitching
        if back_pixmap.width() != front_pixmap.width():
            back_pixmap = back_pixmap.scaledToWidth(
                front_pixmap.width(),
                Qt.SmoothTransformation
            )

        # Create combined image
        combined_height = front_pixmap.height() + back_pixmap.height()
        combined_width = front_pixmap.width()

        combined = QPixmap(combined_width, combined_height)
        combined.fill(Qt.transparent)

        painter = QPainter(combined)
        # Draw front at top
        painter.drawPixmap(0, 0, front_pixmap)
        # Draw back directly below (no gap)
        painter.drawPixmap(0, front_pixmap.height(), back_pixmap)
        painter.end()

        return combined

    def _update_combined_view(self, preserve_zoom: bool = False):
        """Update the combined view with stitched front+back image."""
        combined = self._create_combined_pixmap(
            self._current_front_file,
            self._current_back_file
        )
        if combined:
            self.combined_viewer.set_pixmap(combined, preserve_zoom=preserve_zoom)
        else:
            self.combined_viewer.set_pixmap(None)

    def set_batch_processing_active(self, active: bool):
        """Set whether batch processing is active. Skips heavy YOLO ops when True."""
        was_active = self._batch_processing_active
        self._batch_processing_active = active
        # Clear cache when processing ends so next view gets fresh data
        if not active and hasattr(self, '_serial_crop_cache'):
            self._serial_crop_cache.clear()
        # When processing ends, refresh the current result to load images
        if was_active and not active and self.current_result:
            self.show_bill(self.current_result)

    def set_processor(self, processor):
        """Set an existing processor to avoid re-loading YOLO model.

        Call this after processing completes to reuse the already-loaded
        processor for preview operations instead of loading it again.
        """
        self._processor = processor

    def _generate_serial_region_crops(self, image_path: str, zoom: float = 2.0) -> tuple:
        """Generate cropped serial region images with bounding boxes drawn.

        Uses YOLO to detect serial_number boxes on the ALIGNED image and returns
        cropped images with bounding boxes drawn around the detected regions.

        Uses caching to avoid re-running YOLO alignment when just changing colors
        or toggling overlays on the same bill.

        Skips generation during batch processing to keep GUI responsive.

        Args:
            image_path: Path to the front bill image
            zoom: Zoom factor for the crops (default 2.0 for 2x zoom)

        Returns:
            tuple: (list of QPixmap, max_deviation float)
                   max_deviation is the fresh pixel deviation for gas pump detection
        """
        if not image_path or not Path(image_path).exists():
            return [], 0.0

        # Skip heavy YOLO operations during batch processing to keep GUI responsive
        if self._batch_processing_active:
            return [], 0.0

        try:
            # Import processor lazily to avoid circular imports
            from dollar_detective.process_production import ProductionProcessor

            # Use cached processor if available, otherwise create one
            if not hasattr(self, '_processor'):
                self._processor = None

            if self._processor is None:
                # Find best.pt model
                model_path = Path(__file__).parent.parent / 'best.pt'
                if model_path.exists():
                    self._processor = ProductionProcessor(str(model_path))
                else:
                    return []

            # Check cache - reuse aligned image and serial boxes if same file
            cache_key = image_path
            if not hasattr(self, '_serial_crop_cache'):
                self._serial_crop_cache = {}

            if cache_key in self._serial_crop_cache:
                # Use cached data
                cached = self._serial_crop_cache[cache_key]
                img = cached['aligned_img']
                serial_boxes = cached['serial_boxes']
            else:
                # Align the image first so serial crops are properly oriented
                aligned_img, info = self._processor.align_for_preview(Path(image_path))
                if aligned_img is None:
                    # Fall back to original if alignment fails
                    img = cv2.imread(image_path)
                    if img is None:
                        return []
                else:
                    img = aligned_img

                # Run YOLO on the aligned image to find serial_number boxes
                results = self._processor.yolo_model(img, verbose=False, conf=0.3)

                serial_boxes = []
                serial_class_id = self._processor.YOLO_CLASSES.get('serial_number', 7)

                for r in results:
                    for box in r.boxes:
                        if hasattr(box, 'cls') and box.cls is not None:
                            cls_id = int(box.cls[0])
                            if cls_id == serial_class_id:
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                conf = float(box.conf[0])
                                serial_boxes.append((x1, y1, x2, y2, conf))

                # Sort by y descending (bottom first) so bottom-left serial shows on left
                serial_boxes.sort(key=lambda b: (-b[1], b[0]))

                # Cache the result (only keep one entry to avoid memory bloat)
                self._serial_crop_cache.clear()
                self._serial_crop_cache[cache_key] = {
                    'aligned_img': img,
                    'serial_boxes': serial_boxes
                }

            if not serial_boxes:
                return [], 0.0

            pixmaps = []
            max_deviation = 0.0
            h, w = img.shape[:2]

            for x1, y1, x2, y2, conf in serial_boxes[:2]:  # Max 2 regions
                # Add padding around the box
                padding = 15
                crop_x1 = max(0, x1 - padding)
                crop_y1 = max(0, y1 - padding)
                crop_x2 = min(w, x2 + padding)
                crop_y2 = min(h, y2 + padding)

                # Crop the region (before zoom, for gas pump analysis)
                crop = img[crop_y1:crop_y2, crop_x1:crop_x2].copy()

                # Get the tight serial crop (without padding) for gas pump analysis
                tight_crop = img[y1:y2, x1:x2]

                # Always analyze for gas pump to get fresh max_deviation
                gp_result = self._processor.analyze_gas_pump_digits(tight_crop)
                max_deviation = max(max_deviation, gp_result.get('max_deviation', 0.0))

                # Apply zoom before drawing (for sharper bounding box)
                if zoom != 1.0:
                    crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)

                # Draw pattern / gas-pump overlay (shared with the crop
                # pipeline so the saved overlay crop matches the preview exactly)
                if self._pattern_overlay_enabled:
                    overlay_filter = getattr(self, '_pattern_overlay_filter', '__gas_pump__')

                    matched_patterns = []
                    if self.current_result:
                        fancy_types_str = self.current_result.get('fancy_types', '')
                        if fancy_types_str:
                            matched_patterns = [p.strip() for p in fancy_types_str.split(',')]

                    serial = self.current_result.get('serial', '') if self.current_result else ''

                    # Capture the return: the overlay may grow the crop upward to
                    # give nested connector arcs headroom (see draw_serial_overlay).
                    crop = draw_serial_overlay(
                        crop,
                        gp_result['digit_boxes'],
                        zoom=zoom,
                        overlay_filter=overlay_filter,
                        serial=serial,
                        matched_patterns=matched_patterns,
                        pattern_engine=self.pattern_engine,
                        gas_pump_threshold=self._gas_pump_threshold,
                        tight_box_rel=(x1 - crop_x1, y1 - crop_y1, x2 - crop_x1, y2 - crop_y1),
                    )

                # Convert to QPixmap
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                h_crop, w_crop, ch = rgb.shape
                bytes_per_line = ch * w_crop
                qimg = QImage(rgb.data, w_crop, h_crop, bytes_per_line, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(qimg.copy())  # copy() to own the data
                pixmaps.append(pixmap)

            return pixmaps, max_deviation

        except Exception as e:
            # This swallowed a per-platform cv2 error that made whole overlays
            # (notably year-note group boxes) render nothing. Log it so the
            # cause is visible instead of silently returning no crops.
            dlog("serial_overlay.render_error", error=f"{type(e).__name__}: {e}")
            print(f"Error generating serial crops: {e}")
            return [], 0.0

    def _extract_plate_regions(self, zoom: float = 2.0) -> tuple:
        """Extract front and back plate regions at specified zoom for mule comparison.

        Uses YOLO to detect plate regions on aligned front and back images.

        Args:
            zoom: Zoom factor for the extracted regions (default 2.0 for 200%)

        Returns:
            tuple: (front_pixmap, back_pixmap) - either can be None if not detected
        """
        if not self._current_front_file or not Path(self._current_front_file).exists():
            return None, None

        try:
            # Import processor lazily to avoid circular imports
            from dollar_detective.process_production import ProductionProcessor

            # Use cached processor if available, otherwise create one
            if not hasattr(self, '_processor'):
                self._processor = None

            if self._processor is None:
                # Find best.pt model
                model_path = Path(__file__).parent.parent / 'best.pt'
                if model_path.exists():
                    self._processor = ProductionProcessor(str(model_path))
                else:
                    return None, None

            front_pixmap = None
            back_pixmap = None

            # Get aligned images
            aligned_front, _ = self._processor.align_for_preview(Path(self._current_front_file))
            if aligned_front is None:
                aligned_front = cv2.imread(self._current_front_file)

            aligned_back = None
            if self._current_back_file and Path(self._current_back_file).exists():
                # Align the back INDEPENDENTLY so a vertically-fed back is
                # de-rotated to landscape and flipped upright via its own
                # back-plate (mirroring the front's rotation would leave it
                # sideways). Falls back to the raw image if alignment fails.
                aligned_back, _ = self._processor.align_for_preview(Path(self._current_back_file))
                if aligned_back is None:
                    aligned_back = cv2.imread(self._current_back_file)

            # Extract front plate from front image
            if aligned_front is not None:
                front_detections = self._processor._detect_all_objects(aligned_front, conf=0.3)
                front_plate_boxes = front_detections.get('front_plate', [])

                if front_plate_boxes:
                    # Get best detection
                    best_box = max(front_plate_boxes, key=lambda b: b[4])
                    x1, y1, x2, y2, conf = best_box

                    # Add padding
                    h, w = aligned_front.shape[:2]
                    padding = 10
                    crop_x1 = max(0, x1 - padding)
                    crop_y1 = max(0, y1 - padding)
                    crop_x2 = min(w, x2 + padding)
                    crop_y2 = min(h, y2 + padding)

                    # Crop and zoom
                    crop = aligned_front[crop_y1:crop_y2, crop_x1:crop_x2].copy()
                    if zoom != 1.0:
                        crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)

                    # Convert to QPixmap
                    front_pixmap = self._cv2_to_qpixmap(crop)

            # Extract back plate from back image
            if aligned_back is not None:
                back_detections = self._processor._detect_all_objects(aligned_back, conf=0.3)
                back_plate_boxes = back_detections.get('back_plate', [])

                if back_plate_boxes:
                    # Get best detection
                    best_box = max(back_plate_boxes, key=lambda b: b[4])
                    x1, y1, x2, y2, conf = best_box

                    # Add padding
                    h, w = aligned_back.shape[:2]
                    padding = 10
                    crop_x1 = max(0, x1 - padding)
                    crop_y1 = max(0, y1 - padding)
                    crop_x2 = min(w, x2 + padding)
                    crop_y2 = min(h, y2 + padding)

                    # Crop and zoom
                    crop = aligned_back[crop_y1:crop_y2, crop_x1:crop_x2].copy()
                    if zoom != 1.0:
                        crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)

                    # Convert to QPixmap
                    back_pixmap = self._cv2_to_qpixmap(crop)

            return front_pixmap, back_pixmap

        except Exception as e:
            print(f"Error extracting plate regions: {e}")
            return None, None

    def _cv2_to_qpixmap(self, cv2_img) -> QPixmap:
        """Convert OpenCV BGR image to QPixmap.

        Args:
            cv2_img: OpenCV image in BGR format

        Returns:
            QPixmap
        """
        h, w, ch = cv2_img.shape
        bytes_per_line = ch * w
        # Convert BGR to RGB for Qt
        rgb_img = cv2_img[:, :, ::-1].copy()
        q_img = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(q_img)

    def show_plate_magnifier(self):
        """Toggle the plate magnifier popup for mule comparison.

        Extracts front and back plate regions at 200% zoom and displays
        them side-by-side in a popup dialog. Press 'm' again to close.
        """
        # Toggle off if already showing
        if hasattr(self, '_plate_magnifier_dialog') and self._plate_magnifier_dialog is not None:
            if self._plate_magnifier_dialog.isVisible():
                self._plate_magnifier_dialog.close()
                self._plate_magnifier_dialog = None
                return

        if not self.current_result:
            return

        # Check if processor is available
        if not hasattr(self, '_processor') or self._processor is None:
            # Try to create processor lazily
            model_path = Path(__file__).parent.parent / 'best.pt'
            if not model_path.exists():
                # Can't show magnifier without model
                return

        # Extract plate regions
        front_pixmap, back_pixmap = self._extract_plate_regions(zoom=2.0)

        # Show the dialog
        from .plate_magnifier_dialog import PlateMagnifierDialog
        self._plate_magnifier_dialog = PlateMagnifierDialog(front_pixmap, back_pixmap, parent=self)
        # Clear reference when dialog is closed by any means
        self._plate_magnifier_dialog.finished.connect(self._on_plate_magnifier_closed)
        self._plate_magnifier_dialog.show()

    def _on_plate_magnifier_closed(self):
        """Clear plate magnifier dialog reference when closed."""
        self._plate_magnifier_dialog = None

    def _save_zoom_pan_state(self):
        """Save the current zoom and pan state from the active viewer."""
        viewer = self._get_active_viewer()
        if viewer is None:
            return

        # Get zoom factor
        if hasattr(viewer, 'zoom_factor'):
            self._preserved_zoom = viewer.zoom_factor
        elif hasattr(viewer, 'front_pane'):
            # Split viewer
            self._preserved_zoom = viewer.zoom_factor

        # Get scroll position as fraction (0-1)
        scroll_area = None
        if hasattr(viewer, 'scroll_area'):
            scroll_area = viewer.scroll_area
        elif hasattr(viewer, 'front_pane'):
            scroll_area = viewer.front_pane.scroll_area

        if scroll_area:
            h_bar = scroll_area.horizontalScrollBar()
            v_bar = scroll_area.verticalScrollBar()
            self._preserved_scroll_h = h_bar.value() / max(1, h_bar.maximum()) if h_bar.maximum() > 0 else 0.5
            self._preserved_scroll_v = v_bar.value() / max(1, v_bar.maximum()) if v_bar.maximum() > 0 else 0.5

    def _restore_zoom_pan_state(self):
        """Restore the saved zoom and pan state to the active viewer."""
        if self._preserved_zoom is None:
            return

        viewer = self._get_active_viewer()
        if viewer is None:
            return

        # Restore zoom
        if hasattr(viewer, 'set_zoom'):
            viewer.set_zoom(self._preserved_zoom)
            viewer._update_display()
        elif hasattr(viewer, '_update_zoom'):
            viewer.zoom_factor = self._preserved_zoom
            viewer._update_zoom()

        # Restore scroll position after a brief delay to ensure layout is complete
        from PySide6.QtCore import QTimer
        QTimer.singleShot(10, self._apply_preserved_scroll)

    def _apply_preserved_scroll(self):
        """Apply preserved scroll position after layout update."""
        if self._preserved_scroll_h is None or self._preserved_scroll_v is None:
            return

        viewer = self._get_active_viewer()
        if viewer is None:
            return

        scroll_area = None
        if hasattr(viewer, 'scroll_area'):
            scroll_area = viewer.scroll_area
        elif hasattr(viewer, 'front_pane'):
            scroll_area = viewer.front_pane.scroll_area

        if scroll_area:
            h_bar = scroll_area.horizontalScrollBar()
            v_bar = scroll_area.verticalScrollBar()
            h_bar.setValue(int(self._preserved_scroll_h * h_bar.maximum()))
            v_bar.setValue(int(self._preserved_scroll_v * v_bar.maximum()))

    def clear_preserved_state(self):
        """Clear the preserved zoom/pan state (e.g., when user resets view)."""
        self._preserved_zoom = None
        self._preserved_scroll_h = None
        self._preserved_scroll_v = None

    def clear(self):
        """Clear the preview panel, resetting all viewers and labels."""
        # Clear current result
        self.current_result = None
        self._current_front_file = ""
        self._current_back_file = ""
        self._aligned_front_pixmap = None
        self._aligned_back_pixmap = None
        self._is_showing_aligned = False

        # Clear serial crop cache
        if hasattr(self, '_serial_crop_cache'):
            self._serial_crop_cache.clear()

        # Clear all image viewers
        self.front_viewer.set_image("")
        self.back_viewer.set_image("")
        self.combined_viewer.set_pixmap(None)
        self.split_v_viewer.set_images("", "")
        self.split_h_viewer.set_images("", "")
        self.serial_image_1.clear()
        self.serial_image_2.clear()
        self.pattern_mode_label.setVisible(False)

        # Reset all Bill Details labels
        self.serial_label.setText("-")
        self.patterns_label.setText("-")
        self.odds_label.setText("-")
        self.price_label.setText("-")
        self.confidence_label.setText("-")
        self.status_label.setText("-")
        self.file_label.setText("-")

        # Clear preserved zoom/pan state
        self.clear_preserved_state()

    def reload_pattern_engine(self):
        """Reload the pattern engine to pick up changes from Pattern Manager."""
        self.pattern_engine.reload()

    def _pattern_shows_overlay(self, name: str) -> bool:
        """Whether a pattern should appear in the serial-overlay picker.

        Patterns whose header declares "Overlay: none" (STAR, SEAL_SHIFT, low-run,
        etc.) still match and show in results, but have nothing useful to draw on
        the digits, so they're kept out of the overlay cycle/menu."""
        try:
            info = self.pattern_engine.lua_patterns.get(name)
            return getattr(info, 'show_overlay', True) if info is not None else True
        except Exception:
            return True

    def _pattern_tier(self, name: str) -> int:
        """Tier for a pattern, used to order overlays lowest (rarest) first.

        Lower tier = rarer. Missing/unknown tiers sort last so real matches
        lead the cycle. The __gas_pump__ overlay is ranked by the GAS_PUMP
        pattern's own tier, so it cycles like any other pattern rather than
        sitting in a fixed slot. See _split_overlay_patterns / _get_cycle_options.
        """
        if name == "__gas_pump__":
            name = "GAS_PUMP"
        try:
            info = self.pattern_engine.get_pattern_info(name)
            tier = info.get('tier') if info else None
            return tier if isinstance(tier, int) else 99
        except Exception:
            return 99

    def _split_overlay_patterns(self, names):
        """Split matched pattern names into (cyclable, excluded) tuple-lists.

        cyclable = patterns that draw a serial overlay (feed the click-cycle),
        sorted by tier (lowest/rarest first) so the cycle -- and each bill's
        default overlay -- starts on the lowest-tier pattern.
        excluded = matched patterns with Overlay: none (STAR, SEAL_SHIFT, ...),
        shown greyed in the menu for discoverability. Both are lists of
        (internal_name, display_name) tuples.
        """
        # A real gas-pump hit means the bill tripped the threshold, i.e. GAS_PUMP
        # is among the matched names. Only then does Gas Pump earn its tier rank.
        gas_pump_hit = any(n == "GAS_PUMP" for n in names)

        cyclable, excluded = [], []
        for name in names:
            if not name or name == "GAS_PUMP":
                # GAS_PUMP is injected below as the always-available
                # __gas_pump__ overlay so it's ranked once.
                continue
            entry = (name, self._format_pattern_with_library(name))
            (cyclable if self._pattern_shows_overlay(name) else excluded).append(entry)
        # Gas Pump joins the overlay cycle only when THIS bill actually trips the
        # threshold (Ed review: don't show "Gas Pump" in the window when there's no
        # hit). The threshold slider stays visible regardless, and nudging it shows
        # the gas-pump overlay live (see _on_gp_threshold_changed), so a borderline
        # box can still be revealed -- lowering past a real deviation also makes
        # GAS_PUMP a match, which re-adds it here on the next classify.
        if gas_pump_hit:
            cyclable.append(("__gas_pump__", "Gas Pump (deviation)"))

        def _sort_key(entry):
            # __gas_pump__ is only present on a real hit now, so rank it by its
            # (user-tunable) tier like any other pattern.
            return self._pattern_tier(entry[0])

        # Stable sort keeps the original (comma) order within a tier.
        cyclable.sort(key=_sort_key)
        return cyclable, excluded

    def _format_pattern_with_library(self, name: str) -> str:
        """Format a pattern name as 'Display Name (library)'."""
        info = self.pattern_engine.get_pattern_info(name)
        if info:
            display = info.get('display_name', name)
            library = info.get('library', '')
            if library:
                return f"{display} ({library})"
            return display
        return name

    def _format_patterns_display(self, patterns_str: str) -> str:
        """Convert comma-separated pattern names to display names with library."""
        if not patterns_str:
            return "None"
        names = [p.strip() for p in patterns_str.split(',')]
        display_parts = [self._format_pattern_with_library(name) for name in names if name]
        return ', '.join(display_parts) if display_parts else "None"

    def show_bill(self, result: dict):
        """Display a bill result."""
        # Save current zoom/pan state BEFORE loading new images
        has_previous = self.current_result is not None
        if has_previous:
            self._save_zoom_pan_state()

        # Reset aligned state when switching bills
        self._aligned_front_pixmap = None
        self._aligned_back_pixmap = None
        self._is_showing_aligned = False

        self.current_result = result

        # Store file paths for combined view
        self._current_front_file = result.get('front_file', '')
        self._current_back_file = result.get('back_file', '')
        has_back = self._current_back_file and Path(self._current_back_file).exists()

        # Skip expensive image loading during batch processing to avoid slowing down processing
        if self._batch_processing_active:
            # Just update text labels, skip image loading
            self._update_details_only(result, has_back)
            return

        # Determine if we should preserve zoom (only when navigating, not first load)
        preserve = has_previous and self._preserved_zoom is not None

        # Update front and back views. Apply the known vertical-feed turn
        # instantly so a portrait scan shows landscape immediately, before
        # Auto-Align runs (kills the brief sideways flash while arrowing).
        # Front: fold the 180 seal-flip into the coarse turn so a flipped front
        # also lands upright instantly. (Back's turn already includes its flip.)
        # Stored on self so every view (front/back, split, stitched) rotates the
        # same way -- the visible view may be any of them.
        self._front_coarse = (result.get('front_align_coarse', 0)
                              + (180 if result.get('front_align_flipped') else 0)) % 360
        self._back_coarse = result.get('back_align_coarse', 0)
        self.front_viewer.set_image(self._current_front_file, preserve_zoom=preserve, coarse=self._front_coarse)
        self.back_viewer.set_image(self._current_back_file, preserve_zoom=preserve, coarse=self._back_coarse)

        # Update stitched view
        self._update_combined_view(preserve_zoom=preserve)

        # Update split views
        self._update_split_views(preserve_zoom=preserve)

        # Restore zoom/pan state after loading
        if preserve:
            self._restore_zoom_pan_state()

        # Update Back button to indicate if back exists
        back_btn = self.view_buttons[1][0]
        if has_back:
            back_btn.setText("Back")
            back_btn.setEnabled(True)
        else:
            back_btn.setText("Back (none)")
            back_btn.setEnabled(False)

        # Generate serial region crops on-demand (only if serial view is visible)
        if self.serial_frame.isVisible():
            # Update matched patterns for context menu (list of (internal_name, display_name) tuples)
            fancy_types_str = result.get('fancy_types', '')
            names = [p.strip() for p in fancy_types_str.split(',')] if fancy_types_str else []
            matched_patterns, excluded_patterns = self._split_overlay_patterns(names)
            for widget in (self.serial_image_1, self.serial_image_2):
                widget.set_matched_patterns(matched_patterns)
                widget.set_excluded_patterns(excluded_patterns)

            # Reconcile the overlay (filter + label + cycler index) with THIS bill
            # so the label doesn't stay stuck on a pattern the new bill lacks.
            self._sync_overlay_to_bill([name for name, _ in matched_patterns])

            serial_crops, fresh_px_dev = self._generate_serial_region_crops(self._current_front_file)
            if len(serial_crops) >= 1:
                self.serial_image_1.set_pixmap(serial_crops[0])
            else:
                self.serial_image_1.clear()
                self.serial_image_1.setText("No serial")

            if len(serial_crops) >= 2:
                self.serial_image_2.set_pixmap(serial_crops[1])
            else:
                self.serial_image_2.clear()
                if len(serial_crops) == 0:
                    self.serial_image_2.setText("detected")
                else:
                    self.serial_image_2.setText("")

            # Note: We no longer emit px_dev_updated here to avoid sorting jumps
            # The processing-time value is kept in the results list

        # Update details
        serial = result.get('serial', '')
        if result.get('corrected'):
            serial += " (corrected)"
        self.serial_label.setText(serial or "-")

        patterns = result.get('fancy_types', '')
        self.patterns_label.setText(self._format_patterns_display(patterns))

        # Look up odds and price for matched patterns
        odds_parts = []
        price_parts = []
        if patterns:
            pattern_names = [p.strip() for p in patterns.split(',')]
            for name in pattern_names:
                info = self.pattern_engine.get_pattern_info(name)
                if info:
                    label = self._format_pattern_with_library(name)
                    if 'odds' in info:
                        odds_parts.append(f"{label}: {info['odds']}")
                    if 'price_range' in info:
                        price_parts.append(f"{label}: {info['price_range']}")
        if odds_parts:
            self.odds_label.setText('\n'.join(odds_parts))
        else:
            self.odds_label.setText("-")
        if price_parts:
            self.price_label.setText('\n'.join(price_parts))
        else:
            self.price_label.setText("-")

        conf = result.get('confidence', 0)
        self.confidence_label.setText(f"{conf}" if conf else "-")

        # Status
        status_parts = []
        if result.get('is_fancy'):
            status_parts.append("Fancy")
        if result.get('needs_review'):
            status_parts.append("Needs Review")
        if result.get('error'):
            status_parts.append(f"Error: {result['error']}")
        self.status_label.setText(', '.join(status_parts) if status_parts else "OK")

        self.file_label.setText(self._current_front_file or "-")

        # Update plate magnifier if it's open
        if hasattr(self, '_plate_magnifier_dialog') and self._plate_magnifier_dialog is not None:
            if self._plate_magnifier_dialog.isVisible():
                front_pixmap, back_pixmap = self._extract_plate_regions(zoom=2.0)
                self._plate_magnifier_dialog.update_plates(front_pixmap, back_pixmap)

        # Auto-align if enabled and we have a processor ready
        if self._auto_align_enabled and self._current_front_file:
            # Use a short delay to let the UI update first
            from PySide6.QtCore import QTimer
            QTimer.singleShot(50, lambda: self.align_requested.emit(self._current_front_file))

    def _on_reclassify(self):
        """Re-run pattern classification on the current bill with current patterns."""
        if not self.current_result:
            return

        serial = self.current_result.get('serial', '')
        if not serial:
            return

        # Re-classify using the pattern engine with plate metadata
        metadata = {
            'baseline_variance': float(self.current_result.get('baseline_variance', 0)),
            'gas_pump_threshold': self.pattern_engine.get_gas_pump_threshold(),
            'seal_x': float(self.current_result.get('seal_x', 0)),
            'seal_y': float(self.current_result.get('seal_y', 0)),
            'series_year': self.current_result.get('series_year', ''),
            'front_plate': self.current_result.get('front_plate', ''),
            'back_plate': self.current_result.get('back_plate', ''),
        }
        matches = self.pattern_engine.classify_simple(serial, metadata)

        # Update the result
        new_fancy_types = ', '.join(matches) if matches else ''
        self.current_result['fancy_types'] = new_fancy_types
        self.current_result['is_fancy'] = len(matches) > 0

        # Update the patterns label
        self.patterns_label.setText(self._format_patterns_display(new_fancy_types))

        # Update odds and price
        odds_parts = []
        price_parts = []
        for name in matches:
            info = self.pattern_engine.get_pattern_info(name)
            if info:
                label = self._format_pattern_with_library(name)
                if info.get('odds'):
                    odds_parts.append(f"{label}: {info['odds']}")
                if info.get('price_range'):
                    price_parts.append(f"{label}: {info['price_range']}")
        self.odds_label.setText('\n'.join(odds_parts) if odds_parts else "-")
        self.price_label.setText('\n'.join(price_parts) if price_parts else "-")

        # Update status
        status_parts = []
        if self.current_result.get('is_fancy'):
            status_parts.append("Fancy")
        if self.current_result.get('needs_review'):
            status_parts.append("Needs Review")
        self.status_label.setText(', '.join(status_parts) if status_parts else "OK")

        # Update matched patterns for overlay cycling. Split off Overlay: none
        # patterns so they don't re-enter the cycle after a re-classify -- they
        # show greyed in the menu instead (matching the show_bill path).
        matched_tuples, excluded_tuples = self._split_overlay_patterns(matches)
        for widget in (self.serial_image_1, self.serial_image_2):
            widget.set_matched_patterns(matched_tuples)
            widget.set_excluded_patterns(excluded_tuples)

        # Refresh serial region crops to show updated overlays
        if self.serial_frame.isVisible() and self._current_front_file:
            serial_crops, _ = self._generate_serial_region_crops(self._current_front_file)
            if len(serial_crops) >= 1:
                self.serial_image_1.set_pixmap(serial_crops[0])
            if len(serial_crops) >= 2:
                self.serial_image_2.set_pixmap(serial_crops[1])

    def _update_details_only(self, result: dict, has_back: bool):
        """Update only the text details, skip image loading. Used during batch processing."""
        # Update Back button to indicate if back exists
        back_btn = self.view_buttons[1][0]
        if has_back:
            back_btn.setText("Back")
            back_btn.setEnabled(True)
        else:
            back_btn.setText("Back (none)")
            back_btn.setEnabled(False)

        # Update details text
        serial = result.get('serial', '')
        if result.get('corrected'):
            serial += " (corrected)"
        self.serial_label.setText(serial or "-")

        patterns = result.get('fancy_types', '')
        self.patterns_label.setText(self._format_patterns_display(patterns))

        # Look up odds and price for matched patterns
        odds_parts = []
        price_parts = []
        if patterns:
            pattern_names = [p.strip() for p in patterns.split(',')]
            for name in pattern_names:
                info = self.pattern_engine.get_pattern_info(name)
                if info:
                    label = self._format_pattern_with_library(name)
                    if 'odds' in info:
                        odds_parts.append(f"{label}: {info['odds']}")
                    if 'price_range' in info:
                        price_parts.append(f"{label}: {info['price_range']}")
        if odds_parts:
            self.odds_label.setText('\n'.join(odds_parts))
        else:
            self.odds_label.setText("-")
        if price_parts:
            self.price_label.setText('\n'.join(price_parts))
        else:
            self.price_label.setText("-")

        conf = result.get('confidence', 0)
        self.confidence_label.setText(f"{conf}" if conf else "-")

        # Status
        status_parts = []
        if result.get('is_fancy'):
            status_parts.append("Fancy")
        if result.get('needs_review'):
            status_parts.append("Needs Review")
        if result.get('error'):
            status_parts.append(f"Error: {result['error']}")
        self.status_label.setText(', '.join(status_parts) if status_parts else "OK")

        self.file_label.setText(self._current_front_file or "-")

        # Show placeholder in image viewers
        self.front_viewer.image_label.setText("Processing... click after completion to view")
        self.serial_image_1.setText("Processing...")
        self.serial_image_2.setText("")

    def set_serial_region_visible(self, visible: bool):
        """Show or hide the serial region panel."""
        self.serial_frame.setVisible(visible)

        # Generate crops when enabling the view (if we have a bill displayed)
        if visible and self._current_front_file:
            serial_crops, fresh_px_dev = self._generate_serial_region_crops(self._current_front_file)
            if len(serial_crops) >= 1:
                self.serial_image_1.set_pixmap(serial_crops[0])
            else:
                self.serial_image_1.clear()
                self.serial_image_1.setText("No serial")

            if len(serial_crops) >= 2:
                self.serial_image_2.set_pixmap(serial_crops[1])
            else:
                self.serial_image_2.clear()
                if len(serial_crops) == 0:
                    self.serial_image_2.setText("detected")
                else:
                    self.serial_image_2.setText("")

            # Note: We no longer emit px_dev_updated to avoid sorting jumps
            # The processing-time value is kept in the results list

    def set_details_visible(self, visible: bool):
        """Show or hide the bill details panel."""
        # Toggle the scroll wrapper (its child group would stay behind otherwise).
        getattr(self, 'details_scroll', self.details_group).setVisible(visible)

    def is_serial_region_visible(self) -> bool:
        """Check if serial region panel is visible."""
        return self.serial_frame.isVisible()

    def is_details_visible(self) -> bool:
        """Check if bill details panel is visible."""
        return getattr(self, 'details_scroll', self.details_group).isVisible()

    def get_details_pane_height(self) -> int:
        """Current pixel height of the Details pane in the content splitter.

        Returns 0 when Details isn't a pane of the splitter (e.g. the
        details_right layout pulls it out), so callers can skip persisting it.
        """
        sp = getattr(self, 'content_splitter', None)
        if sp is not None and sp.count() >= 2:
            return sp.sizes()[-1]
        return 0

    def set_details_pane_height(self, height: int):
        """Restore the Details pane to a saved pixel height (preview gets the rest)."""
        sp = getattr(self, 'content_splitter', None)
        if sp is None or sp.count() < 2 or height <= 0:
            return
        total = sum(sp.sizes()) or sp.height()
        if total <= height:
            return  # not laid out yet / nonsensical -- keep defaults
        sp.setSizes([max(1, total - height), height])

    def _get_active_viewer(self):
        """Get the currently active viewer based on view mode."""
        index = self.view_stack.currentIndex()
        if index == 0:  # Front
            return self.front_viewer
        elif index == 1:  # Back
            return self.back_viewer
        elif index == 2:  # Stitched
            return self.combined_viewer
        elif index == 3:  # Split Vertical
            return self.split_v_viewer
        elif index == 4:  # Split Horizontal
            return self.split_h_viewer
        return None

    def zoom_in(self):
        """Zoom in on current view."""
        viewer = self._get_active_viewer()
        if viewer:
            if hasattr(viewer, '_zoom_in'):
                viewer._zoom_in()

    def zoom_out(self):
        """Zoom out on current view."""
        viewer = self._get_active_viewer()
        if viewer:
            if hasattr(viewer, '_zoom_out'):
                viewer._zoom_out()

    def zoom_fit(self):
        """Fit zoom on current view."""
        # Clear preserved state when user explicitly resets to fit
        self.clear_preserved_state()
        viewer = self._get_active_viewer()
        if viewer:
            if hasattr(viewer, '_zoom_fit'):
                viewer._zoom_fit()

    def pan(self, dx: int, dy: int):
        """Pan the current view by given delta."""
        viewer = self._get_active_viewer()
        if viewer is None:
            return

        # For split viewers, respect sync lock state
        if hasattr(viewer, 'front_pane'):
            if hasattr(viewer, '_sync_locked') and not viewer._sync_locked:
                # Unlocked: pan only the active pane
                pane = viewer._active_pane or viewer.front_pane
            else:
                # Locked: pan front pane (sync will propagate to back)
                pane = viewer.front_pane
            h_bar = pane.scroll_area.horizontalScrollBar()
            v_bar = pane.scroll_area.verticalScrollBar()
            h_bar.setValue(h_bar.value() + dx)
            v_bar.setValue(v_bar.value() + dy)
        elif hasattr(viewer, 'scroll_area'):
            h_bar = viewer.scroll_area.horizontalScrollBar()
            v_bar = viewer.scroll_area.verticalScrollBar()
            h_bar.setValue(h_bar.value() + dx)
            v_bar.setValue(v_bar.value() + dy)

    def _on_crosshair_toggled(self, checked: bool):
        """Handle crosshair button toggle."""
        self._crosshair_active = checked
        # Apply to all viewers
        for viewer in [self.front_viewer, self.back_viewer, self.combined_viewer,
                       self.split_v_viewer, self.split_h_viewer]:
            if hasattr(viewer, 'set_crosshair_enabled'):
                viewer.set_crosshair_enabled(checked)

    def _on_align_toggled(self, checked: bool):
        """Handle auto-align button toggle."""
        self._auto_align_enabled = checked

        if checked and self._current_front_file:
            # Immediately align the current image when enabling
            self.align_requested.emit(self._current_front_file)
        elif not checked and self._is_showing_aligned:
            # Reset to original when disabling
            self.reset_aligned_image()

    def show_aligned_image(self, pixmap: QPixmap):
        """Display an aligned image in the current viewer (legacy single-image method)."""
        self.show_aligned_images(pixmap, None)

    def _refresh_aligned_views(self):
        """Refresh views using cached aligned images (called when switching view modes)."""
        if not self._aligned_front_pixmap:
            return

        # Use the existing show_aligned_images logic to update all views
        front = self._aligned_front_pixmap
        back = self._aligned_back_pixmap

        # Update the current view mode with aligned images
        mode = self._current_view_mode
        if mode == "front" and front:
            self.front_viewer.set_pixmap(front, preserve_zoom=True)
        elif mode == "back" and back:
            self.back_viewer.set_pixmap(back, preserve_zoom=True)
        elif mode == "stitched":
            combined = self._create_combined_pixmap_from_pixmaps(front, back)
            if combined:
                self.combined_viewer.set_pixmap(combined, preserve_zoom=True)
        elif mode in ("split_v", "split_h"):
            if front:
                self.split_v_viewer.front_pane.original_pixmap = front
                self.split_v_viewer.front_pane._update_display()
                self.split_h_viewer.front_pane.original_pixmap = front
                self.split_h_viewer.front_pane._update_display()
            if back:
                self.split_v_viewer.back_pane.original_pixmap = back
                self.split_v_viewer.back_pane._update_display()
                self.split_h_viewer.back_pane.original_pixmap = back
                self.split_h_viewer.back_pane._update_display()

    def show_aligned_images(self, front_pixmap: QPixmap, back_pixmap: QPixmap):
        """Display aligned images in all viewers."""
        self._is_showing_aligned = True
        self._aligned_front_pixmap = front_pixmap
        self._aligned_back_pixmap = back_pixmap

        # Update front viewer
        if front_pixmap and not front_pixmap.isNull():
            self.front_viewer.set_pixmap(front_pixmap, preserve_zoom=True)

        # Update back viewer
        if back_pixmap and not back_pixmap.isNull():
            self.back_viewer.set_pixmap(back_pixmap, preserve_zoom=True)

        # Update stitched view with aligned images
        if front_pixmap or back_pixmap:
            combined = self._create_combined_pixmap_from_pixmaps(front_pixmap, back_pixmap)
            if combined:
                self.combined_viewer.set_pixmap(combined, preserve_zoom=True)

        # Update split views
        if front_pixmap and back_pixmap:
            self.split_v_viewer.front_pane.original_pixmap = front_pixmap
            self.split_v_viewer.front_pane._update_display()
            self.split_v_viewer.back_pane.original_pixmap = back_pixmap
            self.split_v_viewer.back_pane._update_display()

            self.split_h_viewer.front_pane.original_pixmap = front_pixmap
            self.split_h_viewer.front_pane._update_display()
            self.split_h_viewer.back_pane.original_pixmap = back_pixmap
            self.split_h_viewer.back_pane._update_display()

    def _create_combined_pixmap_from_pixmaps(self, front_pixmap: QPixmap, back_pixmap: QPixmap) -> Optional[QPixmap]:
        """Create a combined pixmap from two pixmaps (for aligned images)."""
        if front_pixmap is None and back_pixmap is None:
            return None
        if front_pixmap is None or front_pixmap.isNull():
            return back_pixmap
        if back_pixmap is None or back_pixmap.isNull():
            return front_pixmap

        # Scale back to match front width
        if back_pixmap.width() != front_pixmap.width():
            back_pixmap = back_pixmap.scaledToWidth(
                front_pixmap.width(),
                Qt.SmoothTransformation
            )

        # Create combined image
        combined_height = front_pixmap.height() + back_pixmap.height()
        combined_width = front_pixmap.width()

        combined = QPixmap(combined_width, combined_height)
        combined.fill(Qt.transparent)

        painter = QPainter(combined)
        painter.drawPixmap(0, 0, front_pixmap)
        painter.drawPixmap(0, front_pixmap.height(), back_pixmap)
        painter.end()

        return combined

    def reset_aligned_image(self):
        """Reset to original (non-aligned) image."""
        self._aligned_front_pixmap = None
        self._aligned_back_pixmap = None
        self._is_showing_aligned = False

        # Temporarily disable auto-align to prevent re-alignment when reloading
        saved_auto_align = self._auto_align_enabled
        self._auto_align_enabled = False

        # Reload original image
        if self.current_result:
            self.show_bill(self.current_result)

        # Restore auto-align state
        self._auto_align_enabled = saved_auto_align

    def refresh_serial_overlay(self):
        """Re-render the current bill's serial crops (e.g. after an overlay-color
        change) so the new palette is drawn without reprocessing the bill."""
        if self.serial_frame.isVisible() and self._current_front_file:
            serial_crops, _ = self._generate_serial_region_crops(self._current_front_file)
            if len(serial_crops) >= 1:
                self.serial_image_1.set_pixmap(serial_crops[0])
            if len(serial_crops) >= 2:
                self.serial_image_2.set_pixmap(serial_crops[1])

    def _on_pattern_overlay_toggled(self, checked: bool):
        """Handle pattern overlay toggle - show/hide digit boxes."""
        self._pattern_overlay_enabled = checked

        # Save to settings for persistence
        settings = get_settings()
        settings.ui.gas_pump_overlay_enabled = checked  # Reuse same setting key
        settings.save()

        # Refresh the serial crops to show/hide the overlay
        if self._current_front_file and self.serial_frame.isVisible():
            serial_crops, _ = self._generate_serial_region_crops(self._current_front_file)
            if len(serial_crops) >= 1:
                self.serial_image_1.set_pixmap(serial_crops[0])
            if len(serial_crops) >= 2:
                self.serial_image_2.set_pixmap(serial_crops[1])

    def _cycle_pattern_overlay(self, step: int = 1):
        """Cycle the pattern overlay by `step` (+1 = next, -1 = previous). Called
        by clicking the pattern-mode label (next) and by Left/Right in the results
        list."""
        # Get current options and index from serial_image_1
        options = self.serial_image_1._get_cycle_options()
        if not options:
            return

        # Advance from the current index by step (wraps both directions).
        current_idx = self.serial_image_1._current_pattern_index
        next_idx = (current_idx + step) % len(options)
        next_pattern = options[next_idx]

        # Apply the selection (this will update indices and refresh display)
        self._on_pattern_overlay_selected(next_pattern)

    def _sync_overlay_to_bill(self, matched_pattern_names: list):
        """Reconcile the overlay for the current bill.

        Sticky: an overlay the user cycled to carries over when this bill also
        has it. Gas Pump / No Overlay are available on every bill, so those two
        always carry. Otherwise (no explicit choice yet, or the sticky pattern
        isn't on this bill) we default to the lowest-tier pattern this bill
        matched -- matched_pattern_names is tier-sorted, rarest first -- or No
        Overlay when the bill matched no cyclable pattern. Keeps the rendered
        filter, the label, and the cycler index in sync.
        """
        default = matched_pattern_names[0] if matched_pattern_names else "__none__"
        sticky = getattr(self, '_sticky_overlay', None)
        # __none__ always carries. A pattern (including __gas_pump__) carries only
        # if THIS bill has it -- matched_pattern_names now contains __gas_pump__
        # only on a real hit (Ed review), so a stickied Gas Pump no longer sticks
        # to a bill that didn't trip the threshold.
        if sticky == "__none__" or sticky in matched_pattern_names:
            effective = sticky
        else:
            effective = default

        self._pattern_overlay_filter = effective
        self._update_overlay_label(effective)

        # Sync the cycler index on both serial widgets to the effective filter
        for widget in (self.serial_image_1, self.serial_image_2):
            options = widget._get_cycle_options()
            widget._current_pattern_index = options.index(effective) if effective in options else 0

    def _update_overlay_label(self, pattern_filter: str):
        """Set the pattern-mode label text/style to match the given filter."""
        self.pattern_mode_label.setVisible(True)
        if pattern_filter == "__gas_pump__":
            self.pattern_mode_label.setText("Gas Pump")
            self.pattern_mode_label.setStyleSheet("""
                QLabel { color: #000; font-size: 9pt; padding: 2px 4px; background: #f0f0f0; border-radius: 3px; }
                QLabel:hover { background: #e0e0e0; }
            """)
        elif pattern_filter == "__none__":
            self.pattern_mode_label.setText("No Overlay")
            self.pattern_mode_label.setStyleSheet("""
                QLabel { color: #aaa; font-size: 9pt; padding: 2px 4px; background: #e8e8e8; border-radius: 3px; }
                QLabel:hover { background: #d8d8d8; }
            """)
        else:
            # Specific pattern - show display name with highlight
            info = self.pattern_engine.get_pattern_info(pattern_filter)
            display_name = info.get('display_name', pattern_filter) if info else pattern_filter
            self.pattern_mode_label.setText(display_name)
            self.pattern_mode_label.setStyleSheet("""
                QLabel { color: #2a6; font-size: 9pt; font-weight: bold; padding: 2px 4px; background: #e8f5e9; border-radius: 3px; }
                QLabel:hover { background: #d8ead8; }
            """)

    def _on_pattern_overlay_selected(self, pattern_filter: str):
        """Handle pattern selection from cycling or context menu."""
        self._pattern_overlay_filter = pattern_filter
        # Remember the user's explicit choice so it re-applies to later bills
        # that also have this pattern (see _sync_overlay_to_bill).
        self._sticky_overlay = pattern_filter

        # Update the pattern mode label
        self._update_overlay_label(pattern_filter)

        # Sync the cycle index between both serial images
        options = self.serial_image_1._get_cycle_options()
        if pattern_filter in options:
            idx = options.index(pattern_filter)
            self.serial_image_1._current_pattern_index = idx
            self.serial_image_2._current_pattern_index = idx

        # Enable overlay if it was disabled and user selected something other than none
        if pattern_filter != "__none__" and not self._pattern_overlay_enabled:
            self._pattern_overlay_enabled = True
            self.pattern_overlay_checkbox.setChecked(True)
        elif pattern_filter == "__none__":
            self._pattern_overlay_enabled = False
            self.pattern_overlay_checkbox.setChecked(False)

        # Refresh the serial crops to show the selected pattern
        if self._current_front_file and self.serial_frame.isVisible():
            serial_crops, _ = self._generate_serial_region_crops(self._current_front_file)
            if len(serial_crops) >= 1:
                self.serial_image_1.set_pixmap(serial_crops[0])
            if len(serial_crops) >= 2:
                self.serial_image_2.set_pixmap(serial_crops[1])

    def _on_gp_threshold_changed(self, value: int):
        """Handle gas pump threshold slider change."""
        # Convert slider value (5-100) to pixels (0.5-10.0)
        self._gas_pump_threshold = value / 10.0
        self.gp_threshold_value_label.setText(f"{self._gas_pump_threshold:.1f} px")

        # Save to pattern config so processing uses the same threshold
        self.pattern_engine.set_gas_pump_threshold(self._gas_pump_threshold)

        # Only refresh if overlay is enabled and we have a bill displayed
        if self._pattern_overlay_enabled and self._current_front_file and self.serial_frame.isVisible():
            # Nudging the threshold is an explicit request to SEE the gas-pump
            # result, so switch the live overlay to Gas Pump even on a bill that
            # didn't trip the threshold (it's otherwise hidden from the cycle when
            # there's no hit -- Ed review). This is what keeps the slider a
            # discovery tool: drag it down and the box appears when a deviation
            # clears the new threshold.
            self._pattern_overlay_filter = "__gas_pump__"
            self._update_overlay_label("__gas_pump__")
            serial_crops, _ = self._generate_serial_region_crops(self._current_front_file)
            if len(serial_crops) >= 1:
                self.serial_image_1.set_pixmap(serial_crops[0])
            if len(serial_crops) >= 2:
                self.serial_image_2.set_pixmap(serial_crops[1])
