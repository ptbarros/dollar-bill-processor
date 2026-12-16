"""
Processing Panel - Top toolbar for processing controls.
"""

import sys
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QLineEdit,
    QProgressBar, QLabel, QFileDialog, QFrame, QComboBox, QMessageBox,
    QCheckBox, QButtonGroup, QSizePolicy, QStyle, QGridLayout
)
from PySide6.QtCore import Qt, Signal, Slot, QEvent, QSize

# Add parent for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from dollar_detective.settings_manager import get_settings


class ProcessingPanel(QWidget):
    """Panel containing processing controls and progress."""

    # Signals
    process_requested = Signal(str, str)  # input_dir, output_dir
    organize_requested = Signal(str)  # input_dir - organize folder before processing
    profile_changed = Signal(str)  # active crop profile picked from the toolbar
    stop_requested = Signal()
    archive_requested = Signal()  # Archive the current batch
    watch_toggled = Signal(bool)  # Monitor: on/off (watches the configured Data Folder)
    live_toggled = Signal(bool)   # EXPERIMENTAL: process scans live while scanning
    mode_about_to_change = Signal()  # fired BEFORE visibility changes (capture geo)
    mode_changed = Signal(str)    # "manual" or "scan" — toolbar reconfigured
    open_folders_settings = Signal()  # gear next to the Watching indicator
    scan_requested = Signal()  # Scan directly from a connected feed scanner (toggle)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self):
        """Setup the UI layout."""
        # Two groups -- mode + folders (left) and the action buttons (right) --
        # side by side, or the actions on a second row when the window is too
        # narrow for both (150% scaling, 1366x768). See _place_groups().
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(4)
        self._left_group = QWidget()
        self._right_group = QWidget()
        self._wrapped = None
        layout = QHBoxLayout(self._left_group)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Mode toggle (segmented): Manual processing vs Scan straps. Reconfigures
        # the toolbar below; persisted in settings.ui.panel_mode. Only the checked
        # state is styled so the idle button keeps the themed look (a partial base
        # rule renders flat on Windows).
        _seg_style = ("QPushButton:checked { background-color: #2a82da; "
                      "color: white; font-weight: bold; }")
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.manual_mode_btn = QPushButton("Manual")
        self.manual_mode_btn.setToolTip("Manual processing: pick an input folder and Process it")
        self.scan_mode_btn = QPushButton("Monitor")
        self.scan_mode_btn.setToolTip("Monitor straps: watch the Scanner Output Folder and file straps as they land")
        for _b in (self.manual_mode_btn, self.scan_mode_btn):
            _b.setCheckable(True)
            _b.setStyleSheet(_seg_style)
            self.mode_group.addButton(_b)
        self.manual_mode_btn.clicked.connect(lambda: self._on_mode_clicked("manual"))
        self.scan_mode_btn.clicked.connect(lambda: self._on_mode_clicked("scan"))
        _seg = QHBoxLayout()
        _seg.setSpacing(0)
        _seg.addWidget(self.manual_mode_btn)
        _seg.addWidget(self.scan_mode_btn)
        layout.addLayout(_seg)

        # Separator
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.VLine)
        sep1.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep1)

        # Scan-mode "Watching: <folder> · next strap: N" indicator (read-only; the
        # folder + naming live in Settings → Folders). Hidden in Manual mode.
        self.watch_info_group = QFrame()
        _wi = QHBoxLayout(self.watch_info_group)
        _wi.setContentsMargins(0, 0, 0, 0)
        self.watching_label = QLabel("Watching: …")
        self.watching_label.setStyleSheet("color: #2a82da;")
        # Expand to fill the group so a long path uses the available width, but keep
        # a small explicit minimum so its size hint can't balloon the toolbar's
        # minimum width (the path re-elides to whatever room it actually has).
        self.watching_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.watching_label.setMinimumWidth(120)
        self.watching_label.installEventFilter(self)   # re-elide on resize
        self._watching_full = ""
        _wi.addWidget(self.watching_label, 1)
        # A plain text label: the old "⚙" glyph rendered as a tofu box on Linux,
        # and a folder icon read as "browse for a folder" (like the Browse
        # button) rather than "open settings". "Folder Settings…" says plainly
        # that it opens the settings for folders.
        self.watch_settings_btn = QPushButton("Folder Settings…")
        self.watch_settings_btn.setToolTip(
            "Change the Scanner Output Folder and strap naming in Settings → Folders")
        self.watch_settings_btn.clicked.connect(self.open_folders_settings.emit)
        _wi.addWidget(self.watch_settings_btn)
        # Stretch 1: the Watching indicator grows to fill the slack up to the divider
        # (same as the Input/Output fields in Manual mode) instead of the dead space
        # sitting between the divider and the right-hand controls.
        layout.addWidget(self.watch_info_group, 1)

        # Input folder selection (manual mode)
        self.input_group = QFrame()
        input_layout = QHBoxLayout(self.input_group)
        input_layout.setContentsMargins(0, 0, 0, 0)

        self.input_label = QLabel("Input:")
        input_layout.addWidget(self.input_label)

        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Select folder with scanned bills...")
        self.input_edit.setMinimumWidth(130)
        input_layout.addWidget(self.input_edit)

        self.browse_input_btn = QPushButton()   # native folder icon (see _folder_icon)
        self.browse_input_btn.setIcon(
            self.browse_input_btn.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        self.browse_input_btn.setMaximumWidth(34)
        self.browse_input_btn.setToolTip("Browse for the input folder")
        self.browse_input_btn.clicked.connect(self._browse_input)
        input_layout.addWidget(self.browse_input_btn)

        layout.addWidget(self.input_group, 1)   # grows to fill slack up to the divider

        # Output folder selection (manual mode)
        self.output_group = QFrame()
        output_layout = QHBoxLayout(self.output_group)
        output_layout.setContentsMargins(0, 0, 0, 0)

        self.output_label = QLabel("Output:")
        output_layout.addWidget(self.output_label)

        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Output folder for fancy bills...")
        self.output_edit.setMinimumWidth(130)
        output_layout.addWidget(self.output_edit)

        self.browse_output_btn = QPushButton()   # native folder icon
        self.browse_output_btn.setIcon(
            self.browse_output_btn.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        self.browse_output_btn.setMaximumWidth(34)
        self.browse_output_btn.setToolTip("Browse for the output folder")
        self.browse_output_btn.clicked.connect(self._browse_output)
        output_layout.addWidget(self.browse_output_btn)

        layout.addWidget(self.output_group, 1)   # grows to fill slack up to the divider

        # Separator (the divider). Everything BEFORE it is the mode-specific left
        # group; those frames now carry the stretch (Input/Output in Manual, the
        # Watching indicator in Scan), so they expand to fill the slack up to the
        # divider and thereby push everything AFTER it (Process/Monitor Folder,
        # Profile, Stop, Archive, progress) to the right edge in BOTH modes. A small
        # fixed buffer after the divider keeps a clear gap between the two sides
        # instead of the fields butting right up against the controls.
        # From here on: the right (actions) group.
        layout = QHBoxLayout(self._right_group)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        separator = QFrame()
        separator.setFrameShape(QFrame.VLine)
        separator.setFrameShadow(QFrame.Sunken)
        layout.addWidget(separator)
        self._divider = separator
        self._divider_gap = QWidget()
        self._divider_gap.setFixedWidth(16)  # was addSpacing(16); a widget so it can hide when wrapped
        layout.addWidget(self._divider_gap)

        # Process/Stop buttons
        self.process_btn = QPushButton("Process")
        self.process_btn.setMinimumWidth(100)
        self.process_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-weight: bold;
                padding: 8px 16px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """)
        self.process_btn.clicked.connect(self._on_process)
        layout.addWidget(self.process_btn)

        # EXPERIMENTAL: process scans live (in small chunks) while scanning,
        # instead of waiting for Stop. Can't be changed mid-scan. Placed BEFORE
        # Monitor Folder: you choose it before starting a watch, and keeping it
        # off the Profile picker stops the two reading as one "Process live
        # Profile" clump.
        self.live_check = QCheckBox("Process live")
        self.live_check.setToolTip(
            "EXPERIMENTAL: process scans in small batches as they come in, "
            "instead of all at once when you click Stop. Set this before you "
            "click Monitor Folder.")
        try:
            self.live_check.setChecked(bool(get_settings().processing.live_processing))
        except Exception:
            pass
        self.live_check.toggled.connect(self._on_live_toggled)
        layout.addWidget(self.live_check)

        # Watch Folder (Monitor mode): when on, scans dropped into the selected
        # folder are auto-filed into a Straps batch and processed as they settle.
        self.watch_btn = QPushButton("Monitor Folder")
        self.watch_btn.setCheckable(True)
        # Size to the WIDEST label ("Stop && File Batch", shown while scanning and
        # drawn BOLD) so neither state clips. '&&' renders as a single '&'. The
        # checked state is bold and wider, so measure THAT with a bold font (the
        # non-bold metrics underestimated it and clipped the text); add a cushion
        # for button padding.
        from PySide6.QtGui import QFont, QFontMetrics
        _fm = self.watch_btn.fontMetrics()
        _bold = QFont(self.watch_btn.font())
        _bold.setBold(True)
        _fmb = QFontMetrics(_bold)
        _watch_w = max(_fm.horizontalAdvance("Monitor Folder"),
                       _fmb.horizontalAdvance("Stop & File Batch"))
        self.watch_btn.setMinimumWidth(_watch_w + 48)
        # Rich text (<qt>) so Qt word-wraps the tooltip instead of drawing one
        # very long line -- a line wider than the screen flickered / repositioned
        # on a smaller display.
        self.watch_btn.setToolTip(
            "<qt>Watch your scan folder and collect scans as they land in it. "
            "This does <b>not</b> run the scanner &mdash; keep scanning with your "
            "scanner software; feed your whole strap in as many passes as you like. "
            "Click Stop when the strap is done to file everything into one batch "
            "under Straps and process it.</qt>")
        # Only style the "on" (checked) state blue. The idle state deliberately has
        # NO base QPushButton rule so it inherits the app's themed button look
        # (background + border) -- a partial base rule strips the native chrome and
        # makes the button render as flat text on Windows.
        self.watch_btn.setStyleSheet("""
            QPushButton:checked {
                background-color: #2a82da; color: white; font-weight: bold;
                border: 1px solid #2a82da;
            }
            QPushButton:checked:hover { background-color: #2372c4; }
        """)
        self.watch_btn.toggled.connect(self._on_watch_toggled)
        layout.addWidget(self.watch_btn)

        # Scan directly from a connected feed scanner (hidden unless one is
        # detected). Drives the scanner itself and drops bills into the watched
        # folder, so you don't open the scanner's own software.
        self._scanner_available = False
        self.scan_device_btn = QPushButton("Scan")
        self.scan_device_btn.setToolTip(
            "<qt>Scan straight from your connected feed scanner. Load a strap in "
            "the feeder and click &mdash; each bill is scanned and processed as it "
            "feeds. Click again to stop.</qt>")
        self.scan_device_btn.setVisible(False)
        self.scan_device_btn.clicked.connect(self.scan_requested.emit)
        layout.addWidget(self.scan_device_btn)

        # Active crop-profile picker (replaces the old Organize button; Organize
        # moved to Edit -> Organize Folder). Switching here changes the profile
        # and denomination used for the next Process run.
        self.profile_label = QLabel("Profile:")
        layout.addWidget(self.profile_label)
        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumWidth(120)
        self.profile_combo.setToolTip(
            "Active crop profile (and its denomination) used for processing.\n"
            "Create and edit profiles in the Crop Manager.")
        self.profile_combo.currentIndexChanged.connect(self._on_profile_combo_changed)
        layout.addWidget(self.profile_combo)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setMinimumWidth(60)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                font-weight: bold;
                padding: 8px 16px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #da190b;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """)
        self.stop_btn.clicked.connect(self._on_stop)
        layout.addWidget(self.stop_btn)

        # File Strap button - files the current manual run as the next strap in the
        # sequence (same as clicking Stop in Scan mode), so it joins the batch list.
        self.archive_btn = QPushButton("File Strap")
        self.archive_btn.setMinimumWidth(60)
        self.archive_btn.setEnabled(False)
        self.archive_btn.setToolTip(
            "File the current run as the next strap in the sequence (like Stop in Monitor mode)")
        self.archive_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                font-weight: bold;
                padding: 8px 16px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """)
        self.archive_btn.clicked.connect(self.archive_requested.emit)
        # Never narrower than its bold, padded label (it rendered "ile Stra"
        # when the window was squeezed).
        for _b in (self.stop_btn, self.archive_btn):
            _b.ensurePolished()
            _b.setMinimumWidth(max(_b.minimumWidth(), _b.sizeHint().width()))
        layout.addWidget(self.archive_btn)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimumWidth(100)
        self.progress_bar.setMaximumWidth(160)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%v/%m")
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self._place_groups(False)

        # Apply the saved mode (show/hide the right widgets) without persisting.
        try:
            self.set_mode(get_settings().ui.panel_mode, persist=False)
        except Exception:
            self.set_mode("manual", persist=False)

    # ---- Wrapping: actions move to a second row when narrow ------------------

    def _one_row_min_width(self) -> int:
        return (self._left_group.minimumSizeHint().width()
                + self._right_group.minimumSizeHint().width()
                + self._grid.horizontalSpacing())

    def _place_groups(self, wrapped: bool):
        if wrapped == self._wrapped:
            return
        self._wrapped = wrapped
        self._grid.removeWidget(self._left_group)
        self._grid.removeWidget(self._right_group)
        self._grid.setColumnStretch(0, 0)
        self._grid.setColumnStretch(1, 0)
        if wrapped:
            # Row 1: mode + folders across the full width; row 2: actions,
            # right-aligned. The divider line has nothing to divide there.
            self._grid.addWidget(self._left_group, 0, 0)
            self._grid.addWidget(self._right_group, 1, 0, Qt.AlignRight)
            self._grid.setColumnStretch(0, 1)
        else:
            self._grid.addWidget(self._left_group, 0, 0)
            self._grid.addWidget(self._right_group, 0, 1)
            self._grid.setColumnStretch(0, 1)
        self._divider.setVisible(not wrapped)
        self._divider_gap.setVisible(not wrapped)
        self.updateGeometry()

    def minimumSizeHint(self) -> QSize:
        # Narrow enough to wrap: the wider of the two groups, not their sum, so
        # the main window can shrink below the one-row width.
        base = super().minimumSizeHint()
        w = max(self._left_group.minimumSizeHint().width(),
                self._right_group.minimumSizeHint().width())
        return QSize(w, base.height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_groups(event.size().width() < self._one_row_min_width())

    # ---- Mode (Manual processing vs Scan straps) ----------------------------

    def set_mode(self, mode: str, persist: bool = True):
        """Reconfigure the toolbar for `mode` ("manual" or "scan"). Persists to
        settings unless persist=False (e.g. applying the saved value at startup)."""
        mode = "scan" if mode == "scan" else "manual"
        self._mode = mode
        # Let listeners snapshot the window size BEFORE the visibility changes below
        # (showing the Input/Output frames grows the window to its overall size hint
        # synchronously, so a snapshot taken after is already too big).
        self.mode_about_to_change.emit()
        self.manual_mode_btn.setChecked(mode == "manual")
        self.scan_mode_btn.setChecked(mode == "scan")
        manual = (mode == "manual")
        # Manual-only widgets. Stop + the X/total progress bar belong to a manual
        # Process run: in Scan mode "Stop & File Batch" is the stop control and the
        # total isn't known (especially with Process live), so they'd just sit idle
        # and confuse -- hide them. Live/scan progress shows in the preview overlay.
        self.input_group.setVisible(manual)
        self.output_group.setVisible(manual)
        self.process_btn.setVisible(manual)
        self.archive_btn.setVisible(manual)
        self.stop_btn.setVisible(manual)
        self.progress_bar.setVisible(manual)
        # Scan-only widgets
        self.watch_btn.setVisible(not manual)
        self.live_check.setVisible(not manual)
        self.watch_info_group.setVisible(not manual)
        self.scan_device_btn.setVisible(not manual and self._scanner_available)
        # Toggling QFrame visibility leaves the layout's cached size hints stale,
        # so the window's minimumSizeHint can balloon (Manual then forced the
        # window past the screen). Invalidate + updateGeometry recomputes it.
        lay = self.layout()
        if lay is not None:
            lay.invalidate()
        # The groups' widths changed with the visible widgets: re-decide the wrap
        # (no resize event fires if the window width stays the same).
        if self.isVisible():
            self._place_groups(self.width() < self._one_row_min_width())
        self.updateGeometry()
        if persist:
            try:
                get_settings().ui.panel_mode = mode
                get_settings().save()
            except Exception:
                pass
        self.mode_changed.emit(mode)

    def _on_mode_clicked(self, mode: str):
        """A mode button was clicked. Block switching mid-run (revert the toggle)."""
        if getattr(self, "_watching", False) or getattr(self, "_is_processing", False):
            self.set_mode(getattr(self, "_mode", "manual"), persist=False)
            return
        self.set_mode(mode)

    def set_scanner_available(self, available: bool):
        """Show/hide the direct-Scan button (a supported feed scanner was found).
        Only visible in Monitor mode."""
        self._scanner_available = bool(available)
        manual = self.process_btn.isVisible()
        self.scan_device_btn.setVisible(not manual and self._scanner_available)

    def set_scanning(self, scanning: bool):
        """Reflect scan-in-progress state on the Scan button."""
        self.scan_device_btn.setText("Stop Scan" if scanning else "Scan")

    def set_watching_info(self, text: str):
        """Set the Scan-mode 'Watching: …' indicator (MainWindow builds it). Full
        text goes in the tooltip; the visible label re-elides to whatever width the
        (expanding) label currently has."""
        self._watching_full = text
        self.watching_label.setToolTip(text)
        self._reelide_watching()

    def _reelide_watching(self):
        """Elide the Watching path to the label's current width (middle-elided) so it
        shows as much of the path as the available toolbar room allows."""
        text = self._watching_full
        if not text:
            return
        fm = self.watching_label.fontMetrics()
        avail = max(80, self.watching_label.width() - 4)
        self.watching_label.setText(fm.elidedText(text, Qt.ElideMiddle, avail))

    def eventFilter(self, obj, event):
        # Re-elide the Watching path whenever the label is resized (mode switch or
        # window resize) so it fills the width it's been given.
        if obj is self.watching_label and event.type() == QEvent.Resize:
            self._reelide_watching()
        return super().eventFilter(obj, event)

    def current_mode(self) -> str:
        return getattr(self, "_mode", "manual")

    def _browse_input(self):
        """Browse for the input folder to process (pick the folder directly)."""
        settings = get_settings()
        # Priority: current field > default_working_dir > home
        start_dir = (self.input_edit.text() or
                     settings.ui.default_working_dir or
                     str(Path.home()))
        # Plain folder picker (reverted from the "pick any scan in the folder"
        # workaround, Paul 2026-10-30). To still catch the "picked the parent ->
        # 0 bills" mistake the workaround was guarding against, we check the chosen
        # folder right here and warn immediately if it holds nothing processable.
        folder = QFileDialog.getExistingDirectory(
            self, "Select the folder of scans to process", start_dir
        )
        if folder:
            old_input = self.input_edit.text()
            self.input_edit.setText(folder)

            # Auto-update output if it's empty or still matches the old auto-generated path
            current_output = self.output_edit.text()
            if not current_output or (old_input and current_output == self._default_output_for(old_input)):
                self.output_edit.setText(self._default_output_for(folder))

            # Surface an empty / wrong-level folder at selection time, not only
            # when Process is clicked.
            self._warn_if_no_images(folder)

    def _warn_if_no_images(self, input_dir) -> bool:
        """If `input_dir` holds no readable scans directly, show a helpful warning
        and return True; otherwise return False. Shared by Browse (informs) and
        Process (blocks the run). The message names any image sub-folder (the
        "picked the parent" case) and any HEIC photos we can't read."""
        from dollar_detective.process_production import ScannerFormatDetector
        rep = ScannerFormatDetector.scan_report(Path(input_dir))
        if rep['supported'] != 0:
            return False
        msg = ["No readable images (.jpg, .jpeg, .png, .tif, .bmp) were found "
               "directly in this folder:", f"\n{input_dir}\n"]
        if rep['image_subdirs']:
            subs = ", ".join(rep['image_subdirs'][:5])
            msg.append(f"A sub-folder here does have images: {subs}. "
                       "Select that sub-folder instead.")
        if rep['heic']:
            msg.append(f"This folder has {rep['heic']} HEIC/HEIF photo(s) "
                       "(e.g. straight from an iPhone). The app can't read HEIC "
                       "-- convert them to JPG first.")
        if not rep['image_subdirs'] and not rep['heic']:
            msg.append("Double-check this is the right folder and that the "
                       "scans are .jpg files.")
        QMessageBox.warning(self, "No images to process", "\n".join(msg))
        return True

    def _browse_output(self):
        """Browse for output folder."""
        settings = get_settings()
        # Priority: current field > default_working_dir > home
        start_dir = (self.output_edit.text() or
                     settings.ui.default_working_dir or
                     str(Path.home()))
        folder = QFileDialog.getExistingDirectory(
            self, "Select Output Folder", start_dir
        )
        if folder:
            self.output_edit.setText(folder)

    def _refresh_process_enabled(self):
        """Process (a manual run) is available only when we're neither scanning
        nor already processing -- both would conflict with a manual run."""
        watching = getattr(self, "_watching", False)
        processing = getattr(self, "_is_processing", False)
        self.process_btn.setEnabled(not watching and not processing)
        # Can't switch modes mid-run.
        busy = watching or processing
        if hasattr(self, "manual_mode_btn"):
            self.manual_mode_btn.setEnabled(not busy)
            self.scan_mode_btn.setEnabled(not busy)

    def _on_live_toggled(self, checked: bool):
        """Persist the experimental live-processing toggle and notify listeners."""
        try:
            get_settings().processing.live_processing = checked
            get_settings().save()
        except Exception:
            pass
        self.live_toggled.emit(checked)

    def _on_watch_toggled(self, checked: bool):
        """Start/stop watching the Data Folder for new scans. (The button text
        reflects what a click will do; MainWindow owns the watch folder.)"""
        self.watch_btn.setText("Stop && File Batch" if checked else "Monitor Folder")
        self._watching = checked
        # Live mode can't be flipped mid-scan (it changes how a run is wired).
        self.live_check.setEnabled(not checked)
        self._refresh_process_enabled()
        self.watch_toggled.emit(checked)

    def set_watching(self, on: bool):
        """Reflect watch state on the button without re-emitting (used when
        MainWindow declines to start, e.g. a missing folder)."""
        self.watch_btn.blockSignals(True)
        self.watch_btn.setChecked(on)
        self.watch_btn.setText("Stop && File Batch" if on else "Monitor Folder")
        self.watch_btn.blockSignals(False)
        self._watching = on
        self.live_check.setEnabled(not on)
        self._refresh_process_enabled()

    def _on_process(self):
        """Handle process button click."""
        input_dir = self.input_edit.text().strip()
        output_dir = self.output_edit.text().strip()

        if not input_dir:
            return

        # Pre-flight: confirm the folder actually holds images we can read, so a
        # mistargeted folder gives a clear message instead of a progress bar that
        # finishes instantly with zero bills (reported by Jon, 2026-10-14 -- he had
        # pointed at a parent folder / non-.jpg files and it looked stuck).
        if self._warn_if_no_images(input_dir):
            return

        if not output_dir:
            output_dir = self._default_output_for(input_dir)
            self.output_edit.setText(output_dir)

        self.process_requested.emit(input_dir, output_dir)

    def _on_organize(self):
        """Handle organize button click."""
        input_dir = self.input_edit.text().strip()

        if not input_dir:
            return

        print(f"[ProcessingPanel] Emitting organize_requested({input_dir})")
        self.organize_requested.emit(input_dir)

    def trigger_organize(self):
        """Public entry point for the Edit -> Organize Folder menu action.

        Unlike the raw handler, this explains what Organize does (restoring the
        info the old toolbar button showed) and confirms before running."""
        input_dir = self.input_edit.text().strip()
        if not input_dir:
            QMessageBox.information(
                self, "Organize Folder",
                "Choose an input folder first, then run Organize Folder to "
                "pre-process it.")
            return

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Organize Folder")
        box.setText("Pre-process this folder to speed up re-processing?")
        box.setInformativeText(
            "Organize scans the input folder and, in place, will:\n"
            "  • classify each image as front or back\n"
            "  • fix upside-down images and correct skew\n"
            "  • save each image as Dollar_NNN.jpg (odd = front, even = back)\n\n"
            "Your original scan files are REPLACED: each image is re-saved as a "
            "JPEG under its new name and the original file is deleted (PNG/TIFF "
            "originals included). If you want to keep the untouched scans, copy "
            "the folder first.\n\n"
            "Afterwards, processing runs faster because the verify and "
            "alignment steps can be skipped.\n\n"
            f"Folder:\n{input_dir}")
        box.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
        box.button(QMessageBox.Ok).setText("Organize")
        box.setDefaultButton(QMessageBox.Cancel)
        if box.exec() != QMessageBox.Ok:
            return
        self._on_organize()

    def set_profiles(self, names, active_name):
        """Populate the toolbar profile picker and select the active profile."""
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        for n in names:
            self.profile_combo.addItem(n)
        if active_name and active_name in list(names):
            self.profile_combo.setCurrentText(active_name)
        self.profile_combo.blockSignals(False)

    def _on_profile_combo_changed(self, _idx):
        name = self.profile_combo.currentText()
        if name:
            self.profile_changed.emit(name)

    def _on_stop(self):
        """Handle stop button click."""
        self.stop_requested.emit()

    def set_input_dir(self, path: str):
        """Set the input directory."""
        self.input_edit.setText(path)
        if not self.output_edit.text():
            self.output_edit.setText(self._default_output_for(path))

    def set_output_dir(self, path: str):
        """Set the output directory."""
        self.output_edit.setText(path)

    def _output_subfolder(self) -> str:
        """The configurable output subfolder name (Settings -> Folders),
        defaulting to 'fancy_bills'."""
        name = (get_settings().processing.output_subfolder or "").strip()
        return name or "fancy_bills"

    def _default_output_for(self, input_dir: str) -> str:
        """The auto-generated output path for an input folder."""
        return str(Path(input_dir) / self._output_subfolder())

    def set_denomination(self, denom):
        """Show the active profile's denomination on the Process button so it's
        visible right before processing (e.g. 'Process $5')."""
        try:
            d = int(denom)
        except (TypeError, ValueError):
            d = 1
        self.process_btn.setText(f"Process ${d}")

    def set_processing(self, is_processing: bool):
        """Update UI for processing state."""
        self._is_processing = is_processing
        self._refresh_process_enabled()
        self.profile_combo.setEnabled(not is_processing)
        self.stop_btn.setEnabled(is_processing)

        self.browse_input_btn.setEnabled(not is_processing)
        self.browse_output_btn.setEnabled(not is_processing)
        self.input_edit.setEnabled(not is_processing)
        self.output_edit.setEnabled(not is_processing)

        if not is_processing:
            self.progress_bar.setValue(0)

        # Disable archive button during processing
        if is_processing:
            self.archive_btn.setEnabled(False)

    def set_archive_available(self, available: bool, auto_archive_enabled: bool):
        """Update the File Strap button state after processing completes.

        Args:
            available: Whether there are results to file as a strap
            auto_archive_enabled: Whether auto-file (auto-archive) is on in settings
        """
        if auto_archive_enabled:
            # Auto-file is on, so the run is filed automatically -> disable the button.
            self.archive_btn.setEnabled(False)
            self.archive_btn.setToolTip("Runs are filed as straps automatically (Settings)")
        else:
            self.archive_btn.setEnabled(available)
            self.archive_btn.setToolTip(
                "File the current run as the next strap in the sequence (like Stop in Monitor mode)")

    def reset_archive_button(self):
        """Reset the File Strap button to disabled (e.g. after a run is filed)."""
        self.archive_btn.setEnabled(False)



    def update_progress(self, current: int, total: int):
        """Update progress bar."""
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
