"""
Settings Dialog - Configure application settings.
"""

import os
import sys
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTabWidget, QWidget,
    QGroupBox, QFormLayout, QSpinBox, QDoubleSpinBox, QCheckBox,
    QComboBox, QLineEdit, QPushButton, QDialogButtonBox, QLabel,
    QFileDialog, QColorDialog, QMessageBox, QStyle
)
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtCore import Qt, QUrl


class ClickableInfoLabel(QLabel):
    """Info label that shows tooltip on hover."""

    def __init__(self, text: str, tooltip: str, parent=None):
        super().__init__(text, parent)
        self.setToolTip(tooltip)
        self.setStyleSheet("color: #888; font-size: 14px;")
        self.setCursor(Qt.WhatsThisCursor)

# Add parent for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from dollar_detective.settings_manager import SettingsManager
from gui.screen_fit import scrollable, fit_to_screen


class SettingsDialog(QDialog):
    """Dialog for configuring application settings."""

    def __init__(self, settings: SettingsManager, parent=None, initial_tab: str = ""):
        super().__init__(parent)
        self.settings = settings
        self._fancy_color = settings.ui.default_fancy_color or "#2e7d32"

        self.setWindowTitle("Settings")
        self.setMinimumWidth(660)
        self._setup_ui()
        self._load_settings()
        if initial_tab:
            self.select_tab(initial_tab)

    def showEvent(self, event):
        # Tabs scroll, so the dialog can always shrink to the work area (1366x768,
        # 150% scaling) with OK/Cancel visible.
        super().showEvent(event)
        if not getattr(self, "_fitted", False):
            self._fitted = True
            # Big enough for the tallest tab when the screen allows (a scroll
            # area's own size hint is small, which would scroll needlessly).
            pages = [self.tabs.widget(i).widget() for i in range(self.tabs.count())]
            chrome_h = self.sizeHint().height() - self.tabs.currentWidget().sizeHint().height()
            want_w = max([self.minimumWidth()] + [p.sizeHint().width() + 40 for p in pages])
            want_h = max(p.sizeHint().height() for p in pages) + chrome_h + 8
            fit_to_screen(self, want_w, want_h)

    def select_tab(self, name: str):
        """Make the tab whose label matches `name` (case-insensitive) current."""
        tabs = getattr(self, "tabs", None)
        if tabs is None:
            return
        for i in range(tabs.count()):
            if tabs.tabText(i).lower() == name.lower():
                tabs.setCurrentIndex(i)
                return

    def _create_checkbox_with_info(self, label: str, tooltip: str) -> tuple[QCheckBox, QWidget]:
        """Create a checkbox with an info icon that shows a tooltip.

        Returns:
            Tuple of (checkbox, container_widget) - use container for layout, checkbox for state
        """
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        checkbox = QCheckBox(label)
        layout.addWidget(checkbox)

        info_label = ClickableInfoLabel("ⓘ", tooltip)
        layout.addWidget(info_label)

        layout.addStretch()

        return checkbox, container

    def _create_widget_with_info(self, widget: QWidget, tooltip: str) -> QWidget:
        """Wrap any widget with an info icon next to it.

        Returns:
            Container widget with original widget + info icon
        """
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        layout.addWidget(widget)
        layout.addWidget(ClickableInfoLabel("ⓘ", tooltip))
        layout.addStretch()

        return container

    def _setup_ui(self):
        """Setup the dialog UI."""
        layout = QVBoxLayout(self)

        # Tab widget (kept on self so callers can jump to a tab, e.g. "AI")
        tabs = QTabWidget()
        self.tabs = tabs

        # Processing tab
        processing_tab = QWidget()
        self._setup_processing_tab(processing_tab)
        tabs.addTab(scrollable(processing_tab), "Processing")

        # UI tab
        ui_tab = QWidget()
        self._setup_ui_tab(ui_tab)
        tabs.addTab(scrollable(ui_tab), "Interface")

        # Export tab
        export_tab = QWidget()
        self._setup_export_tab(export_tab)
        tabs.addTab(scrollable(export_tab), "Export")

        # Folders tab
        folders_tab = QWidget()
        self._setup_folders_tab(folders_tab)
        tabs.addTab(scrollable(folders_tab), "Folders")

        # Scanner tab
        scanner_tab = QWidget()
        self._setup_scanner_tab(scanner_tab)
        tabs.addTab(scrollable(scanner_tab), "Scanner")

        # AI tab
        ai_tab = QWidget()
        self._setup_ai_tab(ai_tab)
        tabs.addTab(scrollable(ai_tab), "AI")

        layout.addWidget(tabs)

        # Buttons
        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        button_box.accepted.connect(self._save_and_accept)
        button_box.rejected.connect(self.reject)
        button_box.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._restore_defaults)
        layout.addWidget(button_box)

    def _setup_processing_tab(self, tab: QWidget):
        """Setup the processing settings tab."""
        layout = QVBoxLayout(tab)

        # Detection settings
        detection_group = QGroupBox("Detection Settings")
        detection_layout = QFormLayout(detection_group)

        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.0, 1.0)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setDecimals(2)
        confidence_container = self._create_widget_with_info(
            self.confidence_spin,
            "Minimum confidence level for OCR results.\n\n"
            "• Higher (0.7-0.9): More accurate, but may miss some serials\n"
            "• Lower (0.3-0.5): Catches more serials, but more errors\n\n"
            "Bills below this threshold go to the review queue.\n"
            "Default: 0.5 (balanced)"
        )
        detection_layout.addRow("Confidence threshold:", confidence_container)

        self.multipass_check, multipass_container = self._create_checkbox_with_info(
            "Enable multi-pass detection",
            "Try multiple detection strategies if the first pass fails.\n\n"
            "• Checked: Retries with different settings (slower but thorough)\n"
            "• Unchecked: Single pass only (faster)\n\n"
            "Useful for poor quality scans or unusual bill orientations."
        )
        detection_layout.addRow(multipass_container)

        self.max_passes_spin = QSpinBox()
        self.max_passes_spin.setRange(1, 10)
        max_passes_container = self._create_widget_with_info(
            self.max_passes_spin,
            "Maximum detection attempts when multi-pass is enabled.\n\n"
            "• 2-3: Quick retry for minor issues\n"
            "• 5-7: Thorough for difficult scans\n\n"
            "Higher values = slower but may recover more serials."
        )
        detection_layout.addRow("Maximum passes:", max_passes_container)

        layout.addWidget(detection_group)

        # Hardware settings
        hardware_group = QGroupBox("Hardware")
        hardware_layout = QFormLayout(hardware_group)

        self.gpu_check, gpu_container = self._create_checkbox_with_info(
            "Use GPU acceleration (DirectML / CUDA if available)",
            "Let ONNX Runtime run YOLO detection on the GPU.\n\n"
            "• Checked: auto-selects the best provider (DirectML on Windows,\n"
            "  CUDA where available), falling back to CPU if there's no GPU.\n"
            "• Unchecked: forces CPU only.\n\n"
            "Uncheck to compare CPU vs GPU speed in the same build (see the\n"
            "Rate line in the debug log)."
        )
        hardware_layout.addRow(gpu_container)

        self.debug_log_check, debug_container = self._create_checkbox_with_info(
            "Write processing debug log",
            "Write per-bill timing and the batch summary (with backend/provider\n"
            "and bills-per-minute) to debug_log.txt.\n\n"
            "Use this to compare processing speed between runs and machines.\n"
            "Turn it off for normal use to keep the log small."
        )
        hardware_layout.addRow(debug_container)

        view_log_btn = QPushButton("View debug log…")
        view_log_btn.clicked.connect(self._open_debug_log)
        hardware_layout.addRow("", view_log_btn)

        self.verify_pairs_check, verify_container = self._create_checkbox_with_info(
            "Verify front/back pairs",
            "How to detect which image is the front (serial side) of each bill.\n\n"
            "• Checked: Verify all pairs upfront before processing.\n"
            "  Slower startup, but consistent processing speed.\n"
            "  Best for: Unsorted piles with random orientations.\n\n"
            "• Unchecked: Lazy detection during processing.\n"
            "  Fast startup, swaps on-demand if no serial found.\n"
            "  Best for: Scanner output where pairs are usually correct."
        )
        hardware_layout.addRow(verify_container)

        layout.addWidget(hardware_group)

        # Output settings
        output_group = QGroupBox("Output")
        output_layout = QFormLayout(output_group)

        self.jpeg_quality_spin = QSpinBox()
        self.jpeg_quality_spin.setRange(50, 100)
        output_layout.addRow("JPEG quality:", self.jpeg_quality_spin)

        self.crop_all_check, crop_all_container = self._create_checkbox_with_info(
            "Crop all bills (not just fancy)",
            "Generate cropped images for every bill, not just fancy ones.\n\n"
            "• Checked: Save crops for ALL bills (uses more disk space)\n"
            "• Unchecked: Only save crops for bills with fancy patterns\n\n"
            "Useful if you want to keep or manually review all serials."
        )
        output_layout.addRow(crop_all_container)

        self.auto_crop_check, auto_crop_container = self._create_checkbox_with_info(
            "Auto-crop during processing",
            "Automatically generate crops for fancy bills during processing.\n\n"
            "• Checked: Crops generated automatically (default behavior)\n"
            "• Unchecked: No auto-cropping; use manual Crop button/menu\n\n"
            "Disable this to review bills first, then crop selected ones."
        )
        output_layout.addRow(auto_crop_container)

        self.proc_auto_archive_check, auto_archive_container = self._create_checkbox_with_info(
            "File as strap after processing",
            "Automatically file each processed run as the next strap — the same as\n"
            "clicking the File Strap button yourself.\n\n"
            "• Checked: Every manual run is filed as the next strap folder\n"
            "• Unchecked: Click File Strap when you're ready to file the run\n\n"
            "Straps use one numbering sequence shared with Monitor mode; set where\n"
            "they're filed under Straps Folder on the Folders tab."
        )
        output_layout.addRow(auto_archive_container)

        self.archive_copy_mode_check, copy_mode_container = self._create_checkbox_with_info(
            "Keep originals when filing a strap",
            "Copy the bill images into the strap instead of moving them.\n\n"
            "• Checked: Your source images stay put; copies go into the strap\n"
            "• Unchecked: Source images are moved into the strap (like Monitor mode)\n\n"
            "Handy when your input folder is a library you don't want emptied."
        )
        output_layout.addRow(copy_mode_container)

        self.extract_plate_info_check, plate_info_container = self._create_checkbox_with_info(
            "Extract plate and series info",
            "Extract additional info from bills: series year, front plate, back plate.\n\n"
            "• Checked: Runs additional OCR on detected regions (slower)\n"
            "• Unchecked: Only extracts serial number (faster)\n\n"
            "Useful for detailed record keeping or research."
        )
        output_layout.addRow(plate_info_container)

        layout.addWidget(output_group)

        # Autosave settings
        autosave_group = QGroupBox("Session Recovery")
        autosave_layout = QFormLayout(autosave_group)

        self.autosave_check, autosave_container = self._create_checkbox_with_info(
            "Enable autosave",
            "Periodically save session state for crash recovery.\n\n"
            "If the app crashes or power is lost, you can restore\n"
            "your progress when you restart.\n\n"
            "Recovery file: .session_recovery.json in app folder"
        )
        autosave_layout.addRow(autosave_container)

        self.autosave_interval_spin = QSpinBox()
        self.autosave_interval_spin.setRange(10, 300)
        self.autosave_interval_spin.setSingleStep(10)
        self.autosave_interval_spin.setSuffix(" seconds")
        interval_container = self._create_widget_with_info(
            self.autosave_interval_spin,
            "How often to save session state.\n\n"
            "• 10-30s: Frequent saves, minimal data loss\n"
            "• 60-120s: Balanced performance/protection\n"
            "• 180-300s: Less frequent, lower overhead\n\n"
            "Default: 30 seconds"
        )
        autosave_layout.addRow("Save interval:", interval_container)

        layout.addWidget(autosave_group)

        layout.addStretch()

    def _setup_ui_tab(self, tab: QWidget):
        """Setup the UI settings tab."""
        layout = QVBoxLayout(tab)

        # Appearance
        appearance_group = QGroupBox("Appearance")
        appearance_layout = QFormLayout(appearance_group)

        self.theme_combo = QComboBox()
        self.theme_combo.addItem("System Default", "system")
        self.theme_combo.addItem("Light", "light")
        self.theme_combo.addItem("Dark", "dark")
        appearance_layout.addRow("Theme:", self.theme_combo)

        # Font size for accessibility
        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(8, 24)
        self.font_size_spin.setSingleStep(1)
        self.font_size_spin.setSuffix(" pt")
        appearance_layout.addRow("Font size:", self.font_size_spin)

        font_hint = QLabel("Larger fonts for easier reading (default: 10 pt)")
        font_hint.setStyleSheet("color: gray; font-size: 11px;")
        appearance_layout.addRow("", font_hint)

        # Default fancy color
        fancy_color_layout = QHBoxLayout()
        self.fancy_color_btn = QPushButton()
        self.fancy_color_btn.setMinimumWidth(80)
        self.fancy_color_btn.setMaximumWidth(80)
        self.fancy_color_btn.clicked.connect(self._pick_fancy_color)
        fancy_color_layout.addWidget(self.fancy_color_btn)
        fancy_color_layout.addStretch()
        appearance_layout.addRow("Default Fancy Color:", fancy_color_layout)

        fancy_color_hint = QLabel("Color for fancy bills without pattern-specific colors")
        fancy_color_hint.setStyleSheet("color: gray; font-size: 11px;")
        appearance_layout.addRow("", fancy_color_hint)

        layout.addWidget(appearance_group)

        # Updates
        updates_group = QGroupBox("Updates")
        updates_layout = QVBoxLayout(updates_group)
        self.check_updates_check = QCheckBox("Check for updates on startup")
        self.check_updates_check.setToolTip(
            "On launch, quietly check GitHub for a newer release and offer to "
            "install it. You can always check manually via Help → Check for Updates.")
        updates_layout.addWidget(self.check_updates_check)
        layout.addWidget(updates_group)

        layout.addStretch()

    def _setup_export_tab(self, tab: QWidget):
        """Setup the export settings tab."""
        layout = QVBoxLayout(tab)

        # Auto-export options
        auto_group = QGroupBox("Auto-Export After Processing")
        auto_layout = QFormLayout(auto_group)

        self.auto_csv_check = QCheckBox("Automatically generate CSV")
        auto_layout.addRow(self.auto_csv_check)

        self.auto_summary_check = QCheckBox("Automatically generate summary text file")
        auto_layout.addRow(self.auto_summary_check)

        layout.addWidget(auto_group)

        # Default format
        format_group = QGroupBox("Manual Export Format")
        format_layout = QFormLayout(format_group)

        self.format_combo = QComboBox()
        self.format_combo.addItem("CSV", "csv")
        self.format_combo.addItem("Excel", "excel")
        self.format_combo.addItem("HTML Report", "html")
        format_layout.addRow("Format:", self.format_combo)

        layout.addWidget(format_group)

        layout.addStretch()
    def _setup_folders_tab(self, tab: QWidget):
        """Setup the Folders tab (straps + review locations)."""
        layout = QVBoxLayout(tab)

        dirs_group = QGroupBox("Folders")
        dirs_layout = QFormLayout(dirs_group)

        # Scanner output folder: the visible per-user folder the scanner dumps into
        # and Monitor Folder watches; finished straps are filed into its "Straps"
        # subfolder. Default ~/DollarDetective. Manual processing is unaffected.
        self.data_folder_edit = QLineEdit()
        self.data_folder_edit.setPlaceholderText("~/DollarDetective (default)")
        data_layout = QHBoxLayout()
        data_layout.addWidget(self.data_folder_edit)
        data_btn = QPushButton("Browse…")
        data_btn.setToolTip("Choose the folder")
        data_btn.clicked.connect(self._browse_data_dir)
        data_layout.addWidget(data_btn)
        data_open_btn = QPushButton("Open")
        data_open_btn.setToolTip("Open this folder in your file browser")
        data_open_btn.clicked.connect(self._open_data_dir)
        data_layout.addWidget(data_open_btn)
        dirs_layout.addRow("Scanner Output Folder:", data_layout)

        self.data_folder_hint = QLabel(
            "Your scanner saves here and the Monitor Folder button watches it; "
            "finished straps are filed into a 'Straps' subfolder. "
            "Blank = a 'DollarDetective' folder in your home folder.")
        self.data_folder_hint.setStyleSheet("color: gray; font-size: 11px;")
        self.data_folder_hint.setWordWrap(True)
        dirs_layout.addRow("", self.data_folder_hint)
        # Soft OneDrive note updates live as the field changes.
        self.data_folder_edit.textChanged.connect(self._update_data_folder_hint)

        # Straps folder: where finished straps are filed. Chosen BEFORE its naming
        # below, since the folder is the destination the names live in.
        self.archive_dir_edit = QLineEdit()
        self.archive_dir_edit.setPlaceholderText("Directory for completed straps...")
        archive_layout = QHBoxLayout()
        archive_layout.addWidget(self.archive_dir_edit)
        archive_btn = QPushButton()
        archive_btn.setIcon(archive_btn.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        archive_btn.setMaximumWidth(34)
        archive_btn.clicked.connect(self._browse_archive_dir)
        archive_layout.addWidget(archive_btn)
        dirs_layout.addRow("Straps Folder:", archive_layout)

        archive_hint = QLabel("Where finished straps are filed. Blank = a 'Straps' subfolder of the Scanner Output Folder.")
        archive_hint.setStyleSheet("color: gray; font-size: 11px;")
        dirs_layout.addRow("", archive_hint)

        # Strap folder naming.
        self.batch_name_combo = QComboBox()
        self._batch_fmt_values = ["number", "date", "number_date", "date_number"]
        self.batch_name_combo.addItems([
            "Number  (001)",
            "Date  (2026-09-25)",
            "Number + Date  (001 - 2026-09-25)",
            "Date + Number  (2026-09-25 - 001)",
        ])
        dirs_layout.addRow("Strap Folder Names:", self.batch_name_combo)

        # Starting strap number — continue an existing sequence (e.g. 824). Shown as
        # the NEXT number; stored as counter = next-1.
        self.next_batch_spin = QSpinBox()
        self.next_batch_spin.setRange(1, 999999)
        self.next_batch_spin.setToolTip(
            "The number the next numbered strap folder will use. Set it to continue "
            "an existing sequence (e.g. 824). Applies to the Number formats.")
        dirs_layout.addRow("Strap Start Number:", self.next_batch_spin)

        # Review directory
        self.review_dir_edit = QLineEdit()
        self.review_dir_edit.setPlaceholderText("Where 'Save for Review' copies bills...")
        review_layout = QHBoxLayout()
        review_layout.addWidget(self.review_dir_edit)
        review_btn = QPushButton()
        review_btn.setIcon(review_btn.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        review_btn.setMaximumWidth(34)
        review_btn.clicked.connect(self._browse_review_dir)
        review_layout.addWidget(review_btn)
        dirs_layout.addRow("Review Directory:", review_layout)

        review_hint = QLabel(
            "Where 'Save for Review' copies flagged bills — and what "
            "Export Review Bundle packs. Blank = a 'review' folder in the app's "
            "own data folder.")
        review_hint.setWordWrap(True)
        review_hint.setStyleSheet("color: gray; font-size: 11px;")
        dirs_layout.addRow("", review_hint)

        # Crop folder: subfolder name for the generated crops (auto-appended as
        # <input>/<name> when picking a folder).
        self.output_subfolder_edit = QLineEdit()
        self.output_subfolder_edit.setPlaceholderText("fancy_bills")
        dirs_layout.addRow("Crop Folder:", self.output_subfolder_edit)

        output_sub_hint = QLabel(
            "Name of the subfolder the generated crops are saved into — inside the "
            "processed folder when you Process manually, or inside each strap when "
            "scanning. Blank = fancy_bills")
        output_sub_hint.setStyleSheet("color: gray; font-size: 11px;")
        output_sub_hint.setWordWrap(True)
        dirs_layout.addRow("", output_sub_hint)

        # Working directory (moved here from Interface so all folder settings live
        # together): where file-browse dialogs start.
        self.working_dir_edit = QLineEdit()
        self.working_dir_edit.setPlaceholderText("Starting directory for file browse dialogs...")
        working_layout = QHBoxLayout()
        working_layout.addWidget(self.working_dir_edit)
        working_btn = QPushButton()
        working_btn.setIcon(working_btn.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        working_btn.setMaximumWidth(34)
        working_btn.clicked.connect(self._browse_working_dir)
        working_layout.addWidget(working_btn)
        dirs_layout.addRow("Working Directory:", working_layout)

        working_hint = QLabel("Browse dialogs will start here instead of your home folder")
        working_hint.setStyleSheet("color: gray; font-size: 11px;")
        dirs_layout.addRow("", working_hint)

        layout.addWidget(dirs_group)
        layout.addStretch()


    def _setup_scanner_tab(self, tab: QWidget):
        """Setup the direct feed-scanner control tab."""
        layout = QVBoxLayout(tab)

        enable_group = QGroupBox("Direct Scanner Control")
        eg = QVBoxLayout(enable_group)
        self.scanner_enabled_check = QCheckBox(
            "Let Dollar Detective scan directly from a feed scanner")
        self.scanner_enabled_check.setChecked(self.settings.scanner.enabled)
        self.scanner_enabled_check.setToolTip(
            "When on, a Scan button appears in Monitor mode. It drives a supported "
            "feed scanner directly -- you don't open the scanner's own software.")
        eg.addWidget(self.scanner_enabled_check)

        # Detected-device row + Detect button.
        dev_row = QHBoxLayout()
        self.scanner_device_combo = QComboBox()
        dev_row.addWidget(self.scanner_device_combo, 1)
        self.scanner_detect_btn = QPushButton("Detect")
        self.scanner_detect_btn.clicked.connect(self._detect_scanners)
        dev_row.addWidget(self.scanner_detect_btn)
        self.scanner_test_btn = QPushButton("Test My Scanner…")
        self.scanner_test_btn.setToolTip(
            "Step-by-step check of what your scanner can do, with a report you can send")
        self.scanner_test_btn.clicked.connect(self._open_scanner_test)
        dev_row.addWidget(self.scanner_test_btn)
        eg.addLayout(dev_row)

        self.scanner_status_label = QLabel("")
        self.scanner_status_label.setStyleSheet("color:#888;")
        self.scanner_status_label.setWordWrap(True)
        eg.addWidget(self.scanner_status_label)
        layout.addWidget(enable_group)

        opt_group = QGroupBox("Scan Options")
        og = QFormLayout(opt_group)
        self.scanner_dpi_combo = QComboBox()
        self.scanner_dpi_combo.addItem("300 dpi (faster)", 300)
        self.scanner_dpi_combo.addItem("600 dpi (finer)", 600)
        ix = self.scanner_dpi_combo.findData(int(self.settings.scanner.dpi))
        self.scanner_dpi_combo.setCurrentIndex(ix if ix >= 0 else 0)
        og.addRow("Resolution:", self.scanner_dpi_combo)

        self.scanner_driver_combo = QComboBox()
        self.scanner_driver_combo.addItem("Automatic (TWAIN if available, else WIA)", "auto")
        self.scanner_driver_combo.addItem("TWAIN (scanner maker's driver: own crop + straighten)", "twain")
        self.scanner_driver_combo.addItem("WIA (Windows' built-in scanning)", "wia")
        ix = self.scanner_driver_combo.findData(getattr(self.settings.scanner, "driver", "auto"))
        self.scanner_driver_combo.setCurrentIndex(ix if ix >= 0 else 0)
        if sys.platform == "win32":
            og.addRow("Windows driver:", self.scanner_driver_combo)
        else:
            self.scanner_driver_combo.setVisible(False)

        self.scanner_duplex_check = QCheckBox("Scan both sides in one pass")
        self.scanner_duplex_check.setChecked(self.settings.scanner.duplex)
        og.addRow("Duplex:", self.scanner_duplex_check)

        self.scanner_autostart_check = QCheckBox(
            "Start scanning automatically when bills are placed in the feeder")
        self.scanner_autostart_check.setChecked(self.settings.scanner.auto_start)
        og.addRow("Auto-start:", self.scanner_autostart_check)
        layout.addWidget(opt_group)

        info = QLabel(
            "Supported: on Windows, feed scanners with a WIA driver (e.g. Epson "
            "FastFoto FF-640, Canon imageFORMULA R40) -- close the scanner's own "
            "software first. On Linux, the Epson FastFoto FF-640 (direct USB). If "
            "your scanner isn't supported, keep using its own software with "
            "Monitor mode.")
        info.setWordWrap(True)
        info.setStyleSheet("color:#888; font-size:11px;")
        layout.addWidget(info)
        layout.addStretch()

        self._detect_scanners()   # populate the device list on open

    def _open_scanner_test(self):
        """Run the Scanner Test (via the main window when we have one, so it
        can pause auto-start and refuse while a scan is running)."""
        main = self.parent()
        if main is not None and hasattr(main, "open_scanner_test"):
            main.open_scanner_test()
        else:
            from .scanner_lab_dialog import ScannerLabDialog
            ScannerLabDialog(self.settings, self).exec()
        # The test may have saved scanner settings -- reflect them here.
        sc = self.settings.scanner
        self.scanner_enabled_check.setChecked(sc.enabled)
        self.scanner_duplex_check.setChecked(sc.duplex)
        self._detect_scanners()

    def _detect_scanners(self):
        """Fill the device dropdown from a live scan for connected scanners."""
        self.scanner_device_combo.clear()
        self.scanner_device_combo.addItem("Auto-detect", "auto")
        found = []
        can_detect_paper = False
        try:
            from dollar_detective.scanner import available_backends
            for backend in available_backends():
                can_detect_paper |= bool(getattr(backend, "can_detect_paper", False))
                try:
                    for d in backend.list_devices():
                        self.scanner_device_combo.addItem(f"{d.name}", d.id)
                        found.append(d.name)
                except Exception:
                    pass
        except Exception:
            pass
        # Auto-start needs a "paper in feeder" sensor read the backend may lack
        # (WinRT/WIA on Windows has none) -- say so rather than silently ignore it.
        self.scanner_autostart_check.setEnabled(can_detect_paper)
        self.scanner_autostart_check.setToolTip(
            "" if can_detect_paper else
            "Not available for this scanner on this system -- click Scan to start.")
        # Restore the saved selection.
        ix = self.scanner_device_combo.findData(self.settings.scanner.device)
        if ix >= 0:
            self.scanner_device_combo.setCurrentIndex(ix)
        if found:
            self.scanner_status_label.setText("Detected: " + ", ".join(found))
        else:
            self.scanner_status_label.setText(
                "No scanner detected. Connect and power on a supported scanner, "
                "then click Detect.")

    def _setup_ai_tab(self, tab: QWidget):
        """Setup the AI-assisted pattern generation settings tab."""
        layout = QVBoxLayout(tab)

        # Provider settings
        provider_group = QGroupBox("AI Provider")
        provider_layout = QFormLayout(provider_group)

        self.ai_provider_combo = QComboBox()
        self.ai_provider_combo.addItem("(Not configured)", "")
        self.ai_provider_combo.addItem("Anthropic (Claude)", "anthropic")
        self.ai_provider_combo.addItem("OpenAI (GPT)", "openai")
        self.ai_provider_combo.currentIndexChanged.connect(self._on_ai_provider_changed)
        provider_layout.addRow("Provider:", self.ai_provider_combo)

        layout.addWidget(provider_group)

        # API Keys - separate fields for each provider
        keys_group = QGroupBox("API Keys")
        keys_layout = QFormLayout(keys_group)

        # Anthropic API Key
        self.anthropic_api_key_edit = QLineEdit()
        self.anthropic_api_key_edit.setEchoMode(QLineEdit.Password)
        self.anthropic_api_key_edit.setPlaceholderText("sk-ant-...")

        anthropic_key_layout = QHBoxLayout()
        anthropic_key_layout.addWidget(self.anthropic_api_key_edit)

        self.show_anthropic_key_btn = QPushButton("Show")
        self.show_anthropic_key_btn.setMaximumWidth(50)
        self.show_anthropic_key_btn.setCheckable(True)
        self.show_anthropic_key_btn.toggled.connect(
            lambda checked: self._toggle_key_visibility(self.anthropic_api_key_edit, self.show_anthropic_key_btn, checked))
        anthropic_key_layout.addWidget(self.show_anthropic_key_btn)

        keys_layout.addRow("Anthropic:", anthropic_key_layout)

        # OpenAI API Key
        self.openai_api_key_edit = QLineEdit()
        self.openai_api_key_edit.setEchoMode(QLineEdit.Password)
        self.openai_api_key_edit.setPlaceholderText("sk-...")

        openai_key_layout = QHBoxLayout()
        openai_key_layout.addWidget(self.openai_api_key_edit)

        self.show_openai_key_btn = QPushButton("Show")
        self.show_openai_key_btn.setMaximumWidth(50)
        self.show_openai_key_btn.setCheckable(True)
        self.show_openai_key_btn.toggled.connect(
            lambda checked: self._toggle_key_visibility(self.openai_api_key_edit, self.show_openai_key_btn, checked))
        openai_key_layout.addWidget(self.show_openai_key_btn)

        keys_layout.addRow("OpenAI:", openai_key_layout)

        key_hint = QLabel("API keys are stored locally in user_settings.yaml")
        key_hint.setStyleSheet("color: gray; font-size: 11px;")
        keys_layout.addRow("", key_hint)

        # Short how-to videos for getting a key from each provider.
        key_help = QLabel(
            'Need a key? How to get one: '
            '<a href="https://www.youtube.com/watch?v=vgncj7MJbVU">Anthropic (Claude)</a>'
            ' &nbsp;·&nbsp; '
            '<a href="https://www.youtube.com/watch?v=OB99E7Y1cMA">OpenAI (GPT)</a>')
        key_help.setOpenExternalLinks(True)
        key_help.setTextInteractionFlags(Qt.TextBrowserInteraction)
        key_help.setStyleSheet("font-size: 11px;")
        keys_layout.addRow("", key_help)

        layout.addWidget(keys_group)

        # Model settings
        model_group = QGroupBox("Model Selection")
        model_layout = QFormLayout(model_group)

        # Anthropic model
        self.anthropic_model_combo = QComboBox()
        self.anthropic_model_combo.addItems([
            "claude-opus-5",
            "claude-sonnet-5",
            "claude-haiku-4-5",
            "claude-opus-4-8",
        ])
        self.anthropic_model_combo.setEditable(True)  # Allow custom model names
        model_layout.addRow("Anthropic Model:", self.anthropic_model_combo)

        # OpenAI model
        self.openai_model_combo = QComboBox()
        self.openai_model_combo.addItems([
            "gpt-5",
            "gpt-5-mini",
            "gpt-4o",
            "gpt-4o-mini",
        ])
        self.openai_model_combo.setEditable(True)  # Allow custom model names
        model_layout.addRow("OpenAI Model:", self.openai_model_combo)

        layout.addWidget(model_group)

        # Test connection
        test_group = QGroupBox("Test Connection")
        test_layout = QVBoxLayout(test_group)

        test_btn_layout = QHBoxLayout()
        self.test_ai_btn = QPushButton("Test Connection")
        self.test_ai_btn.clicked.connect(self._test_ai_connection)
        test_btn_layout.addWidget(self.test_ai_btn)
        test_btn_layout.addStretch()
        test_layout.addLayout(test_btn_layout)

        self.ai_test_result = QLabel("")
        self.ai_test_result.setWordWrap(True)
        test_layout.addWidget(self.ai_test_result)

        layout.addWidget(test_group)

        layout.addStretch()

    def _on_ai_provider_changed(self, index: int):
        """Handle AI provider selection change."""
        provider = self.ai_provider_combo.currentData()
        # Could enable/disable relevant model combo based on provider
        # For now, just clear test result
        self.ai_test_result.setText("")

    def _toggle_key_visibility(self, edit: QLineEdit, btn: QPushButton, checked: bool):
        """Toggle API key visibility for a specific field."""
        if checked:
            edit.setEchoMode(QLineEdit.Normal)
            btn.setText("Hide")
        else:
            edit.setEchoMode(QLineEdit.Password)
            btn.setText("Show")

    def _test_ai_connection(self):
        """Test the AI API connection."""
        provider = self.ai_provider_combo.currentData()

        if not provider:
            self.ai_test_result.setText("Please select a provider first.")
            self.ai_test_result.setStyleSheet("color: orange;")
            return

        # Get the API key for the selected provider
        if provider == "anthropic":
            api_key = self.anthropic_api_key_edit.text().strip()
        elif provider == "openai":
            api_key = self.openai_api_key_edit.text().strip()
        else:
            api_key = ""

        if not api_key:
            self.ai_test_result.setText(f"Please enter an API key for {provider}.")
            self.ai_test_result.setStyleSheet("color: orange;")
            return

        self.ai_test_result.setText("Testing connection...")
        self.ai_test_result.setStyleSheet("color: gray;")

        # Force UI update
        from PySide6.QtWidgets import QApplication
        QApplication.processEvents()

        try:
            if provider == "anthropic":
                model = self.anthropic_model_combo.currentText()
                self._test_anthropic(api_key, model)
            elif provider == "openai":
                model = self.openai_model_combo.currentText()
                self._test_openai(api_key, model)
        except Exception as e:
            self.ai_test_result.setText(f"Error: {str(e)}")
            self.ai_test_result.setStyleSheet("color: red;")

    def _test_anthropic(self, api_key: str, model: str):
        """Test Anthropic API connection."""
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            response = client.messages.create(
                model=model,
                max_tokens=10,
                messages=[{"role": "user", "content": "Say 'OK'"}]
            )
            self.ai_test_result.setText(f"✓ Connected to Anthropic ({model})")
            self.ai_test_result.setStyleSheet("color: green;")
        except ImportError:
            self.ai_test_result.setText("Error: 'anthropic' package not installed.\nRun: pip install anthropic")
            self.ai_test_result.setStyleSheet("color: red;")
        except Exception as e:
            self.ai_test_result.setText(f"Error: {str(e)}")
            self.ai_test_result.setStyleSheet("color: red;")

    def _test_openai(self, api_key: str, model: str):
        """Test OpenAI API connection."""
        try:
            import openai
            client = openai.OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=model,
                max_tokens=10,
                messages=[{"role": "user", "content": "Say 'OK'"}]
            )
            self.ai_test_result.setText(f"✓ Connected to OpenAI ({model})")
            self.ai_test_result.setStyleSheet("color: green;")
        except ImportError:
            self.ai_test_result.setText("Error: 'openai' package not installed.\nRun: pip install openai")
            self.ai_test_result.setStyleSheet("color: red;")
        except Exception as e:
            self.ai_test_result.setText(f"Error: {str(e)}")
            self.ai_test_result.setStyleSheet("color: red;")

    def _open_debug_log(self):
        """Open debug_log.txt in the OS default text viewer."""
        from dollar_detective.debug_logger import get_log_path
        path = get_log_path()
        if path and Path(path).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        else:
            QMessageBox.information(
                self, "Debug Log",
                "No debug log yet.\n\nEnable \"Write processing debug log\" and "
                "run a batch first."
            )

    def _load_settings(self):
        """Load current settings into the UI."""
        # Processing
        self.confidence_spin.setValue(self.settings.processing.confidence_threshold)
        self.multipass_check.setChecked(self.settings.processing.multi_pass_detection)
        self.max_passes_spin.setValue(self.settings.processing.max_detection_passes)
        self.gpu_check.setChecked(self.settings.processing.gpu_acceleration)
        self.debug_log_check.setChecked(self.settings.processing.debug_logging)
        self.verify_pairs_check.setChecked(self.settings.processing.verify_pairs)
        self.jpeg_quality_spin.setValue(self.settings.processing.jpeg_quality)
        self.crop_all_check.setChecked(self.settings.processing.crop_all)
        self.auto_crop_check.setChecked(self.settings.processing.auto_crop)
        self.proc_auto_archive_check.setChecked(self.settings.processing.auto_archive)
        self.archive_copy_mode_check.setChecked(self.settings.processing.archive_copy_mode)
        self.extract_plate_info_check.setChecked(self.settings.processing.extract_plate_info)

        # Autosave
        self.autosave_check.setChecked(self.settings.autosave.enabled)
        self.autosave_interval_spin.setValue(self.settings.autosave.interval_seconds)

        # UI
        idx = self.theme_combo.findData(self.settings.ui.theme)
        if idx >= 0:
            self.theme_combo.setCurrentIndex(idx)
        self.font_size_spin.setValue(self.settings.ui.font_size)
        self.check_updates_check.setChecked(self.settings.ui.check_updates_on_startup)
        self._fancy_color = self.settings.ui.default_fancy_color or "#2e7d32"
        self._update_fancy_color_button()
        self.working_dir_edit.setText(self.settings.ui.default_working_dir)

        # Export
        idx = self.format_combo.findData(self.settings.export.default_format)
        if idx >= 0:
            self.format_combo.setCurrentIndex(idx)
        self.auto_csv_check.setChecked(self.settings.export.auto_export_csv)
        self.auto_summary_check.setChecked(self.settings.export.auto_export_summary)

        # Folders
        self.data_folder_edit.setText(self.settings.processing.data_folder)
        try:
            self.batch_name_combo.setCurrentIndex(
                self._batch_fmt_values.index(self.settings.processing.batch_name_format))
        except ValueError:
            self.batch_name_combo.setCurrentIndex(0)
        # Show the NEXT number (counter is the last-used one).
        self.next_batch_spin.setValue(int(self.settings.processing.batch_counter or 0) + 1)
        self._update_data_folder_hint()
        self.archive_dir_edit.setText(self.settings.processing.archive_directory)
        self.review_dir_edit.setText(self.settings.ui.review_directory)
        self.output_subfolder_edit.setText(self.settings.processing.output_subfolder)

        # AI
        provider = self.settings.ai.provider
        idx = self.ai_provider_combo.findData(provider)
        if idx >= 0:
            self.ai_provider_combo.setCurrentIndex(idx)
        self.anthropic_api_key_edit.setText(self.settings.ai.anthropic_api_key)
        self.openai_api_key_edit.setText(self.settings.ai.openai_api_key)
        self.anthropic_model_combo.setCurrentText(self.settings.ai.anthropic_model)
        self.openai_model_combo.setCurrentText(self.settings.ai.openai_model)

    def _save_settings(self):
        """Save UI values to settings."""
        # Processing
        self.settings.processing.confidence_threshold = self.confidence_spin.value()
        self.settings.processing.multi_pass_detection = self.multipass_check.isChecked()
        self.settings.processing.max_detection_passes = self.max_passes_spin.value()
        self.settings.processing.gpu_acceleration = self.gpu_check.isChecked()
        self.settings.processing.debug_logging = self.debug_log_check.isChecked()
        self.settings.processing.verify_pairs = self.verify_pairs_check.isChecked()
        self.settings.processing.jpeg_quality = self.jpeg_quality_spin.value()
        self.settings.processing.crop_all = self.crop_all_check.isChecked()
        self.settings.processing.auto_crop = self.auto_crop_check.isChecked()
        self.settings.processing.auto_archive = self.proc_auto_archive_check.isChecked()
        self.settings.processing.archive_copy_mode = self.archive_copy_mode_check.isChecked()
        self.settings.processing.extract_plate_info = self.extract_plate_info_check.isChecked()

        # Autosave
        self.settings.autosave.enabled = self.autosave_check.isChecked()
        self.settings.autosave.interval_seconds = self.autosave_interval_spin.value()

        # UI
        self.settings.ui.theme = self.theme_combo.currentData()
        self.settings.ui.font_size = self.font_size_spin.value()
        self.settings.ui.check_updates_on_startup = self.check_updates_check.isChecked()
        self.settings.ui.default_fancy_color = self._fancy_color
        self.settings.ui.default_working_dir = self.working_dir_edit.text()

        # Export
        self.settings.export.default_format = self.format_combo.currentData()
        self.settings.export.auto_export_csv = self.auto_csv_check.isChecked()
        self.settings.export.auto_export_summary = self.auto_summary_check.isChecked()

        # Folders
        self.settings.processing.data_folder = self.data_folder_edit.text().strip()
        self.settings.processing.batch_name_format = \
            self._batch_fmt_values[self.batch_name_combo.currentIndex()]
        # Store next-1 so make_batch_dir's counter+1 yields the number shown.
        self.settings.processing.batch_counter = max(0, self.next_batch_spin.value() - 1)
        self.settings.processing.archive_directory = self.archive_dir_edit.text().strip()
        self.settings.ui.review_directory = self.review_dir_edit.text().strip()
        self.settings.processing.output_subfolder = self.output_subfolder_edit.text().strip() or "fancy_bills"

        # AI
        # Scanner settings
        self.settings.scanner.enabled = self.scanner_enabled_check.isChecked()
        self.settings.scanner.device = self.scanner_device_combo.currentData() or "auto"
        self.settings.scanner.driver = self.scanner_driver_combo.currentData() or "auto"
        self.settings.scanner.dpi = int(self.scanner_dpi_combo.currentData() or 300)
        self.settings.scanner.duplex = self.scanner_duplex_check.isChecked()
        self.settings.scanner.auto_start = self.scanner_autostart_check.isChecked()

        self.settings.ai.provider = self.ai_provider_combo.currentData() or ""
        self.settings.ai.anthropic_api_key = self.anthropic_api_key_edit.text()
        self.settings.ai.openai_api_key = self.openai_api_key_edit.text()
        self.settings.ai.anthropic_model = self.anthropic_model_combo.currentText()
        self.settings.ai.openai_model = self.openai_model_combo.currentText()

    def _save_and_accept(self):
        """Save settings and close."""
        self._save_settings()
        self.accept()

    def _restore_defaults(self):
        """Restore default settings."""
        from dollar_detective.settings_manager import ProcessingSettings, UISettings, ExportSettings, AutosaveSettings, AISettings

        # Reset to defaults
        self.settings.processing = ProcessingSettings()
        self.settings.ui = UISettings()
        self.settings.export = ExportSettings()
        self.settings.autosave = AutosaveSettings()
        self.settings.ai = AISettings()

        # Reset fancy color
        self._fancy_color = "#2e7d32"

        # Reload UI
        self._load_settings()

    def _browse_working_dir(self):
        """Browse for default working directory."""
        folder = QFileDialog.getExistingDirectory(
            self, "Select Default Working Directory",
            self.working_dir_edit.text() or str(Path.home())
        )
        if folder:
            self.working_dir_edit.setText(folder)

    def _pick_fancy_color(self):
        """Open color picker for default fancy color."""
        current_color = QColor(self._fancy_color)
        color = QColorDialog.getColor(current_color, self, "Select Default Fancy Color")
        if color.isValid():
            self._fancy_color = color.name()
            self._update_fancy_color_button()

    def _update_fancy_color_button(self):
        """Update the fancy color button's appearance."""
        color = QColor(self._fancy_color)
        # Calculate text color based on brightness
        brightness = (color.red() * 299 + color.green() * 587 + color.blue() * 114) / 1000
        text_color = "#000000" if brightness > 128 else "#ffffff"
        self.fancy_color_btn.setStyleSheet(
            f"background-color: {self._fancy_color}; color: {text_color}; border: 1px solid #555;"
        )
        self.fancy_color_btn.setText(self._fancy_color)

    def _browse_data_dir(self):
        """Browse for the data (Straps) folder."""
        from dollar_detective.resource_path import content_dir
        start = self.data_folder_edit.text().strip() or str(content_dir())
        folder = QFileDialog.getExistingDirectory(self, "Select Scanner Output Folder", start)
        if folder:
            self.data_folder_edit.setText(folder)

    def _open_data_dir(self):
        """Open the current data folder in the OS file browser."""
        from dollar_detective.resource_path import content_dir
        import subprocess
        chosen = self.data_folder_edit.text().strip()
        target = Path(chosen).expanduser() if chosen else content_dir()
        try:
            target.mkdir(parents=True, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(str(target))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(target)])
            else:
                subprocess.Popen(["xdg-open", str(target)])
        except Exception:
            pass

    def _update_data_folder_hint(self):
        """Soft note if the chosen data folder looks like it's inside OneDrive."""
        from dollar_detective.resource_path import is_in_onedrive
        chosen = self.data_folder_edit.text().strip()
        if chosen and is_in_onedrive(chosen):
            self.data_folder_hint.setText(
                "⚠ This looks like a OneDrive folder — OneDrive may sync your "
                "scans and can cause slowdowns/conflicts. A non-OneDrive folder is safer.")
            self.data_folder_hint.setStyleSheet("color: #c07a2b; font-size: 11px;")
        else:
            self.data_folder_hint.setText(
                "Your scanner saves here and the Monitor Folder button watches it; "
                "finished straps are filed into a 'Straps' subfolder. "
                "Blank = a 'DollarDetective' folder in your home folder.")
            self.data_folder_hint.setStyleSheet("color: gray; font-size: 11px;")

    def _browse_archive_dir(self):
        """Browse for the Straps folder."""
        folder = QFileDialog.getExistingDirectory(
            self, "Select Straps Folder",
            self.archive_dir_edit.text() or str(Path.home())
        )
        if folder:
            self.archive_dir_edit.setText(folder)

    def _browse_review_dir(self):
        """Browse for review directory."""
        folder = QFileDialog.getExistingDirectory(
            self, "Select Review Directory",
            self.review_dir_edit.text() or str(Path.home())
        )
        if folder:
            self.review_dir_edit.setText(folder)
