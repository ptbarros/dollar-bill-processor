"""
Main Window - Dollar Detective GUI
The central window containing all GUI components.
"""

import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QStatusBar, QMenuBar, QMenu, QFileDialog, QMessageBox,
    QProgressBar, QLabel, QPushButton
)
from PySide6.QtCore import Qt, Signal, Slot, QThread, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut, QPixmap, QImage

# Import our components
from .processing_panel import ProcessingPanel
from .results_list import ResultsList
from .preview_panel import PreviewPanel
from .layout_manager import (
    LayoutManager, LAYOUT_CLASSIC, LAYOUT_WIDE_PREVIEW,
    LAYOUT_DETAILS_RIGHT, LAYOUT_NAMES
)

# Import backend
sys.path.insert(0, str(Path(__file__).parent.parent))
from dollar_detective.settings_manager import SettingsManager, get_settings
from dollar_detective.version import get_version_string
from dollar_detective.correction_manager import CorrectionManager
from dollar_detective.session_recovery import SessionRecoveryManager, get_recovery_manager
from dollar_detective.debug_logger import dlog, fingerprint


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()

        # Load settings
        self.settings = get_settings()
        # run_gui() already applied the app stylesheet for this theme/font before
        # the window was created; record it so _apply_theme_and_font skips a
        # redundant global re-apply (which re-polishes every widget and can crash
        # Qt on macOS as the Settings dialog closes).
        self._applied_theme = self.settings.ui.theme
        self._applied_font_size = self.settings.ui.font_size
        # Apply any saved overlay-color overrides to the shared palette at startup.
        try:
            from dollar_detective import serial_overlay
            serial_overlay.set_overlay_overrides(self.settings.get_overlay_colors())
        except Exception:
            pass
        # First run after an install/update: if the version we last launched as
        # differs from the current one, the FIRST Process pays a one-time cold cost
        # (the GPU engine's torch/CUDA DLLs get scanned by AV + the driver builds its
        # kernel cache), which can take up to ~90s. Flag it so that first run shows a
        # clear "initializing" notice in the big processing overlay instead of a
        # silent long wait. Stamp the new version now so the notice shows only once.
        self._first_run_after_update = False
        try:
            from dollar_detective.version import __version__ as _cur_ver
            if self.settings.get_last_run_version() != _cur_ver:
                self._first_run_after_update = True
                self.settings.set_last_run_version(_cur_ver)
        except Exception:
            pass

        self.correction_manager = CorrectionManager()
        self.recovery_manager = get_recovery_manager()

        # Processing state
        self.processor = None
        self.current_results = []
        self.is_processing = False


        # Autosave state
        self._session_dirty = False
        self._current_input_dir = ""

        # Debounce for alignment warnings (prevent spam during batch load)
        self._last_align_warning_time = 0

        # Monitor mode (Option A): while watching, collect scans as they arrive;
        # the user clicks Stop (toggles Watch off) to file them into one Straps
        # batch and run the normal processing on it. (Manual Stop -- NOT quiet-
        # detection -- because a strap is fed in several passes with gaps between,
        # so any auto-timeout would wrongly split one strap into several batches.)
        self._monitor_active = False
        self._monitor_watch_dir = None
        self._monitor_watcher = None          # FileWatcher thread
        self._monitor_new_files = set()       # scans collected since watching began
        self._monitor_run_active = False      # a monitor-triggered process is in flight

        # EXPERIMENTAL live-processing (process scans in chunks while scanning).
        self._live_mode = False               # this scan session is processing live
        self._live_batch_dir = None
        self._live_pending = []               # settled scans not yet chunked (arrival order)
        self._live_busy = False               # a chunk ProcessingThread is running
        self._live_stopping = False           # Stop pressed; flush remainder then finalize
        self._live_finalized = False
        self._live_next_position = 0
        self._live_total = 0
        self._live_fancy = 0
        self._live_review = 0
        self._live_processor = None           # warm processor reused across chunks
        self._live_part_seq = 0
        self._live_thread = None              # current chunk thread
        self._live_thread_refs = []           # keep chunk threads alive until finalize
        self._parked_threads = []             # QThreads stopping but not yet finished
                                              # (kept referenced so GC can't delete a
                                              # running QThread -> hard crash)

        # Setup UI
        self._setup_ui()
        self._setup_menus()
        self._setup_shortcuts()
        self._setup_statusbar()
        self._restore_geometry()
        self._setup_autosave_timer()
        self._setup_preview_debounce()
        self._apply_settings()  # Apply font size and other settings

        self.setWindowTitle("Dollar Detective")

        # Log a one-off machine snapshot (CPU/GPU/RAM/OS + ONNX providers) to the
        # debug log for support/diagnostics. Off-thread: some probes shell out.
        try:
            # Import onnxruntime HERE, on the main thread, first. The SYSINFO thread
            # imports it too (edition + provider list); doing that FIRST import on a
            # background thread trips PySide6's feature-import hook (inspect.getsource
            # over the frozen module), which has raced the GUI thread into a startup
            # access violation (see crash.log). Once imported here it is a cached
            # no-op on the thread. Harmless if onnxruntime isn't bundled (CUDA uses
            # torch); the probe just reports nothing.
            try:
                import onnxruntime  # noqa: F401
            except Exception:
                pass
            import threading
            from dollar_detective import system_info
            threading.Thread(target=system_info.log_system_info, daemon=True).start()
        except Exception:
            pass

        # Populate the toolbar profile picker + show the active denomination.
        self._refresh_profile_picker()
        self._refresh_process_denomination()

        # Watch the prices file (if it already exists) so an external edit
        # auto-reloads even before the user opens it this session.
        try:
            from dollar_detective import pattern_prices
            pp = pattern_prices.prices_path()
            if pp.exists():
                self._watch_prices_file(pp)
        except Exception:
            pass

        # Check for recovery on startup (after UI is ready)
        QTimer.singleShot(100, self._check_for_recovery)

        # Background check for app updates (silent unless one is available).
        if getattr(self.settings.ui, 'check_updates_on_startup', True):
            QTimer.singleShot(1500, lambda: self._start_update_check(manual=False))

    def _setup_ui(self):
        """Setup the main UI layout."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        self.main_layout = QVBoxLayout(central_widget)
        self.main_layout.setContentsMargins(8, 8, 8, 8)
        self.main_layout.setSpacing(8)

        # Top toolbar area
        self.processing_panel = ProcessingPanel()
        self.processing_panel.process_requested.connect(self._on_process_requested)
        self.processing_panel.organize_requested.connect(self._on_organize_requested)
        self.processing_panel.profile_changed.connect(self._on_profile_changed)
        self.processing_panel.stop_requested.connect(self._on_stop_requested)
        self.processing_panel.archive_requested.connect(self._on_archive_requested)
        self.processing_panel.watch_toggled.connect(self._on_watch_toggled)
        self.processing_panel.mode_about_to_change.connect(self._capture_pre_mode_geo)
        self.processing_panel.mode_changed.connect(self._on_panel_mode_changed)
        self.processing_panel.open_folders_settings.connect(self._on_folders_settings)
        self.processing_panel.scan_requested.connect(self._on_scan_requested)

        # Direct feed-scanner control: when the user has enabled it in Settings →
        # Scanner AND a supported scanner is connected, reveal the Monitor "Scan"
        # button. A timer polls the feeder so scanning can auto-start on paper.
        self._scanner_backend = None
        self._scan_thread = None
        self._scan_counter = None   # monotonic FastFoto number across scans this session
        self._feeder_timer = QTimer(self)
        self._feeder_timer.setInterval(2000)
        self._feeder_timer.timeout.connect(self._poll_feeder)
        self._refresh_scanner_availability()
        self._update_watch_info()  # seed the Scan-mode indicator (panel emits before we connect)
        self.main_layout.addWidget(self.processing_panel)

        # Create panels (not added to layout yet - LayoutManager will do that)
        self.results_list = ResultsList()
        self.results_list.item_selected.connect(self._on_result_selected)
        self.results_list.correction_applied.connect(self._on_correction_applied)
        self.results_list.batch_changed.connect(self._on_batch_changed)
        self.results_list.status_changed.connect(self._mark_session_dirty)

        self.preview_panel = PreviewPanel()
        self.preview_panel.prev_requested.connect(self._prev_bill)
        self.preview_panel.next_requested.connect(self._next_bill)
        self.preview_panel.align_requested.connect(self._on_align_image)
        self.preview_panel.px_dev_updated.connect(self.results_list.update_px_dev)
        self.preview_panel.crop_requested.connect(self._on_crop_current)
        self.results_list.crop_requested.connect(self._on_crop_selected)
        self.results_list.serial_lookup_requested.connect(self._open_serial_lookup)
        # Left/Right in the results list cycles the pattern overlay.
        self.results_list.overlay_cycle_requested.connect(self.preview_panel._cycle_pattern_overlay)
        self.preview_panel.overlay_colors_requested.connect(self._open_overlay_colors)
        # Apply saved visibility settings
        self.preview_panel.set_serial_region_visible(self.settings.ui.show_serial_region)
        self.preview_panel.set_details_visible(self.settings.ui.show_bill_details)

        # Initialize layout manager and apply saved layout
        self.layout_manager = LayoutManager(central_widget)
        self.layout_manager.set_widgets(self.results_list, self.preview_panel, self.processing_panel)
        self.layout_manager.set_parent_layout(self.main_layout)

        # Apply the saved layout (or default to classic)
        saved_layout = self.settings.ui.layout_mode
        if saved_layout not in (LAYOUT_CLASSIC, LAYOUT_WIDE_PREVIEW, LAYOUT_DETAILS_RIGHT):
            saved_layout = LAYOUT_CLASSIC
        self.layout_manager.apply_layout(saved_layout)

        # Restore the saved Details divider height once the splitter is laid out
        # (deferred so sizes() reflects real geometry, not the pre-show default).
        QTimer.singleShot(0, lambda: self.preview_panel.set_details_pane_height(
            self.settings.ui.details_pane_height))

        # Reopen in the user's last-chosen preview view mode (front/back/split/...).
        saved_view = self.settings.ui.view_mode
        dlog("view.restore_saved", saved_view=saved_view)
        if saved_view and saved_view != "front":
            QTimer.singleShot(0, lambda: self.preview_panel._on_view_mode_clicked(saved_view))

    def _setup_menus(self):
        """Setup the menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("&File")

        open_action = QAction("&Open Folder...", self)
        open_action.setShortcut(QKeySequence.Open)
        open_action.triggered.connect(self._on_open_folder)
        file_menu.addAction(open_action)

        file_menu.addSeparator()

        export_menu = file_menu.addMenu("&Export Results")

        export_csv = QAction("Export as CSV...", self)
        export_csv.triggered.connect(lambda: self._export_results("csv"))
        export_menu.addAction(export_csv)

        export_excel = QAction("Export as Excel...", self)
        export_excel.triggered.connect(lambda: self._export_results("excel"))
        export_menu.addAction(export_excel)

        export_html = QAction("Export as HTML Report...", self)
        export_html.triggered.connect(lambda: self._export_results("html"))
        export_menu.addAction(export_html)

        file_menu.addSeparator()

        backup_action = QAction("&Back Up Data...", self)
        backup_action.setToolTip("Save your settings, patterns, corrections and bill ledger to one portable file")
        backup_action.triggered.connect(self._on_backup)
        file_menu.addAction(backup_action)

        restore_action = QAction("&Restore from Backup...", self)
        restore_action.setToolTip("Restore settings, patterns, corrections and/or the bill ledger from a backup file")
        restore_action.triggered.connect(self._on_restore)
        file_menu.addAction(restore_action)

        file_menu.addSeparator()

        export_review_action = QAction("Export Review &Bundle...", self)
        export_review_action.setToolTip(
            "Pack the bills you saved for review (across all straps) into one .zip to send")
        export_review_action.triggered.connect(self._export_review_bundle)
        file_menu.addAction(export_review_action)

        open_review_action = QAction("&Open Review Bundle...", self)
        open_review_action.setToolTip("Open a review bundle .zip someone sent you and page through the bills")
        open_review_action.triggered.connect(self._open_review_bundle)
        file_menu.addAction(open_review_action)

        file_menu.addSeparator()

        exit_action = QAction("E&xit", self)
        exit_action.setShortcut(QKeySequence.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Edit menu
        edit_menu = menubar.addMenu("&Edit")
        # Qt hides QAction tooltips inside menus by default; show them on hover
        # so items like "Organize Folder..." explain themselves.
        edit_menu.setToolTipsVisible(True)

        settings_action = QAction("&Settings...", self)
        settings_action.setShortcut(QKeySequence("Ctrl+,"))
        # macOS: pin this as THE Preferences item. Without an explicit role, Qt's
        # text heuristic also tags "Setup Wizard..." as Preferences (it starts
        # with "setup"), and the two merge -- the app-menu Preferences then fired
        # the wizard instead of Settings.
        settings_action.setMenuRole(QAction.MenuRole.PreferencesRole)
        settings_action.triggered.connect(self._on_settings)
        edit_menu.addAction(settings_action)

        edit_menu.addSeparator()

        patterns_action = QAction("&Pattern Manager...", self)
        patterns_action.triggered.connect(self._on_pattern_manager)
        edit_menu.addAction(patterns_action)

        crops_action = QAction("&Crop Manager...", self)
        crops_action.triggered.connect(self._on_crop_manager)
        edit_menu.addAction(crops_action)

        edit_menu.addSeparator()

        organize_action = QAction("&Organize Folder...", self)
        organize_action.setToolTip("Pre-process the input folder: classify front/back, "
                                   "fix orientation, deskew, rename. Speeds up re-processing.")
        organize_action.triggered.connect(lambda: self.processing_panel.trigger_organize())
        edit_menu.addAction(organize_action)

        # View menu
        view_menu = menubar.addMenu("&View")

        review_only = QAction("Show &Review Items Only", self, checkable=True)
        review_only.triggered.connect(self._toggle_review_filter)
        view_menu.addAction(review_only)

        fancy_only = QAction("Show &Fancy Bills Only", self, checkable=True)
        fancy_only.triggered.connect(self._toggle_fancy_filter)
        view_menu.addAction(fancy_only)

        view_menu.addSeparator()

        # Panel visibility toggles (load from settings)
        self.show_serial_region_action = QAction("Show &Serial Region", self, checkable=True)
        self.show_serial_region_action.setChecked(self.settings.ui.show_serial_region)
        self.show_serial_region_action.triggered.connect(self._toggle_serial_region)
        view_menu.addAction(self.show_serial_region_action)

        self.show_details_action = QAction("Show Bill &Details", self, checkable=True)
        self.show_details_action.setChecked(self.settings.ui.show_bill_details)
        self.show_details_action.triggered.connect(self._toggle_details)
        view_menu.addAction(self.show_details_action)

        view_menu.addSeparator()

        # Layout submenu
        layout_menu = view_menu.addMenu("&Layout")
        self.layout_actions = {}
        current_layout = self.settings.ui.layout_mode

        for layout_id, layout_name in LAYOUT_NAMES.items():
            action = QAction(layout_name, self, checkable=True)
            action.setChecked(layout_id == current_layout)
            action.triggered.connect(lambda checked, lid=layout_id: self._on_layout_changed(lid))
            layout_menu.addAction(action)
            self.layout_actions[layout_id] = action

        # Columns submenu - toggle visibility of table columns
        columns_menu = view_menu.addMenu("&Columns")
        self.column_actions = {}
        self._setup_columns_menu(columns_menu)

        view_menu.addSeparator()

        refresh_action = QAction("&Refresh", self)
        refresh_action.setShortcut(QKeySequence.Refresh)
        refresh_action.triggered.connect(self._refresh_view)
        view_menu.addAction(refresh_action)

        # Connect callback to sync column menu when hiding via header right-click
        self.results_list.set_column_visibility_callback(self._on_column_hidden_from_header)

        # Tools menu
        tools_menu = menubar.addMenu("&Tools")
        serial_lookup_action = QAction("&Serial Lookup...", self)
        serial_lookup_action.setShortcut("Ctrl+L")
        serial_lookup_action.setToolTip("Type a serial number and see which patterns it matches")
        serial_lookup_action.triggered.connect(lambda: self._open_serial_lookup())
        tools_menu.addAction(serial_lookup_action)

        find_crop_action = QAction("&Find Crop by Serial...", self)
        find_crop_action.setShortcut("Ctrl+Shift+F")
        find_crop_action.setToolTip("Type a serial to see its ledger history (seen before? kept?) "
                                    "and locate its crop file(s) in your filed straps")
        find_crop_action.triggered.connect(lambda: self._open_find_crop())
        tools_menu.addAction(find_crop_action)

        star_runs_action = QAction("Star &Note Runs (preview)...", self)
        star_runs_action.setToolTip("Reference chart of star-note runs by series and district "
                                    "(run sizes, print dates, DC/FW, Sheets/Regular)")
        star_runs_action.triggered.connect(lambda: self._open_star_runs())
        tools_menu.addAction(star_runs_action)

        label_preview_action = QAction("&Label Preview && Print...", self)
        label_preview_action.setShortcut("Ctrl+Shift+L")
        label_preview_action.setToolTip("Preview printable labels for queued bills, flag overflow, edit line 3, save PDF")
        label_preview_action.triggered.connect(lambda: self._open_label_preview())
        tools_menu.addAction(label_preview_action)

        overlay_colors_action = QAction("&Overlay Colors...", self)
        overlay_colors_action.setToolTip("Retune the overlay palette colors (e.g. darken orange, lighten blue)")
        overlay_colors_action.triggered.connect(self._open_overlay_colors)
        tools_menu.addAction(overlay_colors_action)

        insights_action = QAction("&Insights Report...", self)
        insights_action.setToolTip("Pattern hit-rate, keep-rate and kept value across your scan history")
        insights_action.triggered.connect(lambda: self._open_insights())
        tools_menu.addAction(insights_action)

        insights_custom_action = QAction("Insights (Custom Range)...", self)
        insights_custom_action.setToolTip("Insights for a specific start/end scan-date range")
        insights_custom_action.triggered.connect(lambda: self._open_insights_custom())
        tools_menu.addAction(insights_custom_action)

        archive_ledger_action = QAction("Archive Ledger && Start Fresh...", self)
        archive_ledger_action.setToolTip(
            "Set the bill history aside and start a new, empty one — resets Insights, "
            "'seen before' and Find Crop history (e.g. after testing). The old history "
            "is kept as an archive file.")
        archive_ledger_action.triggered.connect(self._archive_ledger)
        tools_menu.addAction(archive_ledger_action)

        coverage_action = QAction("&Coverage Check...", self)
        coverage_action.setToolTip("Compare your enabled patterns against the full library on the current batch — see which bills the full library catches that your enabled set misses")
        coverage_action.triggered.connect(self._on_coverage_check)
        tools_menu.addAction(coverage_action)

        strap_action = QAction("&Strap Serial Check...", self)
        strap_action.setToolTip("Type a strap's first serial and a count — see which serials in that sequential run would be fancy, before you scan it")
        strap_action.triggered.connect(self._on_strap_check)
        tools_menu.addAction(strap_action)

        scanner_test_action = QAction("Scanner &Test...", self)
        scanner_test_action.setToolTip("Step-by-step check of what your feed scanner can do (detection, empty feeder, both sides, speed) with a report you can send")
        scanner_test_action.triggered.connect(self.open_scanner_test)
        tools_menu.addAction(scanner_test_action)

        # Pattern Prices: a group-editable CSV (keyed by catalog SKU) that
        # overrides the shipped Lua Price: headers.
        prices_menu = tools_menu.addMenu("Pattern &Prices")
        open_prices_action = QAction("&Open Prices File…", self)
        open_prices_action.setToolTip("Open the editable prices CSV in your spreadsheet app "
                                      "(its path is shown so you can send that file to share prices with the group)")
        open_prices_action.triggered.connect(self._open_prices_file)
        prices_menu.addAction(open_prices_action)

        reload_prices_action = QAction("&Reload Prices", self)
        reload_prices_action.setToolTip("Re-read the prices file now (edits normally reload automatically on save; "
                                        "use this as a fallback or after importing)")
        reload_prices_action.triggered.connect(self._reload_prices)
        prices_menu.addAction(reload_prices_action)

        prices_menu.addSeparator()
        import_prices_action = QAction("&Import Prices (CSV)…", self)
        import_prices_action.setToolTip("Replace your prices with a CSV shared by the group")
        import_prices_action.triggered.connect(self._import_prices)
        prices_menu.addAction(import_prices_action)

        # Help menu
        help_menu = menubar.addMenu("&Help")

        about_action = QAction("&About...", self)
        about_action.triggered.connect(self._on_about)
        help_menu.addAction(about_action)

        user_guide_action = QAction("&User Guide", self)
        user_guide_action.setToolTip("Open the Dollar Detective user guide in your browser")
        user_guide_action.triggered.connect(self._on_user_guide)
        help_menu.addAction(user_guide_action)

        setup_wizard_action = QAction("&Setup Wizard...", self)
        setup_wizard_action.setToolTip("Walk through the Monitor-mode folder and strap-naming setup")
        # Keep this in the Help menu on macOS -- its "Setup..." text would
        # otherwise be auto-detected as the Preferences item and hijack it.
        setup_wizard_action.setMenuRole(QAction.MenuRole.NoRole)
        setup_wizard_action.triggered.connect(self._on_setup_wizard)
        help_menu.addAction(setup_wizard_action)

        check_updates_action = QAction("Check for &Updates...", self)
        check_updates_action.triggered.connect(lambda: self._start_update_check(manual=True))
        help_menu.addAction(check_updates_action)

        open_log_action = QAction("Open &Debug Log", self)
        open_log_action.triggered.connect(self._on_open_debug_log)
        help_menu.addAction(open_log_action)

        send_report_action = QAction("&Send to Paul...", self)
        send_report_action.setToolTip(
            "Send Paul your debug log, settings and example bills in one click")
        send_report_action.triggered.connect(self._open_send_report)
        help_menu.addAction(send_report_action)

        # Offer a one-click revert only when the last in-app update recorded the
        # version we came from (and it isn't the one we're already running).
        try:
            from dollar_detective.version import __version__
            prev = self.settings.get_previous_version()
            if prev and prev != __version__:
                revert_action = QAction(f"&Revert to Previous Version ({prev})...", self)
                revert_action.triggered.connect(lambda: self._revert_update(prev))
                help_menu.addAction(revert_action)
        except Exception:
            pass

    def _setup_shortcuts(self):
        """Setup keyboard shortcuts for navigation and zoom."""
        # Bill navigation
        QShortcut(QKeySequence(Qt.Key_PageDown), self, self._next_bill)
        QShortcut(QKeySequence(Qt.Key_PageUp), self, self._prev_bill)
        QShortcut(QKeySequence(Qt.Key_N), self, self._next_bill)
        QShortcut(QKeySequence(Qt.Key_P), self, self._prev_bill)
        QShortcut(QKeySequence(Qt.Key_Down), self, self._next_bill)
        QShortcut(QKeySequence(Qt.Key_Up), self, self._prev_bill)

        # Crop shortcut - batch crop all queued (checked) bills
        QShortcut(QKeySequence(Qt.Key_C), self, self._on_batch_crop_queued)

        # Zoom controls
        QShortcut(QKeySequence(Qt.Key_Plus), self, self._zoom_in)
        QShortcut(QKeySequence(Qt.Key_Equal), self, self._zoom_in)  # = key (unshifted +)
        QShortcut(QKeySequence(Qt.Key_Minus), self, self._zoom_out)
        QShortcut(QKeySequence(Qt.Key_0), self, self._zoom_fit)
        QShortcut(QKeySequence(Qt.Key_F), self, self._zoom_fit)

        # Pan controls (Shift + arrow keys)
        QShortcut(QKeySequence(Qt.SHIFT | Qt.Key_Left), self, self._pan_left)
        QShortcut(QKeySequence(Qt.SHIFT | Qt.Key_Right), self, self._pan_right)
        QShortcut(QKeySequence(Qt.SHIFT | Qt.Key_Up), self, self._pan_up)
        QShortcut(QKeySequence(Qt.SHIFT | Qt.Key_Down), self, self._pan_down)

        # Toggle checked (review status)
        space_shortcut = QShortcut(QKeySequence(Qt.Key_Space), self, self._toggle_checked)
        space_shortcut.setContext(Qt.ApplicationShortcut)

        # Plate magnifier (for mule comparison)
        QShortcut(QKeySequence(Qt.Key_M), self, self._show_plate_magnifier)

        # Auto-Align toggle
        QShortcut(QKeySequence(Qt.Key_A), self, self._toggle_auto_align)

        # Crosshair toggle
        QShortcut(QKeySequence(Qt.Key_X), self, self._toggle_crosshair)

        # View mode shortcuts (1-5)
        QShortcut(QKeySequence(Qt.Key_1), self, lambda: self._switch_view("front"))
        QShortcut(QKeySequence(Qt.Key_2), self, lambda: self._switch_view("back"))
        QShortcut(QKeySequence(Qt.Key_3), self, lambda: self._switch_view("stitched"))
        QShortcut(QKeySequence(Qt.Key_4), self, lambda: self._switch_view("split_v"))
        QShortcut(QKeySequence(Qt.Key_5), self, lambda: self._switch_view("split_h"))

    def _next_bill(self):
        """Navigate to next bill in results."""
        current = self.results_list.tree.currentItem()
        if current:
            index = self.results_list.tree.indexOfTopLevelItem(current)
            if index < self.results_list.tree.topLevelItemCount() - 1:
                next_item = self.results_list.tree.topLevelItem(index + 1)
                self.results_list.tree.setCurrentItem(next_item)

    def _prev_bill(self):
        """Navigate to previous bill in results."""
        current = self.results_list.tree.currentItem()
        if current:
            index = self.results_list.tree.indexOfTopLevelItem(current)
            if index > 0:
                prev_item = self.results_list.tree.topLevelItem(index - 1)
                self.results_list.tree.setCurrentItem(prev_item)

    def _on_align_image(self, image_path: str):
        """Handle alignment request from preview panel."""
        # During a live scan the processor is busy on the chunk worker thread, so
        # alignment can't run (and there's no batch processor to borrow). Clicking
        # a result auto-fires this; silently no-op instead of flooding the "No
        # Alignment Data" warning. Alignment works normally once the batch is done.
        if getattr(self, "_live_mode", False):
            return

        # Check if showing aligned - if so, reset instead
        if self.preview_panel._is_showing_aligned:
            self.preview_panel.reset_aligned_image()
            return

        # Get processor - from batch processing
        processor = self.processor
        if not processor and hasattr(self, 'processing_thread') and self.processing_thread:
            processor = self.processing_thread.processor

        # Check for cached alignment values from archived batch
        current_result = self.preview_panel.current_result
        cached_angle = current_result.get('front_align_angle', 0.0) if current_result else 0.0
        cached_flipped = current_result.get('front_align_flipped', False) if current_result else False
        cached_coarse = current_result.get('front_align_coarse', 0) if current_result else 0
        # Check if alignment data was present in CSV (set during _load_batch)
        # This properly handles archives where angle was 0.0 (no rotation needed)
        has_cached_alignment = current_result.get('_has_alignment_data', False) if current_result else False

        if not processor and not has_cached_alignment:
            # Debounce: only show warning if 2+ seconds since last warning
            # (prevents spam when auto-align fires for multiple items during batch load)
            import time
            current_time = time.time()
            if current_time - self._last_align_warning_time >= 2.0:
                self._last_align_warning_time = current_time
                QMessageBox.warning(self, "No Alignment Data",
                    "No alignment data available.\n\n"
                    "For straps processed before this update, "
                    "rotation values weren't saved. Reprocess the folder to enable alignment.")
            return

        if not image_path:
            return

        try:
            # Align both front and back images
            front_path = self.preview_panel._current_front_file
            back_path = self.preview_panel._current_back_file

            front_pixmap = None
            back_pixmap = None
            status_msg = ""
            front_angle = 0.0
            front_flipped = False

            # Try cached alignment first, fall back to YOLO detection
            if front_path:
                if has_cached_alignment:
                    # Use cached values from archived batch (no YOLO needed)
                    aligned_img = self._apply_cached_alignment(Path(front_path), cached_angle, cached_flipped,
                                                               coarse=cached_coarse)
                    front_angle = cached_angle
                    front_flipped = cached_flipped
                    status_msg = f"Aligned (cached): {front_angle:.1f}° rotation"
                elif processor:
                    # Use YOLO detection
                    aligned_img, info = processor.align_for_preview(Path(front_path))
                    front_angle = info.get('angle', 0) if info else 0
                    front_flipped = info.get('flipped', False) if info else False
                    status_msg = f"Aligned: {front_angle:.1f}° rotation"
                else:
                    aligned_img = None

                if aligned_img is not None:
                    front_pixmap = self._cv2_to_pixmap(aligned_img)
                    if front_flipped:
                        status_msg += ", flipped 180°"

            # Align the back INDEPENDENTLY. A vertically-fed back needs its own
            # coarse (90-deg) turn and its own up/down flip (decided from the
            # back-plate), so mirroring the front's rotation leaves it sideways.
            # The processor's aligner does coarse recovery + back-plate flip;
            # fall back to the front-mirror only for archived batches with no
            # live processor (there the front's coarse is the best guess, right
            # for duplex scanners that share the feed turn between sides).
            if back_path and Path(back_path).exists():
                aligned_back = None
                if processor:
                    aligned_back, _binfo = processor.align_for_preview(Path(back_path))
                if aligned_back is None:
                    aligned_back = self._apply_cached_alignment(
                        Path(back_path), -front_angle, front_flipped, coarse=cached_coarse)
                if aligned_back is not None:
                    back_pixmap = self._cv2_to_pixmap(aligned_back)

            if front_pixmap is None and back_pixmap is None:
                QMessageBox.warning(self, "Alignment Failed", "Could not align the images.")
                return

            self.statusBar().showMessage(status_msg, 5000)

            # Display the aligned images in all views
            self.preview_panel.show_aligned_images(front_pixmap, back_pixmap)

        except Exception as e:
            QMessageBox.warning(self, "Alignment Error", f"Error during alignment: {str(e)}")

    def _cv2_to_pixmap(self, cv2_img) -> QPixmap:
        """Convert OpenCV BGR image to QPixmap."""
        h, w, ch = cv2_img.shape
        bytes_per_line = ch * w
        # Convert BGR to RGB for Qt
        rgb_img = cv2_img[:, :, ::-1].copy()
        q_img = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(q_img)

    def _apply_cached_alignment(self, image_path: Path, angle: float, flipped: bool,
                                coarse: int = 0) -> Optional[np.ndarray]:
        """Apply alignment using cached rotation values (no YOLO needed).

        This enables alignment on archived batches without reprocessing.
        ``coarse`` is the vertical-feed 90-deg turn, applied first so the fine
        angle/flip act on the de-rotated image.
        """
        img = cv2.imread(str(image_path))
        if img is None:
            return None

        # Vertical-feed recovery first (same coarse turn as processing).
        if coarse:
            from dollar_detective.process_production import rotate_coarse
            img = rotate_coarse(img, coarse)

        h, w = img.shape[:2]

        # Apply rotation if needed (0.8° threshold)
        if abs(angle) >= 0.8:
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h),
                                 flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(255, 255, 255))

        # Apply 180° flip if needed
        if flipped:
            img = cv2.rotate(img, cv2.ROTATE_180)

        return img

    def _on_batch_crop_queued(self):
        """Generate crops for all queued (checked) bills."""
        queued = [r for r in self.results_list.results if r.get('checked')]
        if not queued:
            self.statusBar().showMessage("No bills queued (Space to queue)", 3000)
            return
        self._on_crop_selected(queued)

    def _on_crop_current(self):
        """Generate crops for the currently displayed bill."""
        result = self.preview_panel.current_result
        if result:
            self._on_crop_selected([result])

    def _on_crop_selected(self, results: list):
        """Generate crops for selected bills."""
        dlog("action.crop_selected", count=len(results) if results else 0,
             viewing_batch=str(self.results_list.get_current_batch_path() or "(current)"),
             state=fingerprint(self.current_results))
        if not results:
            return

        # Get processor - try existing ones first
        processor = self.processor
        if not processor and hasattr(self, 'processing_thread') and self.processing_thread:
            processor = self.processing_thread.processor

        # If no processor exists, create one lazily for cropping
        if not processor:
            processor = self._get_or_create_processor()
            if not processor:
                return  # User cancelled or error occurred

        # Output directory. Prefer the batch currently selected in the results
        # dropdown so crops stay WITH their strap. After File Strap (or when a
        # reopened strap is selected) last_output_dir still points at the
        # pre-filing scan folder, which left the filed strap crop-less and
        # orphaned the crops back in the scan folder. The live current session
        # has no selected batch -> fall back to last_output_dir as before.
        output_dir = None
        batch_path = self.results_list.get_current_batch_path()
        if batch_path:
            output_dir = Path(batch_path) / (self.settings.processing.output_subfolder or "fancy_bills")
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                output_dir = None
        if output_dir is None and self.settings.ui.last_output_dir:
            output_dir = Path(self.settings.ui.last_output_dir)
        if not output_dir or not output_dir.exists():
            output_dir = QFileDialog.getExistingDirectory(
                self, "Select Output Directory for Crops",
                str(Path.home())
            )
            if not output_dir:
                return
            output_dir = Path(output_dir)

        # Reload config to pick up any changes from eBay Crop Manager
        processor.cfg.reload()

        # Generate crops for each result
        from dollar_detective.process_production import BillPair
        cropped_count = 0

        for result in results:
            try:
                # Create a BillPair from the result
                pair = BillPair(
                    front_path=Path(result.get('front_file', '')),
                    back_path=Path(result.get('back_file', '')) if result.get('back_file') else None,
                    stack_position=result.get('position', 0),
                    serial=result.get('serial', ''),
                    confidence=float(result.get('confidence', 0)),
                )
                # Set alignment info for crop generation. front_align_coarse is
                # the vertical-feed 90-deg turn -- without it, crops of a
                # portrait-fed bill come out sideways. (The back has no cache
                # here, so generate_crops re-detects it and recovers its own
                # orientation independently.)
                pair.front_align_angle = result.get('front_align_angle', 0.0)
                pair.front_align_flipped = result.get('front_align_flipped', False)
                pair.front_align_coarse = result.get('front_align_coarse', 0)
                # Pattern info drives the serial overlay crop(s). pattern_overrides
                # (right-click "Set Pattern(s)...") picks which overlays to draw --
                # one crop each; fancy_types is the fallback set of matched patterns.
                fancy_types_str = result.get('fancy_types', '') or ''
                pair.fancy_types = [p.strip() for p in fancy_types_str.split(',') if p.strip()]
                pair.pattern_override = result.get('pattern_override')
                overrides_str = result.get('pattern_overrides') or ''
                pair.pattern_overrides = [p.strip() for p in overrides_str.split(',') if p.strip()]

                # Generate crops
                processor.generate_crops(pair, output_dir)
                cropped_count += 1
                result['cropped'] = True

            except Exception as e:
                print(f"Error cropping {result.get('serial', 'unknown')}: {e}")

        # Update status cells for cropped results (mark_cropped also clears checked flag)
        cropped_results = [r for r in results if r.get('cropped')]
        if cropped_results:
            self.results_list.mark_cropped(cropped_results)
            self._mark_session_dirty()
            # Record the keep signal in the ledger (best-effort).
            led = self._get_ledger()
            if led:
                try:
                    for r in cropped_results:
                        if r.get('serial'):
                            led.mark_kept([r['serial']],
                                          series_year=r.get('series_year', ''))
                except Exception as e:
                    print(f"Ledger mark_kept failed: {e}")

        # Generate printable labels file
        self._generate_labels(results, output_dir)
        self._generate_labels_docx(results, output_dir)

        # Show confirmation
        self.statusBar().showMessage(f"Generated crops for {cropped_count} bill(s) in {output_dir}", 5000)

    def _pattern_display_name(self, pattern_str: str) -> str:
        """Resolve a pattern identifier to its friendly display name for labels.

        Detected patterns are stored as internal names (e.g. STEP_LADDER); the
        engine maps those to a friendly display name. A user-typed override that
        isn't a known pattern has no mapping and passes through unchanged.
        """
        if not pattern_str or pattern_str == 'No Pattern':
            return pattern_str
        try:
            return self.results_list._get_display_name(pattern_str)
        except Exception:
            return pattern_str

    def _selected_patterns(self, result: dict) -> list:
        """Resolve which pattern name(s) a bill's label should use.

        Priority: multi-select pattern_overrides -> single pattern_override ->
        ALL detected fancy types. The last case means a bill the user hasn't
        picked a pattern for labels with EVERY match (not just the first), per
        FIL's request. Returns a list (may be empty when nothing matched).
        """
        overrides = result.get('pattern_overrides')
        if overrides:
            return [p.strip() for p in overrides.split(',') if p.strip()]
        single = result.get('pattern_override')
        if single:
            return [single]
        return [p.strip() for p in (result.get('fancy_types', '') or '').split(',') if p.strip()]

    def _resolve_catalog(self, pattern_name: str) -> str:
        """Catalog SKU for a pattern for label output: a per-user override wins,
        else the shipped header 'Catalog:' value. Routes through the engine's
        resolver when it's available, falling back to the settings-only lookup
        (so labels still work before a run has built an engine)."""
        engine = getattr(self.results_list, 'pattern_engine', None)
        if engine is not None:
            try:
                return engine.resolve_pattern_catalog(pattern_name)
            except Exception:
                pass
        return self.settings.get_pattern_catalog(pattern_name, '')

    def _generate_labels(self, results: list, output_dir: Path):
        """Generate printable labels file for bills.

        Each bill gets two label entries:
        1. Without catalog (for reference/binder)
        2. With catalog (to store with the physical bill)
        """
        labels_file = output_dir / "zbill_labels.txt"

        with open(labels_file, 'a', encoding='utf-8') as f:
            for result in results:
                serial = result.get('serial', 'Unknown')
                position = result.get('position', '')
                series = result.get('series_year', '')

                # Selected pattern(s): may be several (multi-select), each with
                # its own catalog number.
                selected = self._selected_patterns(result)
                if not selected:
                    selected = ['No Pattern']
                pattern_display = ', '.join(self._pattern_display_name(p) for p in selected)
                catalog = ', '.join(
                    c for c in (self._resolve_catalog(p) for p in selected
                                if p != 'No Pattern') if c
                )

                # Get user note if present
                note = result.get('note', '')

                # Odds / price for the label (matches the .docx labels, which
                # also carry these fields via the template).
                odds, price = self._label_odds_price(selected)

                # Label 1: Without catalog (for reference)
                f.write(f"Serial: {serial}\n")
                f.write(f"Pattern: {pattern_display}\n")
                if odds:
                    f.write(f"Odds: {odds}\n")
                if price:
                    f.write(f"Price: {price}\n")
                if note:
                    f.write(f"Note: {note}\n")
                f.write(f"Series: {series}\n")
                f.write("-" * 30 + "\n\n")

                # Label 2: With catalog (to store with bill)
                f.write(f"Serial: {serial}\n")
                f.write(f"Pattern: {pattern_display}\n")
                if odds:
                    f.write(f"Odds: {odds}\n")
                if price:
                    f.write(f"Price: {price}\n")
                if note:
                    f.write(f"Note: {note}\n")
                f.write(f"Series: {series}\n")
                f.write(f"Catalog: {catalog}  Pos: {position}\n")
                f.write("=" * 30 + "\n\n")

    def _label_odds_price(self, selected: list):
        """(odds, price) strings for a label, from the first real selected pattern
        (top of the tier->odds->name sort), via the engine so CSV price overrides
        apply. Empty strings when no engine / no priced pattern."""
        engine = getattr(self.results_list, 'pattern_engine', None)
        if engine is None:
            return "", ""
        for p in selected:
            if not p or p == 'No Pattern':
                continue
            try:
                info = engine.get_pattern_info(p)
            except Exception:
                info = None
            if info:
                odds = info.get('odds', '') or ''
                price = info.get('price', '') or ''
                if odds or price:
                    return odds, price
        return "", ""

    def _label_data_for_result(self, result: dict, denom=None):
        """Build one LabelData from a bill result. The same data feeds both the
        Customer and Internal label copies; the profiles decide which fields show.

        Shared by the crop-labels .docx and Label Preview so both get the same
        fields (denomination and plates used to be missing here, so Word labels
        dropped "$1" while the preview showed it). `denom` is the batch's
        denomination; pass it when building many labels to read config once.
        """
        from gui.label_render import LabelData
        if denom is None:
            try:
                denom = self._active_denomination()
            except Exception:
                denom = None
        selected = self._selected_patterns(result) or ['No Pattern']
        pattern_display = ', '.join(self._pattern_display_name(p) for p in selected)
        catalog = ', '.join(
            c for c in (self._resolve_catalog(p) for p in selected
                        if p != 'No Pattern') if c
        )
        odds, price = self._label_odds_price(selected)
        return LabelData(
            serial=result.get('serial', 'Unknown'),
            series=result.get('series_year', ''),
            pattern=pattern_display,
            note=result.get('note', ''),
            catalog=catalog,
            position=str(result.get('position', '') or ''),
            denomination=f"${denom}" if denom else '',
            front_plate=result.get('front_plate', '') or '',
            back_plate=result.get('back_plate', '') or '',
            odds=odds,
            price=price,
            front_file=result.get('front_file', '') or '',
        )

    def _generate_labels_docx(self, results: list, output_dir: Path):
        """Generate the printable crop-labels .docx: two labels per bill from one
        label profile -- a buyer-facing Customer copy, then the seller's Internal
        copy (adds the fields tagged internal, e.g. Catalog + Position). The file
        interleaves them (odd = Customer, even = Internal) so Word's odd/even
        page printing separates the two versions.
        """
        try:
            from . import label_render
            from .label_render import LabelTemplate
        except Exception as e:
            print(f"label_render unavailable, skipping .docx labels: {e}")
            return

        # One profile drives both copies; use the active label profile so what he
        # edits in Label Preview is exactly what prints here.
        template = LabelTemplate.from_dict(self.settings.get_label_template())
        try:
            denom = self._active_denomination()
        except Exception:
            denom = None
        items = [self._label_data_for_result(r, denom=denom) for r in results]

        labels_file = output_dir / "zbill_labels.docx"
        try:
            label_render.export_docx_variants(str(labels_file), items, template)
        except ImportError:
            print("python-docx not installed, skipping .docx label generation")
        except Exception as e:
            print(f"Label .docx generation failed: {e}")

    def _zoom_in(self):
        """Zoom in on preview."""
        self.preview_panel.zoom_in()

    def _zoom_out(self):
        """Zoom out on preview."""
        self.preview_panel.zoom_out()

    def _zoom_fit(self):
        """Fit zoom on preview."""
        self.preview_panel.zoom_fit()

    def _pan_left(self):
        """Pan preview left."""
        self.preview_panel.pan(-50, 0)

    def _pan_right(self):
        """Pan preview right."""
        self.preview_panel.pan(50, 0)

    def _pan_up(self):
        """Pan preview up."""
        self.preview_panel.pan(0, -50)

    def _pan_down(self):
        """Pan preview down."""
        self.preview_panel.pan(0, 50)

    def _toggle_checked(self):
        """Toggle checked status on currently selected bill(s)."""
        self.results_list.toggle_checked()
        self._mark_session_dirty()

    def _show_plate_magnifier(self):
        """Show plate magnifier popup for mule comparison."""
        self.preview_panel.show_plate_magnifier()

    def _toggle_auto_align(self):
        """Toggle auto-align via keyboard shortcut."""
        btn = self.preview_panel.align_btn
        btn.setChecked(not btn.isChecked())
        self.preview_panel._on_align_toggled(btn.isChecked())

    def _toggle_crosshair(self):
        """Toggle crosshair overlay via keyboard shortcut."""
        btn = self.preview_panel.crosshair_btn
        btn.setChecked(not btn.isChecked())
        self.preview_panel._on_crosshair_toggled(btn.isChecked())

    def _switch_view(self, mode: str):
        """Switch preview view mode via keyboard shortcut."""
        self.preview_panel._on_view_mode_clicked(mode)

    def _setup_statusbar(self):
        """Setup the status bar."""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)

        # Status label
        self.status_label = QLabel("Ready")
        self.statusbar.addWidget(self.status_label, 1)

        # Progress info
        self.progress_label = QLabel("")
        self.statusbar.addPermanentWidget(self.progress_label)

    def _restore_geometry(self):
        """Restore window geometry from settings, clamped to a visible screen.

        Without the clamp, a geometry saved on a monitor that has since been
        removed would restore the window -- and any startup dialog centered on it
        (e.g. the session-recovery prompt) -- off-screen, so the user never sees
        it and can't interact with it."""
        x, y, w, h = self.settings.get_window_geometry()
        try:
            from PySide6.QtWidgets import QApplication
            from PySide6.QtCore import QRect
            screens = QApplication.screens()
            if screens:
                # Pick the screen the window overlaps most (fall back to the
                # primary screen) and fit the window fully inside ITS work area.
                desired = QRect(x, y, w, h)
                target = QApplication.primaryScreen()
                best_area = -1
                for scr in screens:
                    inter = scr.availableGeometry().intersected(desired)
                    area = inter.width() * inter.height()
                    if area > best_area:
                        best_area, target = area, scr
                ag = target.availableGeometry()
                # Cap the size to the work area, then clamp the POSITION so the
                # whole window (title bar + bottom edge) stays on-screen. Without
                # the position clamp, the default 100,100,1200,800 opened with its
                # right/bottom edges off a laptop screen (top-right buttons and
                # dialog OK/Cancel below the taskbar).
                # setGeometry() places the CLIENT area: leave room for the
                # frame, or the title bar lands above the screen (y=-21 seen at
                # 150%) where it can't be grabbed. Corrected with the real frame
                # size on first show (showEvent).
                fl, ft, fr, fb = 8, 32, 8, 8
                w = max(400, min(w, ag.width() - fl - fr))
                h = max(300, min(h, ag.height() - ft - fb))
                x = min(max(x, ag.x() + fl), ag.x() + ag.width() - fr - w)
                y = min(max(y, ag.y() + ft), ag.y() + ag.height() - fb - h)
        except Exception:
            pass
        self.setGeometry(x, y, w, h)

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_fitted_to_screen", False):
            self._fitted_to_screen = True
            if not (self.isMaximized() or self.isFullScreen()):
                from gui.screen_fit import fit_to_screen
                fit_to_screen(self, center=False)

    def _save_geometry(self):
        """Save window geometry to settings."""
        geo = self.geometry()
        self.settings.update_window_geometry(geo.x(), geo.y(), geo.width(), geo.height())
        # Persist the Details divider position (skip if 0 -- e.g. details_right,
        # where Details isn't a pane of the content splitter).
        h = self.preview_panel.get_details_pane_height()
        if h > 0:
            self.settings.ui.details_pane_height = h
        self.settings.save()

    def _open_overlay_colors(self):
        """Open the Overlay Colors tool; apply + persist overrides on OK."""
        from .overlay_colors_dialog import OverlayColorsDialog
        from dollar_detective import serial_overlay
        dlg = OverlayColorsDialog(self.settings.get_overlay_colors(), self)
        if dlg.exec():
            overrides = dlg.result_overrides()
            self.settings.set_overlay_colors(overrides)
            self.settings.save()
            serial_overlay.set_overlay_overrides(overrides)
            try:
                self.preview_panel.refresh_serial_overlay()
            except Exception:
                pass
        # Cancel: nothing to revert -- the dialog previews via a local palette
        # override and never mutates the global palette.

    def _open_serial_lookup(self, initial_serial: str = ""):
        """Open the non-modal Serial Lookup utility, reusing the shared engine."""
        from .serial_lookup_dialog import SerialLookupDialog
        dlg = getattr(self, '_serial_lookup_dialog', None)
        if dlg is None:
            dlg = SerialLookupDialog(self.results_list.pattern_engine, self)
            self._serial_lookup_dialog = dlg
        # Reflect any enable/disable made in Pattern Manager (separate engine
        # instance) so the lookup matches the current on/off set without a restart.
        self.results_list.pattern_engine.sync_enabled_from_settings()
        if initial_serial:
            dlg.serial_edit.setText(initial_serial)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        dlg.serial_edit.setFocus()

    def _open_star_runs(self, serial: str = "", series: str = ""):
        """Open the non-modal Star Note Runs reference chart."""
        from .star_runs_dialog import StarRunsDialog
        dlg = getattr(self, '_star_runs_dialog', None)
        if dlg is None:
            dlg = StarRunsDialog(self)
            self._star_runs_dialog = dlg
        if serial and series:
            dlg.serial_edit.setText(serial)
            dlg.find_series.setText(series)
            dlg._find_serial()
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _open_find_crop(self, initial_serial: str = ""):
        """Open the non-modal Find Crop by Serial utility."""
        from .find_crop_dialog import FindCropDialog
        dlg = getattr(self, '_find_crop_dialog', None)
        if dlg is None:
            dlg = FindCropDialog(self, ledger_provider=self._get_ledger)
            self._find_crop_dialog = dlg
        if initial_serial:
            dlg.serial_edit.setText(initial_serial)
            dlg._search()
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        dlg.serial_edit.setFocus()

    def _build_label_items(self, results: list) -> list:
        """Build LabelData for the Label Preview tool from result dicts.

        Reuses the same pattern/catalog resolution as the .txt/.docx generators
        (`_selected_patterns` + `_pattern_display_name`) so the preview matches the
        exported labels.
        """
        from .label_render import LabelData
        from .label_suggest import suggest_annotation
        # Denomination is a config/profile-level value (same for the batch).
        try:
            denom = self._active_denomination()
        except Exception:
            denom = None
        engine = getattr(self.results_list, 'pattern_engine', None)
        items = []
        for result in results:
            selected = self._selected_patterns(result)
            if not selected:
                selected = ['No Pattern']
            pattern_display = ', '.join(self._pattern_display_name(p) for p in selected)
            catalog = ', '.join(
                c for c in (self._resolve_catalog(p) for p in selected
                            if p != 'No Pattern') if c
            )
            # Odds / price so the preview matches the exported labels (both the
            # per-bill thumbnails and, via the sample, the field editor).
            odds, price = self._label_odds_price(selected)
            # Auto-derived line-3 suggestion from the pattern match (ladder digits,
            # grouping, etc.) — offered via "Suggest line 3", never auto-applied.
            serial = result.get('serial', '') or ''
            suggested = ''
            # The bill's already-matched patterns (from processing, with image
            # metadata) — needed for low-run, which a bare re-classify can't see.
            known = [p.strip() for p in (result.get('fancy_types', '') or '').split(',') if p.strip()]
            if engine and serial:
                try:
                    matches = engine.classify(serial)
                    prefer = [p for p in selected if p != 'No Pattern']
                    suggested = suggest_annotation(serial, matches, prefer_names=prefer,
                                                   known_names=known)
                except Exception:
                    suggested = ''

            # A saved per-bill label override (label-only edits) prints verbatim.
            override = result.get('label_lines')
            items.append(LabelData(
                serial=result.get('serial', '') or '',
                series=str(result.get('series_year', '') or ''),
                pattern=pattern_display,
                note=result.get('note', '') or '',
                catalog=catalog,
                position=str(result.get('position', '') or ''),
                denomination=f"${denom}" if denom else '',
                front_plate=result.get('front_plate', '') or '',
                back_plate=result.get('back_plate', '') or '',
                odds=odds,
                price=price,
                front_file=result.get('front_file', '') or '',
                suggested_note=suggested,
                lines=list(override) if isinstance(override, list) else None,
            ))
        return items

    def _open_label_preview(self, results: list = None):
        """Open the Label Preview & Print tool.

        Operates on the passed results, else queued (checked) bills, else all
        current results. Notes edited in the dialog are written back to the run.
        """
        if results is None:
            queued = [r for r in self.results_list.results if r.get('checked')]
            if queued:
                results = queued
                source = f"{len(queued)} queued bill(s)"
            else:
                results = list(self.results_list.results)
                source = f"all {len(results)} bill(s) (none queued)"
        else:
            source = f"{len(results)} bill(s)"

        if not results:
            QMessageBox.information(
                self, "Label Preview",
                "There are no bills to label yet.\n\n"
                "Process a strap (or load a saved run) first, then open "
                "Label Preview to preview and print labels.")
            return

        from .label_preview_dialog import LabelPreviewDialog
        items = self._build_label_items(results)
        dlg = LabelPreviewDialog(
            items, self.settings,
            on_lines_changed=self.results_list.apply_label_lines,
            on_note_changed=self.results_list.apply_note,
            source_desc=source, parent=self)
        dlg.exec()

    def closeEvent(self, event):
        """Handle window close."""
        self._save_geometry()
        if self.is_processing:
            reply = QMessageBox.question(
                self, "Confirm Exit",
                "Processing is in progress. Are you sure you want to exit?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
            self._on_stop_requested()
        # Let a running scan end its scanner session cleanly before we exit:
        # killing the thread mid-command can leave the FF-640 locked until it's
        # power-cycled. The driver checks the stop flag between pages and always
        # sends FIN on the way out.
        self._feeder_timer.stop()
        t = self._scan_thread
        if t is not None and t.isRunning():
            t.request_stop(now=True)
            if not t.wait(20000):
                dlog("scan.exit_wait_timeout")
        # Final autosave before exit (if we have unarchived results)
        if self.current_results and self._session_dirty:
            self._trigger_autosave()

        # Clean up resources to prevent memory corruption on exit
        self._cleanup_resources()

        event.accept()

    def _cleanup_resources(self):
        """Clean up native resources (YOLO, EasyOCR, threads) before exit.

        This prevents heap corruption caused by non-deterministic cleanup order
        between Qt, Python GC, and native extensions.
        """
        import gc

        # Stop the folder watcher first (background QThread).
        try:
            self._stop_monitor()
        except Exception:
            pass

        # Stop autosave timer
        if hasattr(self, '_autosave_timer') and self._autosave_timer:
            self._autosave_timer.stop()

        # Stop the preview-render debounce so it can't fire into a torn-down
        # preview panel during shutdown.
        if hasattr(self, '_preview_debounce') and self._preview_debounce:
            self._preview_debounce.stop()

        # Wait for processing thread to finish
        if hasattr(self, 'processing_thread') and self.processing_thread:
            if self.processing_thread.isRunning():
                self.processing_thread.request_stop()
                self.processing_thread.wait(3000)  # Wait up to 3 seconds
            # Clear processor reference in thread before releasing thread
            if self.processing_thread.processor:
                self.processing_thread.processor = None
            self.processing_thread = None

        # Wait for organize thread to finish
        if hasattr(self, 'organize_thread') and self.organize_thread:
            if self.organize_thread.isRunning():
                self.organize_thread.request_stop()
                self.organize_thread.wait(3000)
            self.organize_thread = None

        # Release the processor (holds YOLO model and EasyOCR)
        if self.processor:
            self.processor = None

        # Force garbage collection before Qt cleanup
        gc.collect()

    # Slots
    @Slot(str, str)
    def _on_process_requested(self, input_dir: str, output_dir: str):
        """Handle process request from processing panel."""
        # This WIPES all in-memory review state (viewed/checked/cropped/note/
        # label) and reprocesses from scratch. If this fires unexpectedly
        # during review it looks exactly like "it reset / auto-archived".
        dlog("PROCESS_REQUESTED (clears results!)", input_dir=input_dir,
             discarding=fingerprint(self.current_results),
             was_processing=self.is_processing)
        self.is_processing = True
        self.status_label.setText(f"Processing: {input_dir}")
        self.processing_panel.set_processing(True)
        self.preview_panel.set_batch_processing_active(True)

        # Clear previous results when starting a new batch
        self.current_results = []
        # A fresh run has no filed strap yet, so any previously filed batch reverts
        # to a plain archive (its dropdown entry loads its CSV, not this new session).
        self._live_batch_dir = None
        self.results_list.clear()
        # Fully clear the preview (bill image, the Serials crops + overlay, and the
        # Bill Details labels) and take it over with a "Processing…" overlay so the
        # PRIOR run's data doesn't linger until this run finishes.
        try:
            self.preview_panel.clear()
            # On the first run after an install/update, the big overlay explains the
            # one-time GPU-engine init so the ~90s cold model-load isn't a mystery.
            # Consume the flag so it shows only on this first Process.
            first_run = getattr(self, "_first_run_after_update", False)
            self._first_run_after_update = False
            self.preview_panel.show_processing_overlay(first_run_init=first_run)
        except Exception:
            pass
        self._current_input_dir = input_dir
        self._session_dirty = False

        # Save directories to settings
        self.settings.ui.last_input_dir = input_dir
        self.settings.ui.last_output_dir = output_dir
        self.settings.save()

        # Start processing in background thread
        self._start_processing(input_dir, output_dir)

    @Slot(str)
    def _on_organize_requested(self, input_dir: str):
        """Handle organize request from processing panel."""
        from .processing_thread import OrganizeThread

        self.is_processing = True
        self.status_label.setText(f"Organizing: {input_dir}")
        self.processing_panel.set_processing(True)

        # Create and start organize thread
        self.organize_thread = OrganizeThread(
            input_dir,
            use_gpu=self.settings.processing.gpu_acceleration
        )
        self.organize_thread.progress_updated.connect(self._on_organize_progress)
        self.organize_thread.organize_complete.connect(self._on_organize_complete)
        self.organize_thread.error_occurred.connect(self._on_organize_error)
        self.organize_thread.start()

    @Slot(int, int, str)
    def _on_organize_progress(self, current: int, total: int, message: str):
        """Handle organize progress update."""
        if total > 0:
            self.processing_panel.progress_bar.setMaximum(total)
            self.processing_panel.progress_bar.setValue(current)
        self.status_label.setText(message)

    @Slot(dict)
    def _on_organize_complete(self, result: dict):
        """Handle organize completion."""
        self.is_processing = False
        self.processing_panel.set_processing(False)
        self.processing_panel.progress_bar.setValue(0)

        pairs = result.get('pairs_organized', 0)
        corrected = result.get('images_corrected', 0)
        elapsed = result.get('time_taken', 0)

        self.status_label.setText(
            f"Organized {pairs} pairs ({corrected} corrected) in {elapsed:.1f}s - "
            f"Files renamed to Dollar_001.jpg format"
        )

        # Show info dialog
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.information(
            self,
            "Organize Complete",
            f"Folder organized successfully!\n\n"
            f"Pairs organized: {pairs}\n"
            f"Images corrected: {corrected}\n"
            f"Time taken: {elapsed:.1f}s\n\n"
            f"Files renamed to Dollar_001.jpg through Dollar_{pairs*2:03d}.jpg\n\n"
            f"The folder is now ready for faster processing."
        )

    @Slot(str)
    def _on_organize_error(self, error: str):
        """Handle organize error."""
        self.is_processing = False
        self.processing_panel.set_processing(False)
        self.processing_panel.progress_bar.setValue(0)
        self.status_label.setText(f"Error: {error}")

        from PySide6.QtWidgets import QMessageBox
        QMessageBox.critical(self, "Organize Error", error)

    @Slot()
    def _on_stop_requested(self):
        """Handle stop request."""
        if self.processing_thread and self.processing_thread.isRunning():
            self.processing_thread.request_stop()
        self.is_processing = False
        self.status_label.setText("Stopping...")
        self.processing_panel.set_processing(False)
        try:
            self.preview_panel.hide_watch_overlay()
        except Exception:
            pass
        self.preview_panel.set_batch_processing_active(False)

    def _setup_preview_debounce(self):
        """Coalesce rapid selection changes so holding/▲▼-tapping through the
        results list doesn't render every bill it flies past. show_bill() decodes
        the full scan + composites the overlay synchronously on the GUI thread
        (~100-300ms on a big scan); under key auto-repeat those renders queue, the
        event loop stalls, then Qt flushes the backlog -- selection appears to lag
        then jump 6-7 rows at once. We instead defer the render by a short idle and
        restart it on each new selection, so only the bill the user lands on paints.
        """
        self._pending_preview_result = None
        self._preview_debounce = QTimer(self)
        self._preview_debounce.setSingleShot(True)
        self._preview_debounce.setInterval(70)  # ms; below the ~100ms notice floor
        self._preview_debounce.timeout.connect(self._render_pending_preview)

    def _render_pending_preview(self):
        """Render the most-recently-selected bill (debounce fired). Times the
        render and logs only slow ones, so a laggy nav session is measurable in
        the debug log without spamming it on every step."""
        result = self._pending_preview_result
        if result is None:
            return
        import time
        t0 = time.perf_counter()
        self.preview_panel.show_bill(result)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if dt_ms >= 50:
            dlog("preview.show_bill.slow", ms=round(dt_ms, 1),
                 front_file=result.get('front_file'), position=result.get('position'))

    @Slot(dict)
    def _on_result_selected(self, result: dict):
        """Handle selection of a result item. The heavy preview render is debounced
        (see _setup_preview_debounce) so rapid arrow-key nav stays responsive; the
        tree's own selection highlight still updates immediately."""
        self._pending_preview_result = result
        # Mark dirty so autosave captures viewed status
        self._mark_session_dirty()
        # Restart the idle timer: a burst of selection changes collapses to one
        # render of the final bill.
        self._preview_debounce.start()

    @Slot(str, str, str)
    def _on_correction_applied(self, filename: str, original: str, corrected: str):
        """Handle a correction applied via context menu."""
        # Save to correction manager
        self.correction_manager.add_correction(filename, original, corrected)
        self.correction_manager.save()

        # Update status
        self.status_label.setText(f"Correction saved: {original} → {corrected}")

        # Mark session as dirty for autosave (correction modifies session state)
        self._mark_session_dirty()

        # Refresh preview if showing this bill
        selected = self.results_list.get_selected_result()
        if selected and selected.get('front_file') == filename:
            self.preview_panel.show_bill(selected)

    def _on_open_folder(self):
        """Handle open folder action."""
        # Priority: default_working_dir (user setting) > last_input_dir (history) > home
        start_dir = (self.settings.ui.default_working_dir or
                     self.settings.ui.last_input_dir or
                     str(Path.home()))
        folder = QFileDialog.getExistingDirectory(
            self, "Select Scan Folder", start_dir
        )
        if folder:
            self.processing_panel.set_input_dir(folder)

    def _on_settings(self, initial_tab: str = ""):
        """Open settings dialog (optionally on a specific tab)."""
        from .settings_dialog import SettingsDialog
        dialog = SettingsDialog(self.settings, self, initial_tab=initial_tab)
        if dialog.exec():
            self.settings.save()
            self._apply_settings()

    def _on_folders_settings(self):
        """Open settings straight to the Folders tab (from the Monitor-mode
        folder button next to the Watching indicator)."""
        self._on_settings(initial_tab="Folders")

    # ---- Pattern Prices (group-editable CSV, keyed by catalog SKU) ----------
    def _existing_proc_engine(self):
        """The processor's engine IF a processor already exists — never creates
        one (creating a processor loads the YOLO model, which prices don't need)."""
        proc = self.processor
        if not proc and getattr(self, "processing_thread", None):
            proc = self.processing_thread.processor
        return getattr(proc, "pattern_engine", None) if proc else None

    def _price_engine(self):
        """An engine to seed/export prices from. Uses the always-present
        results-view engine; never spins up a processor (and its YOLO model)
        just to read prices."""
        return (getattr(self.results_list, "pattern_engine", None)
                or getattr(self.preview_panel, "pattern_engine", None)
                or self._existing_proc_engine())

    def _reload_price_overrides_all(self):
        """Re-read the prices CSV into every live engine so overrides apply.
        Only touches engines that already exist (no YOLO load)."""
        engines = []
        for e in (getattr(self.results_list, "pattern_engine", None),
                  getattr(self.preview_panel, "pattern_engine", None),
                  self._existing_proc_engine()):
            if e is not None and e not in engines and hasattr(e, "reload_price_overrides"):
                engines.append(e)
        for e in engines:
            try:
                e.reload_price_overrides()
            except Exception:
                pass

    def _open_prices_file(self):
        """Create the prices CSV (seeded from current prices) if needed and open
        it in the user's spreadsheet app for editing. The status line shows its
        path so it's easy to find and send when sharing prices with the group
        (this is why there's no separate Export command)."""
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        from dollar_detective import pattern_prices
        eng = self._price_engine()
        if eng is None:
            QMessageBox.information(
                self, "Pattern Prices",
                "Prices aren't available yet — load or process a batch first.")
            return
        try:
            path = pattern_prices.ensure_seeded(eng)
        except Exception as e:
            QMessageBox.warning(self, "Pattern Prices",
                                f"Couldn't create the prices file:\n{e}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        # Watch the file so saving it in the spreadsheet app reloads prices
        # automatically -- no manual Reload needed.
        self._watch_prices_file(path)
        # Show the path (not a second window) so the user can find the file to
        # send when sharing prices -- this covers what the old Export did.
        self.status_label.setText(
            "Prices file opened — your edits apply automatically when you save it. "
            "To share, send this file: " + str(path))

    def _watch_prices_file(self, path):
        """Watch the prices CSV so an external save auto-reloads the overrides."""
        from PySide6.QtCore import QFileSystemWatcher
        if getattr(self, "_price_watcher", None) is None:
            self._price_watcher = QFileSystemWatcher(self)
            self._price_watcher.fileChanged.connect(self._on_prices_file_changed)
        p = str(path)
        try:
            if p not in self._price_watcher.files():
                self._price_watcher.addPath(p)
        except Exception:
            pass

    def _on_prices_file_changed(self, path):
        """A save landed on the prices file. Debounce (editors fire several
        events and often save-by-replace), then reload once."""
        from PySide6.QtCore import QTimer
        self._pending_prices_path = path
        if getattr(self, "_prices_reload_timer", None) is None:
            self._prices_reload_timer = QTimer(self)
            self._prices_reload_timer.setSingleShot(True)
            self._prices_reload_timer.timeout.connect(self._auto_reload_prices)
        self._prices_reload_timer.start(400)

    def _auto_reload_prices(self):
        """Re-read prices after a watched save; re-arm the watch (a save-by-replace
        drops it) and only reload if the file is actually there."""
        path = getattr(self, "_pending_prices_path", None)
        try:
            if (path and Path(path).exists() and self._price_watcher
                    and path not in self._price_watcher.files()):
                self._price_watcher.addPath(path)
        except Exception:
            pass
        if not (path and Path(path).exists()):
            return
        self._reload_price_overrides_all()
        self.status_label.setText("Prices updated from the file — new prices now showing.")

    def _reload_prices(self):
        """Re-read the prices file after an external edit."""
        self._reload_price_overrides_all()
        QMessageBox.information(
            self, "Pattern Prices",
            "Prices reloaded. New prices show as you view bills and patterns.")

    def _import_prices(self):
        """Load a prices CSV shared by the group and make it active."""
        from dollar_detective import pattern_prices
        src, _ = QFileDialog.getOpenFileName(
            self, "Import Prices CSV", "", "CSV files (*.csv);;All files (*)")
        if not src:
            return
        try:
            n = pattern_prices.import_from(Path(src))
        except Exception as e:
            QMessageBox.warning(self, "Import Prices",
                                f"Couldn't import that file:\n{e}")
            return
        self._reload_price_overrides_all()
        QMessageBox.information(
            self, "Import Prices",
            f"Imported {n} price(s). New prices show as you view bills and patterns.")

    def _on_pattern_manager(self):
        """Open pattern manager dialog."""
        from .pattern_dialog import PatternDialog
        dialog = PatternDialog(self)
        dialog.exec()

        # Pattern Manager edits its OWN engine instance; propagate enable/disable
        # to the other live engines (results list + processor) from the shared
        # settings so the results view, Serial Lookup and Strap Check reflect it
        # without a restart.
        try:
            self.results_list.pattern_engine.sync_enabled_from_settings()
        except Exception:
            pass
        # Sync the processor's engine ONLY if a processor already exists -- do NOT
        # create one here (that would load the YOLO model on Pattern Manager close,
        # which is surprising before any processing). Strap Check syncs its own
        # engine when it opens, so a not-yet-created processor loses nothing.
        proc = self.processor
        if not proc and getattr(self, "processing_thread", None):
            proc = self.processing_thread.processor
        proc_engine = getattr(proc, "pattern_engine", None) if proc else None
        if proc_engine:
            proc_engine.sync_enabled_from_settings()

        # Reload preview panel's pattern engine if patterns were modified
        if dialog.patterns_were_modified():
            self.preview_panel.reload_pattern_engine()

    def _on_crop_manager(self):
        """Open eBay crop manager dialog."""
        import yaml
        from .crop_dialog import EbayCropDialog

        # Load current config: prefer the user's saved copy (writable dir), else
        # the bundled default. Always SAVE to the writable dir (the bundle is
        # read-only when frozen).
        from dollar_detective.resource_path import app_base, user_data_dir
        user_config = user_data_dir() / "config.yaml"
        bundled_config = app_base() / "config.yaml"
        load_path = user_config if user_config.exists() else bundled_config
        if load_path.exists():
            with open(load_path) as f:
                config = yaml.safe_load(f)
        else:
            config = {}

        preview_ctx = self._build_crop_preview_ctx()
        preview_is_sample = False
        if preview_ctx is None:
            # The selected bill couldn't be previewed (none selected, or a restored
            # session whose image files don't resolve). Fall back to the built-in
            # SAMPLE for the active profile's denomination, so the Crop Manager
            # always has a bill to adjust crops on.
            preview_ctx = self._fallback_sample_ctx(config)
            preview_is_sample = preview_ctx is not None
        dialog = EbayCropDialog(config, self, preview_ctx=preview_ctx,
                                wizard_ctx_factory=self._crop_sample_ctx_factory,
                                preview_is_sample=preview_is_sample,
                                sample_ctx_for_denom=self._sample_ctx_for_denom)
        if dialog.exec():
            # Save updated config to the writable location
            updated_config = dialog.get_config()
            config_path = user_config
            with open(config_path, 'w') as f:
                yaml.dump(updated_config, f, default_flow_style=False, sort_keys=False)
            # Active profile (and its denomination) may have changed -> sync the
            # toolbar picker + the Process button label.
            self._refresh_profile_picker()
            self._refresh_process_denomination()
            QMessageBox.information(
                self, "Settings Saved",
                "Crop settings have been saved.\nChanges will apply to future processing."
            )

    def _start_update_check(self, manual: bool = False):
        """Kick off a background GitHub update check. manual=True shows an
        'up to date' message when nothing is newer; the startup check is silent."""
        try:
            from .updater_ui import check_in_background
            self._update_thread = check_in_background(
                self, lambda info: self._on_update_check_result(info, manual))
        except Exception:
            pass

    def _on_update_check_result(self, info, manual: bool):
        """Handle the update-check result on the UI thread."""
        try:
            from .updater_ui import prompt_and_apply, show_up_to_date
            from dollar_detective.version import __version__
            if info is not None:
                prompt_and_apply(self, info)
            elif manual:
                show_up_to_date(self, __version__)
        except Exception:
            pass

    def _revert_update(self, version: str):
        """Reinstall the version we were on before the last in-app update."""
        try:
            from .updater_ui import revert_to_previous
            revert_to_previous(self, version)
        except Exception:
            pass

    def _active_denomination(self) -> int:
        """Denomination of the active crop profile (drives the serial format and
        the Process button label). Reads the same config the pipeline uses."""
        try:
            import yaml
            from dollar_detective.resource_path import app_base, user_data_dir
            user_config = user_data_dir() / "config.yaml"
            path = user_config if user_config.exists() else app_base() / "config.yaml"
            if not path.exists():
                return 1
            with open(path) as f:
                cfg = yaml.safe_load(f) or {}
            active = cfg.get('active_crop_profile')
            profiles = cfg.get('crop_profiles') or {}
            prof = profiles.get(active, {}) if active else {}
            val = prof.get('denomination',
                           (cfg.get('options') or {}).get('denomination', 1))
            return int(val)
        except Exception:
            return 1

    def _refresh_process_denomination(self):
        """Update the Process button to show the active denomination."""
        try:
            self.processing_panel.set_denomination(self._active_denomination())
        except Exception:
            pass

    def _refresh_profile_picker(self):
        """Populate the toolbar profile picker from config (names + active)."""
        try:
            import yaml
            from dollar_detective.resource_path import app_base, user_data_dir
            user_config = user_data_dir() / "config.yaml"
            path = user_config if user_config.exists() else app_base() / "config.yaml"
            names, active = [], None
            if path.exists():
                with open(path) as f:
                    cfg = yaml.safe_load(f) or {}
                names = list((cfg.get('crop_profiles') or {}).keys())
                active = cfg.get('active_crop_profile')
            if not names:
                names, active = ['Default'], active or 'Default'
            self.processing_panel.set_profiles(names, active)
        except Exception:
            pass

    def _on_profile_changed(self, name):
        """Toolbar profile picker changed -> make it the active profile in the
        user config and refresh the Process button's denomination. This is the
        same active_crop_profile the Crop Manager sets, so the two stay in sync."""
        try:
            import yaml
            from dollar_detective.resource_path import app_base, user_data_dir
            user_config = user_data_dir() / "config.yaml"
            path = user_config if user_config.exists() else app_base() / "config.yaml"
            if not path.exists():
                return
            with open(path) as f:
                cfg = yaml.safe_load(f) or {}
            if name in (cfg.get('crop_profiles') or {}):
                cfg['active_crop_profile'] = name
                with open(user_config, 'w') as f:
                    yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
            self._refresh_process_denomination()
        except Exception:
            pass

    _SAMPLE_KEY_BY_DENOM = {1: 'one_dollar', 2: 'two_dollar', 5: 'five_dollar',
                            10: 'ten_dollar', 20: 'twenty_dollar',
                            50: 'fifty_dollar', 100: 'hundred_dollar'}

    def _sample_ctx_for_denom(self, denom):
        """A built-in-sample preview context for a denomination number (else $1 /
        the first available sample). None if nothing usable."""
        try:
            from dollar_detective import crop_samples
            key = self._SAMPLE_KEY_BY_DENOM.get(denom, 'one_dollar')
            s = crop_samples.get(key)
            if s is None:
                avail = crop_samples.discover()
                s = avail[0] if avail else None
            return self._crop_sample_ctx_factory(s['dir']) if s else None
        except Exception:
            return None

    def _fallback_sample_ctx(self, config):
        """A built-in-sample preview context for the active profile's denomination."""
        active = config.get('active_crop_profile')
        prof = (config.get('crop_profiles') or {}).get(active) or {}
        return self._sample_ctx_for_denom(prof.get('denomination'))

    def _crop_sample_ctx_factory(self, sample_dir):
        """Build a crop preview context from a bundled SAMPLE folder, for the Crop
        Manager's Setup Wizard. Unlike the live preview, this MAY load the model
        (the user explicitly opened the wizard); reuses it if already loaded."""
        from pathlib import Path
        from dollar_detective.crop_preview import build_context_from_folder
        proc = self._get_or_create_processor(silent=True)
        if proc is None:
            return None
        # Samples are curated clean/upright — skip alignment (the $1-trained aligner
        # can mis-rotate non-$1 notes).
        return build_context_from_folder(proc, Path(sample_dir), align=False)

    def _build_crop_preview_ctx(self):
        """Build a crop-settings preview from the currently selected bill, reusing
        the already-loaded processor. Returns None if unavailable — never forces a
        model load just to preview."""
        processor = self.processor
        if not processor and getattr(self, 'processing_thread', None):
            processor = self.processing_thread.processor
        if not processor:
            return None
        result = getattr(self.preview_panel, 'current_result', None)
        if not result:
            return None
        front = result.get('front_file')
        back = result.get('back_file')
        if not front:
            return None
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        from dollar_detective.crop_preview import build_context_from_paths
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return build_context_from_paths(
                processor, Path(front), Path(back) if back else None)
        except Exception as e:
            print(f"Crop preview unavailable: {e}")
            return None
        finally:
            QApplication.restoreOverrideCursor()

    def _toggle_review_filter(self, checked: bool):
        """Toggle showing only review items."""
        self.results_list.set_filter('needs_review', checked)

    def _toggle_fancy_filter(self, checked: bool):
        """Toggle showing only fancy bills."""
        self.results_list.set_filter('is_fancy', checked)

    def _toggle_serial_region(self, checked: bool):
        """Toggle serial region panel visibility."""
        self.preview_panel.set_serial_region_visible(checked)
        self.settings.ui.show_serial_region = checked
        self.settings.save()

    def _toggle_details(self, checked: bool):
        """Toggle bill details panel visibility."""
        self.preview_panel.set_details_visible(checked)
        self.settings.ui.show_bill_details = checked
        self.settings.save()

    def _on_layout_changed(self, layout_id: str):
        """Handle layout selection from menu."""
        # Update menu checkmarks
        for lid, action in self.layout_actions.items():
            action.setChecked(lid == layout_id)

        # Apply the layout
        self.layout_manager.apply_layout(layout_id)

        # Re-apply the saved Details divider height (a layout rebuild resets the
        # content splitter to its default sizes).
        QTimer.singleShot(0, lambda: self.preview_panel.set_details_pane_height(
            self.settings.ui.details_pane_height))

        # Save preference
        self.settings.ui.layout_mode = layout_id
        self.settings.save()

    def _setup_columns_menu(self, menu: QMenu):
        """Populate the Columns submenu with toggle actions for each column."""
        columns = self.results_list.get_column_info()
        for col_idx, col_name, col_tooltip, visible in columns:
            action = QAction(col_name, self, checkable=True)
            action.setChecked(visible)
            if col_tooltip:
                action.setToolTip(col_tooltip)
            action.triggered.connect(
                lambda checked, idx=col_idx: self._toggle_column_visibility(idx, checked)
            )
            menu.addAction(action)
            self.column_actions[col_idx] = action

    def _toggle_column_visibility(self, column: int, visible: bool):
        """Toggle visibility of a results list column."""
        self.results_list.set_column_visible(column, visible)

    def _on_column_hidden_from_header(self, column: int, visible: bool):
        """Called when a column is hidden via header right-click menu.

        Updates the View > Columns menu to reflect the change.
        """
        if column in self.column_actions:
            self.column_actions[column].setChecked(visible)

    def _refresh_view(self):
        """Refresh the current view."""
        self.results_list.refresh()

    def _on_about(self):
        """Show about dialog."""
        # Which build is running -- helps users tell the three Windows editions
        # apart (and helps support know what they're on) at a glance.
        edition_names = {
            "openvino": "Standard (OpenVINO)",
            "directml": "DirectML (GPU)",
            "cuda": "NVIDIA (CUDA)",
            "appimage": "Linux (AppImage)",
            "macos": "macOS",
            "source": "source checkout",
        }
        try:
            from dollar_detective import updater
            edition = edition_names.get(updater.detect_edition(), updater.detect_edition())
        except Exception:
            edition = "unknown"
        QMessageBox.about(
            self, "About Dollar Detective",
            f"Dollar Detective v{get_version_string()}\n"
            f"Edition: {edition}\n\n"
            "Automated detection of fancy serial numbers\n"
            "on US currency bills.\n\n"
            "Features:\n"
            "- YOLO-based serial number detection\n"
            "- 50+ pattern recognition rules\n"
            "- Manual correction workflow\n\n"
            "Built with PySide6 and OpenCV"
        )

    def _on_user_guide(self):
        """Render the bundled Markdown user guide to a local HTML page and open it
        in the browser (like the Insights report) -- no internet, no GitHub. Falls
        back to the online copy only if the bundled guide is somehow missing."""
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        try:
            from dollar_detective.resource_path import app_base, user_data_dir
            md_path = app_base() / "docs" / "USER_GUIDE.md"
        except Exception:
            md_path = None
        if not (md_path and md_path.exists()):
            # Bundled guide missing: last-resort online copy so Help still works.
            try:
                from dollar_detective.updater import REPO
            except Exception:
                REPO = "ptbarros/dollar-bill-processor"
            QDesktopServices.openUrl(
                QUrl(f"https://github.com/{REPO}/blob/main/docs/USER_GUIDE.md"))
            return
        try:
            from .guide_render import render_guide_html
            html = render_guide_html(md_path.read_text(encoding="utf-8"))
            out = user_data_dir() / "user_guide.html"
            out.write_text(html, encoding="utf-8")
        except Exception as e:
            QMessageBox.warning(self, "User Guide",
                                f"Couldn't build the user guide:\n{e}")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(out))):
            QMessageBox.information(self, "User Guide",
                                    f"The user guide is at:\n{out}")

    def _on_setup_wizard(self):
        """Run the Scan-mode setup wizard (Help menu, and offered on first Scan use)."""
        from .scan_setup_wizard import ScanSetupWizard
        wiz = ScanSetupWizard(self.settings, self)
        if wiz.exec():
            # Wizard saved new folder/naming settings -> refresh the dependent UI.
            try:
                self._apply_settings()
            except Exception:
                pass
            # Sync the panel's "Process live" checkbox to whatever the wizard set.
            try:
                self.processing_panel.live_check.setChecked(
                    bool(self.settings.processing.live_processing))
            except Exception:
                pass
            self.status_label.setText("Monitor mode setup saved.")

    def _maybe_scan_wizard(self):
        """First time a user enters Scan mode, offer the setup wizard once. Asks at
        most once per session unless they pick 'Don't ask again' (which persists)."""
        if self.settings.ui.scan_wizard_seen:
            return
        if getattr(self, "_scan_wizard_asked", False):
            return
        self._scan_wizard_asked = True
        box = QMessageBox(self)
        box.setWindowTitle("Monitor Mode Setup")
        box.setIcon(QMessageBox.Question)
        box.setText("Looks like it's your first time using Monitor mode.")
        box.setInformativeText(
            "Monitor mode needs to know where your scanner saves images and how to name "
            "straps. Would you like a quick setup wizard to walk through it?")
        yes_btn = box.addButton("Yes, set it up", QMessageBox.AcceptRole)
        box.addButton("Not now", QMessageBox.RejectRole)
        never_btn = box.addButton("Don't ask again", QMessageBox.DestructiveRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is yes_btn:
            self._on_setup_wizard()
        elif clicked is never_btn:
            self.settings.ui.scan_wizard_seen = True
            try:
                self.settings.save()
            except Exception:
                pass

    def _open_send_report(self):
        """Help → Send to Paul…: bundle logs/settings/bills and upload them."""
        from .send_report_dialog import SendReportDialog
        from dollar_detective.resource_path import user_data_dir
        from dollar_detective.version import __version__
        log_paths, crash = [], None
        try:
            from dollar_detective.debug_logger import get_log_path
            lp = Path(get_log_path())
            log_paths = [lp, lp.with_name(lp.name + ".1")]
            crash = lp.with_name("crash.log")
        except Exception:
            pass
        current = getattr(self.preview_panel, "current_result", None)
        queued = [r for r in getattr(self.results_list, "results", []) if r.get("checked")]
        dlg = SendReportDialog(
            self, settings=self.settings, current_bill=current, queued_bills=queued,
            log_paths=log_paths, crash_path=crash,
            settings_path=getattr(self.settings, "path", None),
            reports_dir=user_data_dir() / "reports", app_version=__version__,
            review_folder=self._review_folder())
        dlg.exec()

    def _on_open_debug_log(self):
        """Open the debug log so a user can send it to support. The log lives in
        the per-user data dir (survives updates); if it doesn't exist yet, open
        its folder instead."""
        from PySide6.QtWidgets import QMessageBox
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        try:
            from dollar_detective.debug_logger import get_log_path
            log_path = Path(get_log_path())
        except Exception as e:
            QMessageBox.warning(self, "Open Debug Log",
                                f"Couldn't locate the debug log:\n{e}")
            return
        target = log_path if log_path.exists() else log_path.parent
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(target))):
            QMessageBox.information(self, "Open Debug Log",
                                    f"The debug log is at:\n{log_path}")

    def _export_results(self, format_type: str):
        """Export results to file."""
        if not self.current_results:
            QMessageBox.warning(self, "No Results", "No results to export.")
            return

        if format_type == "csv":
            path, _ = QFileDialog.getSaveFileName(
                self, "Export CSV", "", "CSV Files (*.csv)"
            )
            if path:
                self._export_csv(path)
        elif format_type == "excel":
            path, _ = QFileDialog.getSaveFileName(
                self, "Export Excel", "", "Excel Files (*.xlsx)"
            )
            if path:
                self._export_excel(path)
        elif format_type == "html":
            path, _ = QFileDialog.getSaveFileName(
                self, "Export HTML", "", "HTML Files (*.html)"
            )
            if path:
                self._export_html(path)

    def _auto_export(self, summary: dict):
        """Auto-export CSV and/or summary if enabled in settings."""
        from datetime import datetime
        input_dir = Path(self.settings.ui.last_input_dir)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        exported = []

        # Auto-export CSV
        if self.settings.export.auto_export_csv:
            csv_path = input_dir / f"results_{timestamp}.csv"
            self._export_csv(str(csv_path), quiet=True)
            exported.append(f"CSV: {csv_path.name}")

        # Auto-export summary
        if self.settings.export.auto_export_summary:
            summary_path = input_dir / f"summary_{timestamp}.txt"
            self._export_summary(str(summary_path), summary)
            exported.append(f"Summary: {summary_path.name}")

        if exported:
            self.status_label.setText(
                f"Complete: {summary.get('total', 0)} bills | Auto-exported: {', '.join(exported)}"
            )

    def _export_summary(self, path: str, summary: dict):
        """Export processing summary to text file."""
        from datetime import datetime
        fancy_bills = [r for r in self.current_results if r.get('is_fancy')]

        with open(path, 'w') as f:
            f.write("Dollar Bill Processing Summary\n")
            f.write("=" * 40 + "\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Input: {self.settings.ui.last_input_dir}\n\n")

            f.write(f"Total bills processed: {summary.get('total', 0)}\n")
            f.write(f"Fancy bills found: {summary.get('fancy_count', 0)}\n")
            f.write(f"Bills needing review: {summary.get('review_count', 0)}\n\n")

            if fancy_bills:
                f.write("Fancy Bills:\n")
                f.write("-" * 40 + "\n")
                for bill in fancy_bills:
                    f.write(f"  {bill.get('serial', 'N/A')}: {bill.get('fancy_types', '')}\n")

    def _export_csv(self, path: str, quiet: bool = False):
        """Export results to CSV."""
        import csv
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'position', 'front_file', 'back_file', 'serial', 'fancy_types',
                'confidence', 'baseline_variance', 'seal_x', 'seal_y', 'seal_containment',
                'is_fancy', 'needs_review', 'serial_region_path', 'error',
                'front_align_angle', 'front_align_flipped',
                'series_year', 'front_plate', 'back_plate', 'potential_mule', 'serial_mismatch',
                'viewed', 'cropped', 'sent_for_review', 'checked',
                'note', 'pattern_override', 'pattern_overrides'
            ], extrasaction='ignore')
            writer.writeheader()
            writer.writerows(self.current_results)
        if not quiet:
            self.status_label.setText(f"Exported to {path}")

    def _export_excel(self, path: str):
        """Export results to Excel."""
        try:
            import pandas as pd
            df = pd.DataFrame(self.current_results)
            df.to_excel(path, index=False)
            self.status_label.setText(f"Exported to {path}")
        except ImportError:
            QMessageBox.warning(
                self, "Missing Dependency",
                "pandas and openpyxl are required for Excel export.\n"
                "Install with: pip install pandas openpyxl"
            )

    def _export_html(self, path: str):
        """Export results to HTML report."""
        html = self._generate_html_report()
        with open(path, 'w') as f:
            f.write(html)
        self.status_label.setText(f"Exported to {path}")

    def _generate_html_report(self) -> str:
        """Generate HTML report content."""
        fancy_bills = [r for r in self.current_results if r.get('is_fancy')]
        review_bills = [r for r in self.current_results if r.get('needs_review')]

        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Dollar Bill Processing Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1 {{ color: #2e7d32; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .fancy {{ background-color: #c8e6c9; }}
        .review {{ background-color: #fff3e0; }}
        .summary {{ background-color: #e3f2fd; padding: 15px; margin: 10px 0; }}
    </style>
</head>
<body>
    <h1>Dollar Bill Processing Report</h1>

    <div class="summary">
        <strong>Summary:</strong><br>
        Total Bills: {len(self.current_results)}<br>
        Fancy Bills: {len(fancy_bills)}<br>
        Needs Review: {len(review_bills)}
    </div>

    <h2>Fancy Bills</h2>
    <table>
        <tr><th>Position</th><th>Serial</th><th>Patterns</th><th>Confidence</th></tr>
"""
        for r in fancy_bills:
            html += f"""        <tr class="fancy">
            <td>{r.get('position', '')}</td>
            <td>{r.get('serial', '')}</td>
            <td>{r.get('fancy_types', '')}</td>
            <td>{r.get('confidence', '')}</td>
        </tr>
"""

        html += """    </table>

    <h2>All Bills</h2>
    <table>
        <tr><th>Position</th><th>File</th><th>Serial</th><th>Patterns</th><th>Status</th></tr>
"""
        for r in self.current_results:
            css_class = ""
            if r.get('is_fancy'):
                css_class = "fancy"
            elif r.get('needs_review'):
                css_class = "review"

            status = []
            if r.get('is_fancy'):
                status.append("Fancy")
            if r.get('needs_review'):
                status.append("Review")
            if r.get('error'):
                status.append(r['error'])

            html += f"""        <tr class="{css_class}">
            <td>{r.get('position', '')}</td>
            <td>{r.get('front_file', '')}</td>
            <td>{r.get('serial', '')}</td>
            <td>{r.get('fancy_types', '')}</td>
            <td>{', '.join(status) if status else 'OK'}</td>
        </tr>
"""

        html += """    </table>
</body>
</html>"""
        return html

    def _start_processing(self, input_dir: str, output_dir: str):
        """Start the processing in a background thread."""
        from .processing_thread import ProcessingThread

        self.processing_thread = ProcessingThread(
            input_dir=input_dir,
            output_dir=output_dir,
            use_gpu=self.settings.processing.gpu_acceleration,
            verify_pairs=self.settings.processing.verify_pairs,
            crop_all=self.settings.processing.crop_all,
            auto_crop=self.settings.processing.auto_crop,
            extract_plate_info=self.settings.processing.extract_plate_info,
            debug_logging=self.settings.processing.debug_logging
        )
        self.processing_thread.progress_updated.connect(self._on_progress_updated)
        self.processing_thread.result_ready.connect(self._on_result_ready)
        self.processing_thread.processing_complete.connect(self._on_processing_complete)
        self.processing_thread.error_occurred.connect(self._on_processing_error)

        # Open a ledger session for this batch (best-effort).
        self._ledger_session = None
        led = self._get_ledger()
        if led:
            try:
                from dollar_detective.version import __version__
                self._ledger_session = led.start_session(
                    source_folder=Path(input_dir).name,
                    label=str(input_dir),
                    app_version=__version__,
                )
            except Exception as e:
                print(f"Ledger session start failed: {e}")

        self.processing_thread.start()

    @Slot(int, int, str)
    def _on_progress_updated(self, current: int, total: int, message: str):
        """Handle progress update from processing thread."""
        self.processing_panel.update_progress(current, total)
        self.progress_label.setText(f"{current}/{total}")
        self.status_label.setText(message)
        # Feed the big overlay (manual runs only reach this slot), naming the
        # current step so the verify count and the processing count -- which both
        # run 1..N -- don't look like the batch processing itself twice.
        try:
            fancy = sum(1 for r in self.current_results if r.get('is_fancy'))
            msg = message or ""
            if msg.startswith("Verifying"):
                head = "Verifying front/back pairs"
                sub = "pair verified" if current == 1 else "pairs verified"
            elif msg.startswith("Processing"):
                head = "Processing"
                sub = "bill processed" if current == 1 else "bills processed"
            else:
                head, sub = None, None  # setup messages: keep current heading
            self.preview_panel.set_processing_progress(current, total, fancy, head=head, sub=sub)
        except Exception:
            pass

    @Slot(dict)
    def _on_result_ready(self, result: dict):
        """Handle a single result from processing."""
        self._append_result(result)

    def _append_result(self, result: dict):
        """Record + append one processed bill to the results view (shared by the
        normal batch run and the live/chunked scan path)."""
        # Persist to the bill ledger first (seen-before history, lifetime stats,
        # Insights report) so the seen-before flag is set before the row renders.
        # Best-effort: never let it break processing.
        self._ledger_record(result)
        self.current_results.append(result)
        self.results_list.add_result(result)
        # Mark session as dirty for autosave
        self._mark_session_dirty()
        # Force UI to update immediately (keeps the UI responsive during processing)
        QApplication.processEvents()

    # ------------------------------------------------------------------
    # Bill ledger (persistent per-bill history) — see ledger.py
    # ------------------------------------------------------------------
    def _get_ledger(self):
        """Lazily open the persistent bill ledger. Returns None if unavailable
        (a ledger failure must never block scanning or cropping)."""
        if getattr(self, "_ledger_obj", "unset") == "unset":
            self._ledger_obj = None
            try:
                from dollar_detective.ledger import Ledger
                from dollar_detective.resource_path import user_data_dir
                self._ledger_obj = Ledger(user_data_dir() / "ledger.db")
            except Exception as e:
                print(f"Ledger unavailable: {e}")
        return self._ledger_obj

    @staticmethod
    def _ledger_float(val):
        """Parse a possibly-formatted numeric result field (e.g. '0.95')."""
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def _ledger_record(self, result: dict):
        """Record one processed bill into the ledger (best-effort)."""
        led = self._get_ledger()
        if not led:
            return
        try:
            info = led.record(
                getattr(self, "_ledger_session", None),
                serial=result.get("serial"),
                series_year=result.get("series_year", ""),
                patterns=result.get("fancy_types"),
                is_fancy=result.get("is_fancy"),
                confidence=self._ledger_float(result.get("confidence")),
                needs_review=bool(result.get("needs_review")),
                error=result.get("error") or None,
                stack_position=result.get("position"),
                front_file=result.get("front_file"),
                back_file=result.get("back_file"),
                baseline_variance=self._ledger_float(result.get("baseline_variance")),
                seal_x=self._ledger_float(result.get("seal_x")),
                seal_y=self._ledger_float(result.get("seal_y")),
                seal_containment=self._ledger_float(result.get("seal_containment")),
                star_detected=bool(result.get("star_detected")),
                front_plate=result.get("front_plate", ""),
                back_plate=result.get("back_plate", ""),
                potential_mule=bool(result.get("potential_mule")),
            )
            # Stash prior-history on the result so a future badge can show it.
            if info and info.get("seen_before"):
                result["seen_before"] = True
                result["times_seen"] = (info.get("times_seen") or 0) + 1
                result["prev_kept"] = bool(info.get("kept"))
        except Exception as e:
            print(f"Ledger record failed: {e}")

    def _open_insights(self, custom=None):
        """Render the Insights report from the ledger and open it in a browser.

        `custom` is an optional (start_iso, end_iso, label) extra time window made
        the active one (from Tools -> Insights (Custom Range)); the preset windows
        are always included and switchable in the report itself."""
        import json
        import webbrowser
        from datetime import datetime
        from dollar_detective import insights
        led = self._get_ledger()
        if not led:
            QMessageBox.warning(self, "Insights",
                                "The bill ledger isn't available on this system.")
            return

        # Prefer an already-loaded engine (has settings -> label overrides +
        # loaded price CSV); otherwise a lightweight Lua-only engine (no YOLO/OCR)
        # just to enumerate names, resolve display names and resolve prices. `valid`
        # hides rows for patterns no longer present (e.g. the pulled Green Guide).
        try:
            proc = self.processor or (
                self.processing_thread.processor
                if getattr(self, "processing_thread", None) else None)
            eng = getattr(proc, "pattern_engine", None) if proc else None
            if eng is None:
                from dollar_detective.pattern_engine_v3 import PatternEngineV3
                eng = PatternEngineV3()
            # Make sure the user's edited prices (CSV overrides) are reflected.
            try:
                eng.reload_price_overrides()
            except Exception:
                pass
            valid = set(getattr(eng, "lua_patterns", {}).keys()) or None
        except Exception:
            eng, valid = None, None

        try:
            payload = insights.build_payload(
                led, eng, self._current_enabled_pattern_names(),
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                valid_names=valid, custom=custom)
        except Exception as e:
            QMessageBox.warning(self, "Insights", f"Could not read the ledger:\n{e}")
            return

        try:
            from dollar_detective.resource_path import user_data_dir
            tmpl_path = Path(__file__).parent / "insights_template.html"
            html = tmpl_path.read_text(encoding="utf-8")
            html = html.replace("__LEDGER_DATA__", json.dumps(payload))
            out = user_data_dir() / "insights_report.html"
            out.write_text(html, encoding="utf-8")
            webbrowser.open(out.as_uri())
        except Exception as e:
            QMessageBox.warning(self, "Insights", f"Could not build the report:\n{e}")

    def _open_insights_custom(self):
        """Prompt for a start/end date, then render Insights with that custom
        window active (scan date). Presets stay available in the report."""
        from PySide6.QtWidgets import (QDialog, QDateEdit, QDialogButtonBox,
                                       QFormLayout)
        from PySide6.QtCore import QDate
        dlg = QDialog(self)
        dlg.setWindowTitle("Insights — Custom Range")
        form = QFormLayout(dlg)
        start = QDateEdit(QDate.currentDate().addMonths(-1)); start.setCalendarPopup(True)
        end = QDateEdit(QDate.currentDate()); end.setCalendarPopup(True)
        form.addRow("From (scanned on/after):", start)
        form.addRow("To (scanned before):", end)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        s = start.date().toString("yyyy-MM-dd")
        # End is inclusive to the user; the window is half-open, so bump a day.
        e = end.date().addDays(1).toString("yyyy-MM-dd")
        label = f"{s} → {end.date().toString('yyyy-MM-dd')}"
        self._open_insights(custom=(s, e, label))

    def _get_pattern_engine(self):
        """The live pattern engine (from the processor), creating a processor if
        needed. None if unavailable."""
        proc = self.processor
        if not proc and getattr(self, "processing_thread", None):
            proc = self.processing_thread.processor
        if not proc:
            proc = self._get_or_create_processor()
        return getattr(proc, "pattern_engine", None) if proc else None

    def _current_enabled_pattern_names(self):
        """Names of patterns currently enabled. Uses the live engine if one is
        loaded (accurate, includes library defaults); otherwise falls back to the
        explicit settings selection. Never loads YOLO just for this."""
        proc = self.processor
        if not proc and getattr(self, "processing_thread", None):
            proc = self.processing_thread.processor
        eng = getattr(proc, "pattern_engine", None) if proc else None
        if eng and getattr(eng, "lua_patterns", None):
            return {n for n, p in eng.lua_patterns.items()
                    if getattr(p, "enabled", True)}
        try:
            return set(self.settings.get_enabled_patterns())
        except Exception:
            return set()

    def _on_coverage_check(self):
        """Tools -> Coverage Check. Compare the current selection (Core) against
        the full library over the batch on screen."""
        from .coverage_dialog import CoverageDialog
        results = [r for r in (self.current_results or []) if r.get("serial")]
        if not results:
            QMessageBox.information(
                self, "Coverage Check",
                "Process or load a batch first, then run the coverage check — it "
                "compares your enabled (Core) patterns against the full library on "
                "those bills.")
            return
        engine = self._get_pattern_engine()
        if not engine:
            QMessageBox.warning(self, "Coverage Check", "The pattern engine isn't available.")
            return
        # Reference presets: name -> set of enabled pattern names.
        presets = {}
        for name, data in (self.settings.get_selection_presets() or {}).items():
            ps = (data or {}).get("pattern_states", {}) or {}
            presets[name] = {n for n, on in ps.items() if on}
        CoverageDialog(engine, results, presets, self).exec()

    def _on_strap_check(self):
        """Tools -> Strap Serial Check. Predict fancy notes in a sequential run."""
        from .strap_check_dialog import StrapCheckDialog
        # Use the standalone pattern engine (no processor / YOLO needed -- Strap
        # Check only classifies serials), and refresh its enabled set from settings
        # so Pattern Manager toggles are honored without a restart.
        engine = getattr(self.results_list, "pattern_engine", None)
        if not engine:
            engine = self._get_pattern_engine()  # fallback
        if not engine:
            QMessageBox.warning(self, "Strap Serial Check",
                                "The pattern engine isn't available.")
            return
        engine.sync_enabled_from_settings()
        StrapCheckDialog(engine, self).exec()

    def _archive_ledger(self):
        """Tools → Archive Ledger & Start Fresh: move ledger.db into an archive
        file and let the next access create an empty one."""
        # processing_thread only exists once something has been processed.
        pt = getattr(self, "processing_thread", None)
        busy = ((pt is not None and pt.isRunning())
                or getattr(self, "_monitor_watcher", None) is not None
                or getattr(self, "_live_mode", False))
        if busy:
            QMessageBox.information(
                self, "Archive Ledger",
                "Please wait until processing or Monitor has stopped, then try again.")
            return
        from dollar_detective.ledger import archive_ledger
        from dollar_detective.resource_path import user_data_dir
        db = user_data_dir() / "ledger.db"
        led = self._get_ledger()
        try:
            s = led.stats() if led else {}
        except Exception:
            s = {}
        if not db.exists() or not s.get("observations"):
            QMessageBox.information(self, "Archive Ledger",
                                    "The ledger is already empty — nothing to archive.")
            return
        since = (s.get("first_seen") or "")[:10]
        msg = (f"Your bill history holds {s.get('unique_bills', 0):,} bills from "
               f"{s.get('observations', 0):,} scans"
               + (f" since {since}" if since else "") + ".\n\n"
               "Archiving sets it aside and starts a new, empty history. Insights, "
               "'seen before' and Find Crop by Serial will only know about bills "
               "scanned from now on.\n\n"
               "Nothing is deleted: the old history is saved as an archive file in "
               f"{db.parent / 'ledger_archives'}.\n\nArchive and start fresh?")
        if QMessageBox.question(self, "Archive Ledger & Start Fresh", msg,
                                QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            return
        self._reset_ledger()            # close our handle so the file can move
        self._ledger_session = None     # its session lives in the old ledger
        try:
            dest = archive_ledger(db)
        except Exception as e:
            QMessageBox.warning(self, "Archive Ledger",
                                f"Couldn't archive the ledger; it was left unchanged.\n\n{e}")
            return
        self.status_label.setText("Ledger archived — starting a fresh history.")
        QMessageBox.information(
            self, "Archive Ledger",
            f"Done. The old history was saved to:\n{dest}\n\n"
            "A new, empty history starts with your next scan.")

    def _reset_ledger(self):
        """Close and forget the ledger handle so the next access reopens it
        (used after a restore rewrites ledger.db)."""
        obj = getattr(self, "_ledger_obj", None)
        if obj not in (None, "unset"):
            try:
                obj.close()
            except Exception:
                pass
        self._ledger_obj = "unset"

    def _patterns_dir_for_backup(self):
        """The engine's real user-pattern dir if we have one, else let
        backup_manager compute the default (which matches the engine's logic)."""
        try:
            proc = self.processor or (self.processing_thread.processor
                                      if getattr(self, "processing_thread", None) else None)
            if proc and getattr(proc, "pattern_engine", None):
                return getattr(proc.pattern_engine, "user_patterns_dir", None)
        except Exception:
            pass
        return None

    def _update_watch_info(self):
        """Refresh the Scan-mode 'Watching: <folder> · next strap: N' indicator."""
        try:
            from dollar_detective.resource_path import content_dir
            from dollar_detective.batch_naming import format_batch_name
            folder = str(content_dir())
            nxt = int(self.settings.processing.batch_counter or 0) + 1
            name = format_batch_name(self.settings.processing.batch_name_format, nxt)
            self.processing_panel.set_watching_info(
                f"Watching: {folder}   ·   next strap: {name}")
        except Exception:
            pass

    def _capture_pre_mode_geo(self):
        """Snapshot the window geometry BEFORE a mode switch, LOCK the max width to
        the current width, and FREEZE painting for the duration of the switch.

        On Windows the max-width lock alone doesn't hold: the central layout's
        cached minimum goes stale the instant the panel toggles child visibility,
        and Qt applies that stale (large) minimum to the top-level before our
        invalidate runs -- so the window briefly grows to its manual-mode preferred
        width (~1878px) and the synchronous clamp then snaps it back. The OS has
        already painted the grown client area by then, and that grow->snap-back is
        the 'ghost flicker'. Disabling updates suppresses the intermediate paint so
        only the final (clamped) layout is ever drawn. Re-enabled in the deferred
        clamp; a fallback timer guarantees re-enable even if mode_changed never
        fires."""
        self._pre_mode_geo = self.geometry()
        self.setMaximumWidth(self.width())
        try:
            self.setUpdatesEnabled(False)
        except Exception:
            pass
        # Fallback: never leave the window frozen if the mode_changed path is missed.
        from PySide6.QtCore import QTimer
        QTimer.singleShot(200, self._ensure_updates_enabled)

    def _ensure_updates_enabled(self):
        """Re-enable painting (idempotent) and request a repaint."""
        try:
            if not self.updatesEnabled():
                self.setUpdatesEnabled(True)
                self.update()
        except Exception:
            pass

    @Slot(str)
    def _on_panel_mode_changed(self, mode: str):
        """Processing panel toggled between Manual and Scan modes."""
        if mode == "scan":
            self._update_watch_info()
            # First time into Scan mode: offer the setup wizard, but only once the
            # switch has fully settled (painting is frozen here; a modal now would
            # appear over a mid-transition window).
            if not self.settings.ui.scan_wizard_seen:
                QTimer.singleShot(120, self._maybe_scan_wizard)
        # Capture the window's size/pos BEFORE the layout settles: a mode switch
        # must not resize the user's window (the overall size hint, driven by the
        # preview area, is much larger than the toolbar and Qt/the WM otherwise
        # grows the window to it). The deferred handler restores this.
        # Recompute the WINDOW's cached minimum too: toggling the panel's frames
        # leaves the central layout's size hint stale, so the window min balloons
        # (~2218px) and forces the window wide. Invalidating the central layout (not
        # just the panel's) fixes it before the deferred clamp reads the minimum.
        try:
            cl = self.centralWidget().layout()
            if cl is not None:
                cl.invalidate()
            self.centralWidget().updateGeometry()
            self.updateGeometry()
        except Exception:
            pass
        try:
            g = self._pre_mode_geo; fg = self.frameGeometry()
            dlog("mode.changed", mode=mode,
                 geo=f"{g.x()},{g.y()} {g.width()}x{g.height()}",
                 frame=f"{fg.x()},{fg.y()} {fg.width()}x{fg.height()}",
                 panelHint=self.processing_panel.sizeHint().width(),
                 panelMin=self.processing_panel.minimumSizeHint().width(),
                 winMin=self.minimumSizeHint().width())
        except Exception:
            pass
        # Restore the size SYNCHRONOUSLY while painting is still frozen (set in
        # _capture_pre_mode_geo), then once more deferred as a safety net for any
        # async re-layout. Only the deferred (final) pass releases the width lock
        # and re-enables painting, so the grown intermediate frame is never drawn.
        self._clamp_window_to_screen(final=False)
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._clamp_window_to_screen(final=True))

    def _clamp_window_to_screen(self, final=True):
        """Keep the whole window FRAME (incl. title bar) inside the screen work
        area after a mode switch. Positioning the CLIENT area (geometry()) at the
        work-area top pushed the title bar off the top on Windows, where the frame
        sits above the client rect -- so clamp against frameGeometry() instead.
        Logs geometry to debug_log.txt for diagnosing WM-specific quirks."""
        try:
            scr = self.screen() or QApplication.primaryScreen()
            ag = scr.availableGeometry()
            cur = self.geometry()        # current client rect (may have grown)
            fg = self.frameGeometry()    # includes title bar / borders
            lm, tm = cur.x() - fg.x(), cur.y() - fg.y()      # left/top frame margins
            rm, bm = fg.right() - cur.right(), fg.bottom() - cur.bottom()
            # Prefer the size/pos the window had BEFORE the mode switch (don't let a
            # switch resize the user's window), but never below the layout minimum.
            pre = getattr(self, "_pre_mode_geo", None) or cur
            want_w = max(pre.width(), self.minimumSizeHint().width())
            want_h = max(pre.height(), self.minimumSizeHint().height())
            # Cap the CLIENT size so the FRAME fits the work area.
            neww = max(400, min(want_w, ag.width() - lm - rm))
            newh = max(300, min(want_h, ag.height() - tm - bm))
            # Position so the FRAME (not just the client) stays fully on-screen.
            newx = min(max(pre.x(), ag.x() + lm), ag.x() + ag.width() - rm - neww)
            newy = min(max(pre.y(), ag.y() + tm), ag.y() + ag.height() - bm - newh)
            changed = (neww, newh, newx, newy) != (cur.width(), cur.height(), cur.x(), cur.y())
            dlog("window.clamp",
                 mode=self.processing_panel.current_mode(),
                 ag=f"{ag.x()},{ag.y()} {ag.width()}x{ag.height()}",
                 cur=f"{cur.x()},{cur.y()} {cur.width()}x{cur.height()}",
                 pre=f"{pre.x()},{pre.y()} {pre.width()}x{pre.height()}",
                 margins=f"l{lm} t{tm} r{rm} b{bm}",
                 new=f"{newx},{newy} {neww}x{newh}", changed=changed)
            if changed:
                self.setGeometry(newx, newy, neww, newh)
            if final:
                # Layout has settled: release the max-width lock (user can resize
                # freely) and un-freeze painting so the final layout is drawn once.
                self.setMaximumWidth(16777215)  # QWIDGETSIZE_MAX
                self._ensure_updates_enabled()
        except Exception as e:
            if final:
                try:
                    self.setMaximumWidth(16777215)
                except Exception:
                    pass
                self._ensure_updates_enabled()
            try:
                dlog("window.clamp.error", err=str(e))
            except Exception:
                pass

    def _review_folder(self) -> Path:
        """The folder Save-for-Review accumulates into: the configured Review
        Directory, else the per-user data dir's review/ folder."""
        from dollar_detective.resource_path import user_data_dir
        configured = (self.settings.ui.review_directory or "").strip()
        return Path(configured) if configured else (user_data_dir() / "review")

    def _export_review_bundle(self):
        """File -> Export Review Bundle: zip the accumulated Save-for-Review bills
        (front/back scans + serial crop + the model's detection) into one .zip to
        send. Offers to tidy the folder afterward."""
        from dollar_detective import review_bundle
        from datetime import datetime
        folder = self._review_folder()
        stats = review_bundle.review_bundle_stats(folder)
        if not stats.get("exists") or stats.get("rows", 0) == 0:
            QMessageBox.information(
                self, "Export Review Bundle",
                "No review bills have been saved yet.\n\n"
                "Right-click a result and choose \"Save for Review…\" to flag bills; "
                "they accumulate across straps until you export them here.")
            return
        default_name = f"review_bundle_{datetime.now():%Y-%m-%d}.zip"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Review Bundle", str(Path.home() / default_name),
            "Zip archive (*.zip)")
        if not path:
            return
        try:
            from dollar_detective.version import __version__ as _ver
        except Exception:
            _ver = ""
        try:
            man = review_bundle.export_review_bundle(folder, path, app_version=_ver)
        except Exception as e:
            QMessageBox.critical(self, "Export Review Bundle",
                                 f"Couldn't write the bundle:\n{e}")
            return

        # Offer to tidy the folder so the next batch starts fresh.
        box = QMessageBox(self)
        box.setWindowTitle("Review Bundle Saved")
        box.setText(f"Saved {man.get('rows', 0)} bill(s) to:\n{path}\n\n"
                    "Clear the review folder so the next batch starts fresh?")
        move_btn = box.addButton("Move to 'sent'", QMessageBox.AcceptRole)
        box.addButton("Keep", QMessageBox.RejectRole)
        del_btn = box.addButton("Delete", QMessageBox.DestructiveRole)
        box.setDefaultButton(move_btn)
        box.exec()
        clicked = box.clickedButton()
        try:
            if clicked is move_btn:
                n = review_bundle.archive_review_folder(folder, mode="sent")
                self.status_label.setText(f"Review bundle saved; {n} file(s) moved to 'sent'.")
            elif clicked is del_btn:
                if QMessageBox.question(
                        self, "Delete Review Files",
                        "Permanently delete the saved review files? "
                        "The bundle .zip you just wrote keeps a copy.",
                        QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
                    n = review_bundle.archive_review_folder(folder, mode="delete")
                    self.status_label.setText(f"Review bundle saved; {n} file(s) deleted.")
            else:
                self.status_label.setText("Review bundle saved; review folder kept.")
        except Exception as e:
            QMessageBox.warning(self, "Review Bundle",
                                f"Bundle saved, but tidying the folder failed:\n{e}")

    def _open_review_bundle(self):
        """File -> Open Review Bundle: extract a bundle .zip and page through the
        flagged bills in a read-only viewer."""
        from dollar_detective import review_bundle
        from datetime import datetime
        from dollar_detective.resource_path import user_data_dir
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Review Bundle", str(Path.home()), "Zip archive (*.zip)")
        if not path:
            return
        extract_dir = user_data_dir() / "review_inbox" / datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            res = review_bundle.read_review_bundle(path, extract_dir)
        except Exception as e:
            QMessageBox.critical(self, "Open Review Bundle",
                                 f"Couldn't read the bundle:\n{e}")
            return
        items = res.get("items", [])
        if not items:
            QMessageBox.information(
                self, "Open Review Bundle",
                "This bundle has no review entries (its review_log.csv was empty "
                "or missing).")
            return
        from .review_bundle_dialog import ReviewBundleDialog
        ReviewBundleDialog(items, source_name=Path(path).name, parent=self).exec()

    def _on_backup(self):
        """File -> Back Up Data. Package selected user data into a portable zip."""
        from datetime import datetime
        from dollar_detective import backup_manager
        from .backup_dialog import BackupDialog
        dlg = BackupDialog(self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        cats = dlg.selected_categories()
        if not cats:
            QMessageBox.information(self, "Back Up Data", "Nothing selected to back up.")
            return
        default_name = f"DollarDetective-backup-{datetime.now():%Y%m%d}.zip"
        start = str(Path.home() / default_name)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Backup", start, "Backup files (*.zip)")
        if not path:
            return
        if not path.lower().endswith(".zip"):
            path += ".zip"
        try:
            manifest = backup_manager.create_backup(
                path, categories=cats, include_api_keys=dlg.include_keys(),
                patterns_dir=self._patterns_dir_for_backup())
        except Exception as e:
            QMessageBox.critical(self, "Back Up Data", f"Backup failed:\n{e}")
            return
        included = manifest.get("categories", {})
        lines = "\n".join(f"  • {backup_manager.CATEGORY_LABELS.get(k, k)}: "
                          f"{v.get('count', 0)}" for k, v in included.items())
        QMessageBox.information(
            self, "Backup Complete",
            f"Saved to:\n{path}\n\nIncluded:\n{lines or '  (nothing)'}")

    def _on_restore(self):
        """File -> Restore from Backup. Selectively restore from a backup zip."""
        from datetime import datetime
        from dollar_detective import backup_manager
        from .backup_dialog import RestoreDialog
        from dollar_detective.resource_path import user_data_dir
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Backup", str(Path.home()), "Backup files (*.zip)")
        if not path:
            return
        try:
            manifest = backup_manager.read_manifest(path)
        except Exception as e:
            QMessageBox.critical(self, "Restore", f"Not a valid backup file:\n{e}")
            return
        if not manifest.get("categories"):
            QMessageBox.warning(self, "Restore", "This backup contains no data.")
            return

        dlg = RestoreDialog(manifest, self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        cats = dlg.selected_categories()
        if not cats:
            return
        if QMessageBox.question(
                self, "Restore",
                "This will overwrite current settings/patterns with the backup. "
                "A safety copy of your current data will be saved first.\n\nContinue?"
        ) != QMessageBox.StandardButton.Yes:
            return

        # Safety snapshot of the current state before we overwrite anything.
        try:
            safety = user_data_dir() / f"pre-restore-{datetime.now():%Y%m%d_%H%M%S}.zip"
            backup_manager.create_backup(
                safety, include_api_keys=True,
                patterns_dir=self._patterns_dir_for_backup())
        except Exception as e:
            print(f"Pre-restore safety backup failed: {e}")
            safety = None

        try:
            report = backup_manager.restore_backup(
                path, categories=cats, ledger_mode=dlg.ledger_mode(),
                patterns_dir=self._patterns_dir_for_backup(),
                live_ledger=self._get_ledger())
        except Exception as e:
            QMessageBox.critical(self, "Restore", f"Restore failed:\n{e}")
            return
        self._reset_ledger()

        lines = "\n".join(f"  • {backup_manager.CATEGORY_LABELS.get(k, k)}: {v}"
                          for k, v in report.items())
        tail = f"\n\nSafety copy saved to:\n{safety}" if safety else ""
        QMessageBox.information(
            self, "Restore Complete",
            f"Restored:\n{lines}{tail}\n\nPlease restart Dollar Detective for all "
            f"changes to take effect.")

    @Slot(dict)
    def _on_processing_complete(self, summary: dict):
        """Handle processing completion."""
        self.is_processing = False
        self.processing_panel.set_processing(False)
        # Drop the "Processing" overlay so the finished results' images show.
        try:
            self.preview_panel.hide_watch_overlay()
        except Exception:
            pass
        self.preview_panel.set_batch_processing_active(False)

        # Grab the processor from the thread for alignment feature and preview panel
        if hasattr(self, 'processing_thread') and self.processing_thread:
            self.processor = self.processing_thread.processor
            # Share processor with preview panel to avoid re-loading YOLO
            self.preview_panel.set_processor(self.processor)

        total = summary.get('total', 0)
        fancy = summary.get('fancy_count', 0)
        review = summary.get('review_count', 0)

        self.status_label.setText(
            f"Complete: {total} bills processed, {fancy} fancy, {review} need review"
        )
        self.progress_label.setText("")

        # Trigger immediate autosave on batch completion
        self._trigger_autosave()

        # Auto-export if enabled
        if self.current_results:
            self._auto_export(summary)

        # Auto-archive if enabled, otherwise enable manual archive button
        dlog("processing.complete", total=total, fancy=fancy, review=review,
             auto_archive=self.settings.processing.auto_archive,
             state=fingerprint(self.current_results))
        if self.settings.processing.auto_archive and self.current_results:
            self._archive_manual_batch()

        # Update archive button state
        self.processing_panel.set_archive_available(
            available=bool(self.current_results),
            auto_archive_enabled=self.settings.processing.auto_archive
        )

        # Auto-select the top result (respecting the current sort) so the user can
        # start reviewing immediately without clicking into the list.
        self.results_list.select_top()

        # Monitor mode: this run processed a freshly-filed Straps batch, so refresh
        # the batch picker and keep watching for the next strap.
        if self._monitor_run_active:
            self._monitor_run_active = False
            try:
                self.results_list.refresh_batch_list()
                # Show the just-filed strap as the selected batch (the results on
                # screen already ARE it, so no reload needed). Mark it the live
                # batch so re-selecting it keeps showing the live edits, not the CSV.
                if getattr(self, "_monitor_last_batch", None):
                    self._live_batch_dir = Path(self._monitor_last_batch)
                    self.results_list.set_live_batch_dir(self._monitor_last_batch)
                    self.results_list.select_batch(self._monitor_last_batch)
            except Exception:
                pass
            if self._monitor_watcher:
                self._monitor_watcher.reset_known_files()
            # This strap consumed a batch number, so the "next strap: N" indicator
            # is now stale (it showed the number just filed). Refresh it so the top
            # bar shows the NEXT number without needing an app restart.
            self._update_watch_info()

    # ---- Monitor mode (Option A: watch -> file batch -> normal processing) ----

    def _refresh_scanner_availability(self):
        """Show/hide the Scan button to match the Scanner setting + a connected
        device, and start/stop the feeder auto-start poller. Safe to call on
        startup and whenever settings change."""
        avail = False
        self._scanner_backend = None
        sc = getattr(self.settings, "scanner", None)
        if sc and sc.enabled:
            try:
                from dollar_detective.scanner import get_scanner_backend
                backend, devices = get_scanner_backend()
                if backend and devices:
                    self._scanner_backend = backend
                    avail = True
            except Exception:
                pass
        try:
            self.processing_panel.set_scanner_available(avail)
        except Exception:
            pass
        self._update_feeder_poller()

    def open_scanner_test(self):
        """Tools -> Scanner Test. Not while a scan is running: both would talk
        to the scanner at once."""
        if self._scan_thread is not None:
            QMessageBox.information(self, "Scanner Test",
                                    "Stop the current scan first.")
            return
        from .scanner_lab_dialog import ScannerLabDialog
        self._feeder_timer.stop()          # keep auto-start off the device meanwhile
        self._scanner_lab_open = True
        try:
            ScannerLabDialog(self.settings, self).exec()
        finally:
            self._scanner_lab_open = False
            self._refresh_scanner_availability()   # settings may have changed

    def _update_feeder_poller(self):
        """Run the feeder poll only when it could usefully auto-start a scan:
        scanner enabled + auto-start on + a device + Monitor active + idle."""
        sc = getattr(self.settings, "scanner", None)
        want = bool(sc and sc.enabled and sc.auto_start
                    and not getattr(self, "_scanner_lab_open", False)
                    and self._scanner_backend is not None
                    and getattr(self._scanner_backend, "can_detect_paper", False)
                    and getattr(self, "_monitor_active", False)
                    and self._scan_thread is None)
        if want and not self._feeder_timer.isActive():
            self._feeder_timer.start()
        elif not want and self._feeder_timer.isActive():
            self._feeder_timer.stop()

    def _poll_feeder(self):
        """Timer tick: if paper is in the feeder and we're idle, start a scan."""
        if self._scan_thread is not None or self._scanner_backend is None:
            return
        try:
            if self._scanner_backend.feeder_has_paper():
                self._on_scan_requested()
        except Exception:
            pass

    def _on_scan_requested(self):
        """Direct-scan toggle: drive the connected feed scanner, dropping each
        bill into the watched folder so the Monitor/live pipeline processes it as
        it feeds. Click again to stop."""
        # Already scanning -> stop.
        if self._scan_thread is not None:
            dlog("scan.stop_clicked")
            self.status_label.setText(
                "Stopping — any bills in the feeder finish scanning first…")
            try:
                self._scan_thread.request_stop()
            except Exception:
                pass
            return
        if self._scanner_backend is None:
            return
        from dollar_detective.resource_path import content_dir
        from .scan_thread import ScanThread
        out_dir = str(content_dir())
        # Make sure Monitor is watching the folder so scanned bills are picked up
        # and (if live processing is on) classified as they land.
        if not self._monitor_active:
            self.processing_panel.watch_btn.setChecked(True)
        sc = self.settings.scanner
        self._scan_thread = ScanThread(self._scanner_backend, out_dir,
                                       dpi=int(sc.dpi), duplex=bool(sc.duplex),
                                       color=True, device_id=(None if sc.device == "auto" else sc.device),
                                       start_number=self._scan_counter,
                                       options={"driver": getattr(sc, "driver", "auto")},
                                       parent=self)
        self._scan_thread.status.connect(self.status_label.setText)
        self._scan_thread.finished_ok.connect(self._on_scan_finished)
        self._scan_thread.failed.connect(self._on_scan_failed)
        dlog("scan.start", backend=getattr(self._scanner_backend, "label", "?"),
             out_dir=out_dir, start_number=self._scan_counter, dpi=sc.dpi,
             duplex=sc.duplex, device=sc.device, driver=getattr(sc, "driver", "auto"))
        self.processing_panel.set_scanning(True)
        self._feeder_timer.stop()   # don't poll the USB device while scanning
        self._scan_thread.start()

    def _on_scan_finished(self, total: int):
        """Scan worker done (feeder empty or stopped)."""
        t = self._scan_thread
        self._scan_thread = None
        self.processing_panel.set_scanning(False)
        if t is not None:
            # Continue numbering from where this scan left off, so the next Scan
            # in this session never reuses filenames the pipeline already drained.
            if getattr(t, "final_number", 0):
                self._scan_counter = t.final_number + 1
            self._park_thread(t)
        self._update_feeder_poller()   # resume auto-start if more paper is loaded
        dlog("scan.finished", sides=total, final_number=getattr(t, "final_number", None))
        if self._resume_watch_stop():
            return
        if total <= 0:
            self.status_label.setText(
                "No bills scanned — load a strap in the feeder and click Scan.")
            return
        bills = (total + 1) // 2
        self.status_label.setText(
            f"Scan complete — {bills} bill{'s' if bills != 1 else ''} fed. "
            "Click Stop to file the batch.")

    def _on_scan_failed(self, msg: str):
        """Scan worker error (device busy, jam, offline, ...)."""
        t = self._scan_thread
        self._scan_thread = None
        self.processing_panel.set_scanning(False)
        if t is not None:
            # Keep numbering monotonic even after a failed pass.
            if getattr(t, "final_number", 0):
                self._scan_counter = t.final_number + 1
            self._park_thread(t)
        self._update_feeder_poller()
        dlog("scan.failed", error=msg, final_number=getattr(t, "final_number", None))
        self._resume_watch_stop()
        QMessageBox.warning(self, "Scanner", f"Scanning stopped:\n{msg}")

    def _resume_watch_stop(self) -> bool:
        """If Monitor's Stop was clicked mid-scan, file the strap now that the
        scan has ended -- after a short pause so the watcher sees the last
        files settle. Returns True when it took over."""
        if not getattr(self, "_watch_stop_after_scan", False):
            return False
        self._watch_stop_after_scan = False
        self.status_label.setText("Scan finished — filing the strap…")
        QTimer.singleShot(2000, lambda: self._on_watch_toggled(False))
        return True

    def _on_watch_toggled(self, on: bool):
        """Watch Folder toggle. ON = start collecting scans dropped into the Data
        Folder; OFF (= the user's 'Stop') = file everything collected into ONE
        Straps batch and process it. The strap is fed in several passes with gaps,
        so we never auto-finalize on a pause -- only an explicit Stop closes it."""
        from dollar_detective.resource_path import content_dir
        if on:
            # Decide the mode for THIS scan session up front (can't change mid-scan).
            self._live_mode = bool(self.settings.processing.live_processing)
            if not self._start_monitor(str(content_dir())):
                self._live_mode = False
                self.processing_panel.set_watching(False)
                return
            if self._live_mode and not self._live_begin():
                # Live setup failed -> fall back to collect-then-Stop for this run.
                self._live_mode = False
        else:
            # A direct scan is still running: let it hand over its last pages
            # first, or they'd land after the watcher stops (-> next strap). The
            # scan's finished/failed handler re-enters here once it's done.
            if self._scan_thread is not None:
                self._watch_stop_after_scan = True
                self.status_label.setText("Finishing the scan before filing the strap…")
                try:
                    self._scan_thread.request_stop()
                except Exception:
                    pass
                return
            if getattr(self, "_live_mode", False):
                self._live_request_stop()   # stop watcher, flush remainder, finalize
                return
            filed = self._finalize_monitor_batch()   # while watcher state is intact
            # If a batch was filed, _finalize_monitor_batch has already shown the
            # processing overlay -- keep it up (it shows X/total + fancy as the strap
            # processes, then hides on completion) instead of flashing it away.
            self._stop_monitor(restore_preview=not filed)
            self.processing_panel.set_watching(False)
            if not filed:
                self.status_label.setText("Stopped scanning (no new scans to file)")

    def _start_monitor(self, watch_dir: str):
        """Begin watching `watch_dir`. New scans that arrive are collected until
        the user clicks Stop, which files them into a Straps batch and runs the
        normal pipeline."""
        from .file_watcher import FileWatcher
        from pathlib import Path
        wd = Path(watch_dir).expanduser()
        if not wd.is_dir():
            QMessageBox.warning(self, "Monitor Folder",
                                f"Folder does not exist:\n{wd}")
            return False
        self._stop_monitor()  # clean any prior watcher
        self._monitor_watch_dir = wd
        self._monitor_new_files = set()
        self._scan_counter = None   # fresh strap -> restart scan numbering
        self._monitor_watcher = FileWatcher(wd)
        self._monitor_watcher.new_file_detected.connect(self._on_monitor_file)
        self._monitor_watcher.start()
        self._monitor_active = True
        self._update_feeder_poller()   # Monitor on -> feeder auto-start can run
        try:
            self.preview_panel.show_watch_overlay()
        except Exception:
            pass
        self.status_label.setText(
            f"Scanning {wd} — feed your strap, then click Stop to file the batch")
        return True

    def _park_thread(self, t):
        """Keep a stopping QThread referenced until it actually finishes, then let
        Qt delete it. Without this, a garbage-collected Python wrapper can delete a
        still-running QThread, which aborts the process ("QThread: Destroyed while
        thread is still running") -- the confirmed live-scan Stop crash."""
        if t is None:
            return
        try:
            if t.isFinished():
                t.deleteLater()
                return
            self._parked_threads.append(t)

            def _reap(t=t):
                try:
                    self._parked_threads.remove(t)
                except ValueError:
                    pass
                try:
                    t.deleteLater()
                except Exception:
                    pass
            t.finished.connect(_reap)
        except Exception:
            pass

    def _stop_monitor(self, restore_preview=True):
        """Stop watching (does not touch any filed batches). By default restores the
        normal preview; pass restore_preview=False when a processing overlay should
        stay up because a batch is being processed right after (Stop & File Batch) --
        _on_processing_complete hides it when that run finishes."""
        if restore_preview:
            try:
                self.preview_panel.hide_watch_overlay()
            except Exception:
                pass
        w = self._monitor_watcher
        self._monitor_watcher = None
        if w is not None:
            try:
                w.stop()
                # Short wait so the common case tears down synchronously. If the
                # watcher can't stop in time -- e.g. its directory scan is blocked
                # while the scanner floods the folder with a big chunk -- DO NOT
                # drop the only reference (that deletes a live QThread and aborts).
                # Park it so it self-deletes when it finishes.
                if not w.wait(1500):
                    self._park_thread(w)
            except Exception:
                self._park_thread(w)
        self._monitor_active = False
        self._monitor_new_files = set()
        if hasattr(self, "_feeder_timer"):
            self._feeder_timer.stop()   # Monitor off -> no auto-start polling

    def _on_monitor_file(self, path):
        """A new scan settled in the watch folder: collect it and show a running
        count. In collect mode nothing is filed until Stop; in live mode the scan
        is queued for chunked processing right away."""
        p = Path(path)
        try:
            self._monitor_new_files.add(p)
        except Exception:
            return
        n = len(self._monitor_new_files)
        if getattr(self, "_live_mode", False):
            self._live_pending.append(p)
            try:
                self.preview_panel.set_live_progress(n, self._live_total, self._live_fancy)
            except Exception:
                pass
            self.status_label.setText(
                f"Scanning (live) — {n} in, {self._live_total} processed")
            self._live_try_chunk()
        else:
            try:
                self.preview_panel.set_watch_count(n)
            except Exception:
                pass
            self.status_label.setText(
                f"Scanning — {n} scan{'s' if n != 1 else ''} collected "
                f"(click Stop to file the batch)")

    # ---- Live (chunked) scanning: process scans as they arrive ---------------
    # Approach A: reuse the tested ProcessingThread on small even-cut chunks with
    # ONE warm processor. Heavy work stays on the worker thread (unlike the old
    # monitor_thread, whose slot ran on the GUI thread and froze the UI).

    def _live_begin(self) -> bool:
        """Set up a live scan session: create the batch folder now (scans land in
        it as they process) and open a ledger session. Returns False on failure."""
        try:
            from dollar_detective.resource_path import straps_dir
            from dollar_detective.batch_naming import make_batch_dir
            before = int(getattr(self.settings.processing, "batch_counter", 0) or 0)
            batch = Path(make_batch_dir(
                straps_dir(), self.settings.processing.batch_name_format, self.settings))
        except Exception as e:
            QMessageBox.warning(self, "Monitor Folder",
                                f"Couldn't start the live batch:\n{e}")
            return False
        self._live_batch_dir = batch
        # The strap number this session took, so an empty session can give it
        # back. None if the counter didn't advance (time-based fallback name).
        after = int(getattr(self.settings.processing, "batch_counter", 0) or 0)
        self._live_batch_number = after if after == before + 1 else None
        self._monitor_last_batch = str(batch)
        self._live_pending = []
        self._live_busy = False
        self._live_stopping = False
        self._live_finalized = False
        self._live_next_position = 0
        self._live_total = 0
        self._live_fancy = 0
        self._live_review = 0
        self._live_processor = None
        self._live_part_seq = 0
        self._live_thread = None
        self._live_thread_refs = []

        # Fresh results view; point auto-export at the batch so the results CSV
        # lands inside it (the batch dropdown reopens the batch from that CSV).
        # Remember where things pointed, so an empty session can put them back.
        self._live_prev_dirs = (getattr(self, "_current_input_dir", None),
                                self.settings.ui.last_input_dir,
                                self.settings.ui.last_output_dir)
        self.current_results = []
        self.results_list.clear()
        self._current_input_dir = str(batch)
        self._session_dirty = False
        self.settings.ui.last_input_dir = str(batch)
        self.settings.ui.last_output_dir = str(
            batch / (self.settings.processing.output_subfolder or "fancy_bills"))
        try:
            self.settings.save()
        except Exception:
            pass

        # Ledger session for the live batch (best-effort).
        self._ledger_session = None
        led = self._get_ledger()
        if led:
            try:
                from dollar_detective.version import __version__
                self._ledger_session = led.start_session(
                    source_folder=batch.name, label=str(batch),
                    app_version=__version__)
            except Exception as e:
                print(f"Ledger session start failed: {e}")

        # Treat the preview like a normal batch run: skip heavy YOLO crop ops when
        # a result is clicked mid-scan (cleared in _on_processing_complete).
        try:
            self.preview_panel.set_batch_processing_active(True)
        except Exception:
            pass

        self.status_label.setText("Scanning (live) — processing scans as they arrive…")
        return True

    def _live_try_chunk(self):
        """Start the next chunk if the worker is free and enough scans are queued.
        Even-cut so a front and its back never split across chunks; on Stop, flush
        whatever remains (including a lone tail)."""
        if self._live_busy:
            return
        from dollar_detective.live_chunk import select_live_chunk
        pending = self._live_pending
        # Group by bill (front + _b back) so a missing side can't shift every
        # later pairing; on Stop, flush whatever remains (including a lone tail).
        chunk = select_live_chunk(pending, flush=self._live_stopping)
        if not chunk:
            if self._live_stopping:
                self._live_finalize()
            return
        chosen = set(chunk)
        pending[:] = [p for p in pending if p not in chosen]

        # Stage this chunk into its own subfolder so find_pairs sees only it and
        # the moved originals keep valid absolute paths in the results.
        import shutil
        self._live_part_seq += 1
        part = self._live_batch_dir / f"part_{self._live_part_seq:02d}"
        staged = []
        try:
            part.mkdir(parents=True, exist_ok=True)
            for f in chunk:
                try:
                    dst = part / f.name
                    shutil.move(str(f), str(dst))
                    staged.append(dst)
                except Exception:
                    pass
        except Exception as e:
            self.status_label.setText(f"Live chunk staging failed: {e}")
            return
        if not staged:
            # Nothing actually moved; try again on the next event.
            return

        self._live_busy = True
        out = str(self._live_batch_dir / (self.settings.processing.output_subfolder or "fancy_bills"))
        from .processing_thread import ProcessingThread
        th = ProcessingThread(
            input_dir=str(part),
            output_dir=out,
            use_gpu=self.settings.processing.gpu_acceleration,
            verify_pairs=self.settings.processing.verify_pairs,
            crop_all=self.settings.processing.crop_all,
            auto_crop=self.settings.processing.auto_crop,
            extract_plate_info=self.settings.processing.extract_plate_info,
            debug_logging=self.settings.processing.debug_logging,
            processor=self._live_processor,   # reuse the warm models across chunks
        )
        th.result_ready.connect(self._on_live_result)
        th.processing_complete.connect(self._on_live_chunk_complete)
        th.error_occurred.connect(self._on_live_error)
        self._live_thread = th
        self._live_thread_refs.append(th)     # keep alive until finalize
        th.start()

    @Slot(dict)
    def _on_live_result(self, result: dict):
        """One bill finished inside a live chunk: renumber into a single running
        sequence and append to the results view."""
        self._live_next_position += 1
        result['position'] = self._live_next_position
        if result.get('is_fancy'):
            self._live_fancy += 1
        if result.get('needs_review'):
            self._live_review += 1
        self._live_total += 1
        self._append_result(result)
        # Advance the live overlay's processed/fancy tally as each bill completes.
        try:
            self.preview_panel.set_live_progress(
                len(self._monitor_new_files), self._live_total, self._live_fancy)
        except Exception:
            pass

    @Slot(dict)
    def _on_live_chunk_complete(self, summary: dict):
        """A live chunk finished. Cache its warm processor for the next chunk and
        drain the queue (or finalize if Stop was pressed and nothing remains)."""
        try:
            if self._live_thread is not None and self._live_thread.processor is not None:
                self._live_processor = self._live_thread.processor
        except Exception:
            pass
        self._live_busy = False
        self._live_try_chunk()

    @Slot(str)
    def _on_live_error(self, error: str):
        """A live chunk errored: log it and keep going (don't abort the strap)."""
        self._live_busy = False
        self.status_label.setText(f"Live chunk error: {error}")
        self._live_try_chunk()

    def _live_request_stop(self):
        """Stop pressed during a live scan: stop watching, then flush any remaining
        scans as a final chunk and finalize once the worker is idle."""
        self._live_stopping = True
        # Keep the live overlay up through the final flush (it updates as the tail
        # processes and hides on completion) rather than clearing it on Stop.
        self._stop_monitor(restore_preview=False)
        self.processing_panel.set_watching(False)
        self.status_label.setText("Finishing live batch…")
        if not self._live_busy:
            self._live_try_chunk()   # process the tail; finalizes when drained

    def _live_flatten_parts(self):
        """Lift every scan out of its transient part_NN chunk folder back into
        the batch root and rewrite the result paths to match, so a finished live
        strap is a flat folder of images (like a non-live run) with no part_*
        nesting. The review/preview and the auto-exported CSV both resolve
        front_file/back_file, so those are rewritten in place here, before the
        CSV is written. serial_region_path lives under <batch>/fancy_bills/review
        and is unaffected. Best-effort: a file that can't be moved just keeps its
        current path, so review never breaks."""
        import shutil
        batch = getattr(self, "_live_batch_dir", None)
        if not batch:
            return
        moved = {}   # old absolute path -> new absolute path

        def lift(p: str) -> str:
            if not p:
                return p
            src = Path(p)
            try:
                # Only touch files that live in a part_* subfolder of THIS batch.
                if src.parent.parent != batch or not src.parent.name.startswith("part_"):
                    return p
            except Exception:
                return p
            if p in moved:
                return moved[p]
            dst = batch / src.name
            try:
                if dst.exists() and not (src.exists() and dst.samefile(src)):
                    return p   # name clash -> leave it where it is
                if src.exists():
                    shutil.move(str(src), str(dst))
                moved[p] = str(dst)
                return str(dst)
            except Exception:
                return p

        for r in self.current_results:
            if r.get("front_file"):
                r["front_file"] = lift(r["front_file"])
            if r.get("back_file"):
                r["back_file"] = lift(r["back_file"])

        if not moved:
            return

        # The results tree stores a COPY of each result dict on its items
        # (PySide6 copies on setData), so mutating current_results above does NOT
        # reach what a click reads back. Push the old->new mapping through the
        # same path updater the archive move uses, so the tree items (and the
        # list's own results) point at the flattened files too.
        try:
            self.results_list.update_result_paths(moved)
        except Exception:
            pass

        # Keep the live preview pointing at the right file if it was showing one.
        try:
            pp = self.preview_panel
            if getattr(pp, "_current_front_file", "") in moved:
                pp._current_front_file = moved[pp._current_front_file]
            if getattr(pp, "_current_back_file", "") in moved:
                pp._current_back_file = moved[pp._current_back_file]
        except Exception:
            pass

        # Remove the now-empty part_* folders.
        try:
            for d in sorted(batch.glob("part_*")):
                if d.is_dir():
                    try:
                        d.rmdir()   # only succeeds once it's empty
                    except OSError:
                        pass
        except Exception:
            pass

    def _live_end_empty(self):
        """Undo a live session that scanned nothing: leave live mode, take down
        the "Collecting scans" overlay (back to the previous view), and point the
        folder settings back where they were instead of at the deleted batch.
        The normal finish does this via _on_processing_complete, which an empty
        session skips."""
        self._live_mode = False
        self._monitor_run_active = False
        self._live_thread_refs = []
        try:
            self.preview_panel.hide_watch_overlay()
        except Exception:
            pass
        try:
            self.preview_panel.set_batch_processing_active(False)
        except Exception:
            pass
        prev = getattr(self, "_live_prev_dirs", None)
        if prev:
            cur_in, last_in, last_out = prev
            self._current_input_dir = cur_in
            self.settings.ui.last_input_dir = last_in
            self.settings.ui.last_output_dir = last_out
            try:
                self.settings.save()
            except Exception:
                pass
        self._live_batch_dir = None

    def _live_finalize(self):
        """All live chunks done: hand off to the shared completion path (writes the
        results CSV into the batch, refreshes the batch picker, selects it)."""
        if self._live_finalized:
            return
        self._live_finalized = True
        # Nothing was scanned (e.g. the user started a live session then stopped,
        # or cancelled an empty feed): don't file an empty strap -- it would
        # consume a strap number and leave a gap. Remove the empty batch dir.
        batch = getattr(self, "_live_batch_dir", None)
        if not self._live_total and batch:
            try:
                import shutil
                if not any(Path(batch).rglob("*.jpg")):
                    shutil.rmtree(batch, ignore_errors=True)
                    self.status_label.setText("Stopped — nothing scanned (no strap filed).")
                    # Give the strap number back, unless another strap has
                    # taken a later one since (then a gap is unavoidable).
                    try:
                        taken = getattr(self, "_live_batch_number", None)
                        if taken and self.settings.processing.batch_counter == taken:
                            self.settings.processing.batch_counter = taken - 1
                            self.settings.save()
                    except Exception:
                        pass
                    self._live_end_empty()
                    try:
                        self._update_watch_info()   # show the reclaimed number
                    except Exception:
                        pass
                    return
            except Exception:
                pass
        # Lift the scans out of their transient per-chunk part_NN folders back
        # into the batch root (flat, like a non-live run) before the CSV is
        # written -- nothing is in flight now, so this can't disturb review.
        self._live_flatten_parts()
        summary = {
            'total': self._live_total,
            'fancy_count': self._live_fancy,
            'review_count': self._live_review,
        }
        # Let _on_processing_complete grab the warm processor + refresh/select the
        # batch dropdown (mirrors Option A's monitor finalize).
        self.processing_thread = self._live_thread
        self._monitor_run_active = True   # _monitor_last_batch set in _live_begin
        self._live_mode = False
        self._on_processing_complete(summary)
        # Release chunk threads safely: any that somehow haven't fully finished
        # get parked (kept referenced) until they do, so GC can't delete a running
        # QThread and abort the process.
        for t in self._live_thread_refs:
            if t is not None and t.isRunning():
                self._park_thread(t)
        self._live_thread_refs = []

    def _finalize_monitor_batch(self) -> bool:
        """Stop clicked: move all collected scans into a new Straps batch and run
        the normal pipeline on it. Returns True if a batch was filed."""
        if self.is_processing:
            QMessageBox.information(
                self, "Monitor Folder",
                "A batch is still processing. Give it a moment, then Stop again.")
            return False
        files = [p for p in self._monitor_new_files if p.exists()]
        self._monitor_new_files = set()
        if not files:
            return False
        try:
            import shutil
            from dollar_detective.resource_path import straps_dir
            from dollar_detective.batch_naming import make_batch_dir
            batch = make_batch_dir(straps_dir(), self.settings.processing.batch_name_format, self.settings)
            self._monitor_last_batch = str(batch)
            for f in files:
                try:
                    shutil.move(str(f), str(batch / f.name))
                except Exception:
                    pass
        except Exception as e:
            QMessageBox.warning(self, "Monitor Folder", f"Couldn't file the batch:\n{e}")
            return False
        # Process the just-filed batch with the normal pipeline (output stays
        # self-contained under the batch folder).
        self._monitor_run_active = True
        out = str(batch / (self.settings.processing.output_subfolder or "fancy_bills"))
        self._on_process_requested(str(batch), out)
        return True

    @Slot(str)
    def _on_processing_error(self, error: str):
        """Handle processing error."""
        self.is_processing = False
        self.processing_panel.set_processing(False)
        try:
            self.preview_panel.hide_watch_overlay()
        except Exception:
            pass
        self.preview_panel.set_batch_processing_active(False)
        QMessageBox.critical(self, "Processing Error", error)
        self.status_label.setText(f"Error: {error}")

    def _apply_settings(self):
        """Apply changed settings to the UI."""
        # Apply theme and font size together (they share a stylesheet)
        self._apply_theme_and_font()

        # Update autosave timer in case interval changed
        self._update_autosave_timer()

        # Refresh batch list from archive directory
        self.results_list.refresh_batch_list()

        # Scanner Output Folder / strap naming may have changed -> refresh indicator
        self._update_watch_info()

        # Scanner setting may have been toggled -> show/hide the Scan button + poller
        self._refresh_scanner_availability()

        # Update archive button state based on new settings
        self.processing_panel.set_archive_available(
            available=bool(self.current_results),
            auto_archive_enabled=self.settings.processing.auto_archive
        )

    def _apply_theme_and_font(self):
        """Apply theme and font size to the application.

        Re-applying a global QApplication stylesheet re-polishes every widget.
        On macOS (Qt 6.11) doing that synchronously as the Settings dialog closes
        segfaults inside Cocoa's style application. So: (1) skip entirely when the
        theme AND font are unchanged -- the common "open Settings, click OK"
        case, where the stylesheet is already applied; and (2) when they DID
        change, defer the setStyleSheet to the next event-loop turn so it never
        runs re-entrantly with the dialog's teardown."""
        theme = self.settings.ui.theme
        font_size = self.settings.ui.font_size
        if (getattr(self, "_applied_theme", None) == theme
                and getattr(self, "_applied_font_size", None) == font_size):
            return
        self._applied_theme = theme
        self._applied_font_size = font_size

        from .theme_manager import apply_theme, get_combined_stylesheet
        app = QApplication.instance()
        apply_theme(app, theme)
        stylesheet = get_combined_stylesheet(theme, font_size)

        def _do():
            try:
                app.setStyleSheet(stylesheet)
            except Exception:
                pass
        QTimer.singleShot(0, _do)

    # =========================================================================
    # Lazy Processor Creation
    # =========================================================================

    def _get_or_create_processor(self, silent: bool = False):
        """Get existing processor or create one lazily for cropping/alignment.

        This allows cropping from restored sessions without reprocessing.

        Args:
            silent: If True, don't show error dialogs (used for auto-load on restore)
        """
        if self.processor:
            return self.processor

        # No confirmation prompt: it asked a jargon question ("load the YOLO
        # model?") whose only alternative was cancelling the crop, and it
        # confused users (Kelly, Nov 2026). Just load, with a busy cursor + note.
        # Show progress. The model construction below blocks the UI thread for a
        # few seconds; without a busy cursor the window looks hung (the OS keeps the
        # wait cursor animating even while we're blocked, so it reads as "working").
        self.status_label.setText("Loading the bill detector… (a few seconds, first time only)")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()

        try:
            from dollar_detective.process_production import ProductionProcessor, Config

            # Find the YOLO model (resolve against the app base so it works both
            # from source and when frozen by PyInstaller). The ONNX backend loads
            # best.onnx derived from this path; best.pt only needs to exist.
            from dollar_detective.resource_path import app_base
            base = app_base()
            model_path = base / "models" / "best.pt"
            if not model_path.exists():
                model_path = base / "best.pt"
            if not model_path.exists() and (base / "best.onnx").exists():
                model_path = base / "best.pt"  # ONNX sibling drives inference
            if not model_path.exists() and not (base / "best.onnx").exists():
                if not silent:
                    QMessageBox.warning(
                        self, "Model Not Found",
                        "Could not find YOLO model (best.onnx / best.pt).\n\n"
                        "Please ensure the model file is bundled with the app."
                    )
                self.status_label.setText("Ready")
                return None

            # Load config from config.yaml (crop settings). Prefer the user's
            # saved copy (writable dir) over the bundled default.
            from dollar_detective.resource_path import user_data_dir
            script_dir = base
            patterns_dir = script_dir / "patterns"
            user_config = user_data_dir() / "config.yaml"
            config_path = user_config if user_config.exists() else (script_dir / "config.yaml")

            cfg = Config(config_path) if config_path.exists() else None

            # Create processor with config
            self.processor = ProductionProcessor(
                yolo_model_path=model_path,
                use_gpu=self.settings.processing.gpu_acceleration,
                cfg=cfg,
                patterns_dir=patterns_dir if patterns_dir.exists() else None
            )

            # Share with preview panel
            self.preview_panel.set_processor(self.processor)

            self.status_label.setText("Ready — bill detector loaded")
            return self.processor

        except Exception as e:
            if not silent:
                QMessageBox.warning(
                    self, "Load Error",
                    f"Couldn't load the bill detector:\n\n{str(e)}"
                )
            else:
                print(f"[MainWindow] Failed to load processor: {e}")
            self.status_label.setText("Ready")
            return None
        finally:
            QApplication.restoreOverrideCursor()

    def _load_processor_for_restored_session(self):
        """Load processor automatically after restoring a session."""
        if self.processor:
            return  # Already loaded

        if not self.current_results:
            return  # No session to work with

        print("[MainWindow] Auto-loading processor for restored session...")
        # Loading the processor (YOLO/OCR models) can take a while; show a busy
        # cursor + status so the UI doesn't look frozen during it.
        QApplication.setOverrideCursor(Qt.WaitCursor)
        prev_status = self.status_label.text()
        self.status_label.setText("Preparing processor…")
        QApplication.processEvents()
        try:
            self._get_or_create_processor(silent=True)
        finally:
            QApplication.restoreOverrideCursor()
            self.status_label.setText(prev_status)

    # =========================================================================
    # Autosave & Recovery Methods
    # =========================================================================

    def _setup_autosave_timer(self):
        """Setup the periodic autosave timer."""
        self._autosave_timer = QTimer(self)
        self._autosave_timer.timeout.connect(self._do_autosave)
        self._update_autosave_timer()

    def _update_autosave_timer(self):
        """Update autosave timer based on settings."""
        if self.settings.autosave.enabled:
            interval_ms = self.settings.autosave.interval_seconds * 1000
            self._autosave_timer.start(interval_ms)
        else:
            self._autosave_timer.stop()

    def _check_for_recovery(self):
        """Check for recovery file on startup and offer to restore."""
        if not self.recovery_manager.has_recovery_file():
            return

        info = self.recovery_manager.get_recovery_info()
        if not info or info.get("result_count", 0) == 0:
            # Empty or invalid recovery - clear it
            self.recovery_manager.clear_recovery()
            return

        # Show recovery dialog
        from .recovery_dialog import RecoveryDialog

        dialog = RecoveryDialog(info, self)
        dialog.exec()

        action = dialog.get_action()
        if action == RecoveryDialog.RESTORE:
            self._restore_session()
        elif action == RecoveryDialog.DISCARD:
            self.recovery_manager.clear_recovery()
            self.status_label.setText("Recovery discarded - starting fresh")

    def _restore_session(self):
        """Restore session from recovery file."""
        dlog("RESTORE_session.START", replacing=fingerprint(self.current_results))
        data = self.recovery_manager.load_recovery()
        if not data:
            QMessageBox.warning(self, "Recovery Error", "Failed to load recovery data.")
            return

        # Restore results
        results = data.get("results", [])

        # Normalize boolean fields (handle string "True"/"False" from corrupted data)
        for result in results:
            # Normalize is_fancy
            is_fancy = result.get("is_fancy", False)
            if isinstance(is_fancy, str):
                result["is_fancy"] = is_fancy.lower() == "true"

            # Normalize needs_review
            needs_review = result.get("needs_review", False)
            if isinstance(needs_review, str):
                result["needs_review"] = needs_review.lower() == "true"

            # Normalize front_align_flipped
            flipped = result.get("front_align_flipped", False)
            if isinstance(flipped, str):
                result["front_align_flipped"] = flipped.lower() == "true"

            # Normalize potential_mule
            mule = result.get("potential_mule", False)
            if isinstance(mule, str):
                result["potential_mule"] = mule.lower() == "true"

            # Normalize review status fields
            for key in ("viewed", "cropped", "sent_for_review", "checked"):
                val = result.get(key, False)
                if isinstance(val, str):
                    result[key] = val.lower() == "true"

            # Set alignment data flag if alignment angle is present
            # This enables the Align button to use cached values without needing YOLO
            if "front_align_angle" in result:
                result["_has_alignment_data"] = True

        self.current_results = results
        self._current_input_dir = data.get("input_directory", "")

        # Debug: log what we're restoring
        fancy_count = sum(1 for r in results if r.get("is_fancy"))
        review_count = sum(1 for r in results if r.get("needs_review"))
        has_align = sum(1 for r in results if r.get("front_align_angle", 0) != 0)
        print(f"[Recovery] Restoring {len(results)} results: {fancy_count} fancy, {review_count} needs_review, {has_align} with alignment")
        if results:
            r = results[0]
            print(f"[Recovery] Sample result: is_fancy={r.get('is_fancy')}, needs_review={r.get('needs_review')}, align_angle={r.get('front_align_angle')}")

        # Populate results list in ONE pass. Adding results one at a time
        # (add_result) rebuilt the whole tree per bill = O(n^2) and was the bulk
        # of the multi-second freeze on a big restore; set_results rebuilds once.
        # Show a wait cursor + status so the load never looks frozen.
        count = len(results)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.status_label.setText(f"Loading {count} bills…")
        QApplication.processEvents()
        try:
            self.results_list.set_results(results)
        finally:
            QApplication.restoreOverrideCursor()

        # Update status
        complete = data.get("processing_complete", False)

        status = f"Restored: {count} bills"
        if fancy_count:
            status += f", {fancy_count} fancy"
        if not complete:
            status += " (processing was interrupted)"

        self.status_label.setText(status)

        # Set input directory in processing panel
        if self._current_input_dir:
            self.processing_panel.set_input_dir(self._current_input_dir)

        # Mark as clean (we just loaded from recovery)
        self._session_dirty = False

        # Enable archive button if we have results
        self.processing_panel.set_archive_available(
            available=bool(results),
            auto_archive_enabled=self.settings.processing.auto_archive
        )

        # Proactively load YOLO processor for cropping/alignment
        # Use a short delay to let the UI finish rendering first
        QTimer.singleShot(500, self._load_processor_for_restored_session)

    def _do_autosave(self):
        """Perform periodic autosave if there are changes."""
        if not self.settings.autosave.enabled:
            return

        # Only save if we have results and session is dirty
        if not self.current_results:
            return

        if not self._session_dirty:
            return

        # Normalize boolean fields before saving (prevent string "True"/"False" issues)
        for result in self.current_results:
            for key in ("is_fancy", "needs_review", "front_align_flipped", "potential_mule",
                        "viewed", "cropped", "sent_for_review", "checked"):
                val = result.get(key)
                if isinstance(val, str):
                    result[key] = val.lower() == "true"

        # Determine if processing is complete
        processing_complete = not self.is_processing

        # Get current selection index
        selected = self.results_list.tree.currentItem()
        last_index = -1
        if selected:
            last_index = self.results_list.tree.indexOfTopLevelItem(selected)

        # Save session
        success = self.recovery_manager.save_session(
            results=self.current_results,
            input_directory=self._current_input_dir,
            processing_complete=processing_complete,
            total_processed=len(self.current_results),
            last_selected_index=last_index
        )

        dlog("autosave", success=success, state=fingerprint(self.current_results))
        if success:
            self._session_dirty = False

    def _mark_session_dirty(self):
        """Mark the session as having unsaved changes."""
        self._session_dirty = True

    def _trigger_autosave(self):
        """Force an immediate autosave (e.g., after batch complete)."""
        if self.settings.autosave.enabled and self.current_results:
            self._session_dirty = True
            self._do_autosave()

    def _clear_recovery_after_archive(self):
        """Clear recovery file after successful archive."""
        self.recovery_manager.clear_recovery()
        self._session_dirty = False

    def _on_batch_changed(self, batch_path: str):
        """Handle batch selection change in results list."""
        if batch_path:
            is_live = (self._live_batch_dir is not None
                       and Path(batch_path) == Path(self._live_batch_dir))
            if is_live:
                # This filed strap is the live session's own batch. Re-install the
                # authoritative live dicts so the user's post-processing checks and
                # labels show, instead of the strap's stale processing-time CSV.
                self.preview_panel.clear()
                self.results_list.set_results(self.current_results)
                self.status_label.setText(f"Viewing strap: {Path(batch_path).name}")
                self.processing_panel.set_input_dir(batch_path)
                dlog("session.restored_to_list", state=fingerprint(self.current_results),
                     via="live_batch")
                return
            # Viewing a truly archived strap. Flush any live edits to recovery first
            # so leaving the session can never strand them, then set the input
            # directory to allow reprocessing.
            self._trigger_autosave()
            self.preview_panel.clear()
            self.status_label.setText(f"Viewing strap: {Path(batch_path).name}")
            self.processing_panel.set_input_dir(batch_path)
        else:
            # Back to current session. Selecting an archive had replaced the
            # results display with the archive's dicts; re-install the live
            # results so the list returns to the authoritative session.
            self.preview_panel.clear()
            self.results_list.set_results(self.current_results)
            self.status_label.setText("Current session")
            dlog("session.restored_to_list", state=fingerprint(self.current_results))

    def _archive_manual_batch(self):
        """File the just-processed manual run as the NEXT strap in the sequence --
        the same destination and folder layout as clicking Stop in Scan mode -- so
        it shows up in the batch dropdown alongside scanned straps.

        Source bills are moved (default) or copied per Settings -> archive_copy_mode,
        exactly like Scan mode, and their fancy crops go into <strap>/fancy_bills. A
        results.csv is written into the strap so the dropdown can list/reopen it.
        Returns the strap Path, or None if there was nothing to file."""
        import shutil
        from dollar_detective.resource_path import straps_dir
        from dollar_detective.batch_naming import make_batch_dir

        if not self.current_results:
            return None

        dlog("FILE_STRAP.START", copy_mode=self.settings.processing.archive_copy_mode,
             state=fingerprint(self.current_results))

        # Next strap folder under the Straps dir (e.g. straps/004) -- the same helper
        # Scan mode uses, so manual and scanned straps share one numbering sequence.
        try:
            strap_dir = Path(make_batch_dir(
                straps_dir(), self.settings.processing.batch_name_format, self.settings))
        except Exception as e:
            QMessageBox.warning(self, "File Strap",
                                f"Couldn't create the strap folder:\n{e}")
            return None

        copy_mode = self.settings.processing.archive_copy_mode
        file_op = shutil.copy2 if copy_mode else shutil.move
        op_name = "Copied" if copy_mode else "Filed"

        # Move/copy the source bill images into the strap; track old->new paths so
        # the on-screen results (and any review already done) keep working.
        files_to_file = set()
        for result in self.current_results:
            for key in ("front_file", "back_file"):
                fp = result.get(key, '')
                if fp:
                    files_to_file.add(Path(fp))
        moved_count = 0
        path_mapping = {}
        for file_path in files_to_file:
            if file_path.exists():
                try:
                    dest = strap_dir / file_path.name
                    file_op(str(file_path), str(dest))
                    path_mapping[str(file_path)] = str(dest)
                    moved_count += 1
                except Exception as e:
                    print(f"[MainWindow] Error filing {file_path.name}: {e}")

        # Move/copy the fancy crops into <strap>/fancy_bills too.
        fancy_moved = 0
        subfolder = self.settings.processing.output_subfolder or "fancy_bills"
        output_dir = self._strap_output_dir()
        if output_dir and output_dir.exists() and not self._is_general_folder(output_dir):
            fancy_items = list(output_dir.glob("*"))
            if fancy_items:
                batch_fancy_dir = strap_dir / subfolder
                batch_fancy_dir.mkdir(parents=True, exist_ok=True)
                for item_path in fancy_items:
                    try:
                        dest = batch_fancy_dir / item_path.name
                        if item_path.is_dir():
                            (shutil.copytree if copy_mode else shutil.move)(str(item_path), str(dest))
                        else:
                            file_op(str(item_path), str(dest))
                        fancy_moved += 1
                    except Exception as e:
                        print(f"[MainWindow] Error filing {item_path.name}: {e}")

        # Re-point result paths to their new home inside the strap.
        for result in self.current_results:
            for key in ("front_file", "back_file"):
                fp = result.get(key, '')
                if fp and fp in path_mapping:
                    result[key] = path_mapping[fp]
        self.results_list.update_result_paths(path_mapping)

        # Write results.csv INTO the strap so the batch dropdown lists/reopens it
        # (same self-contained layout Scan mode produces).
        try:
            self._export_batch_csv(strap_dir / "results.csv")
        except Exception as e:
            print(f"[MainWindow] Error writing strap results.csv: {e}")

        # Clear recovery file (the run is now safely filed).
        self._clear_recovery_after_archive()

        # Refresh + select the just-filed strap (no reload -- the on-screen results
        # already ARE it), and advance the "next strap: N" indicator.
        self._monitor_last_batch = str(strap_dir)
        self._live_batch_dir = Path(strap_dir)
        try:
            self.results_list.refresh_batch_list()
            self.results_list.set_live_batch_dir(strap_dir)
            self.results_list.select_batch(str(strap_dir))
        except Exception:
            pass
        try:
            self._update_watch_info()
        except Exception:
            pass

        self.status_label.setText(
            f"{op_name} {moved_count} bills + {fancy_moved} crops as strap {strap_dir.name}")
        dlog("FILE_STRAP.DONE", strap=str(strap_dir), bills=moved_count, fancy=fancy_moved)
        return strap_dir

    def _strap_output_dir(self):
        """The crop output folder File Strap sweeps into <strap>/fancy_bills."""
        subfolder = self.settings.processing.output_subfolder or "fancy_bills"
        out = self.settings.ui.last_output_dir
        cur_in = getattr(self, "_current_input_dir", None)
        if not out and cur_in:
            out = str(Path(cur_in) / subfolder)
        return Path(out) if out else None

    @staticmethod
    def _is_general_folder(path) -> bool:
        """True for folders File Strap must never empty wholesale: the home
        folder, a drive/filesystem root, or a standard personal folder directly
        under home (Desktop, Documents, Pictures, Downloads, ...). Guards against
        an output folder that was pointed somewhere general by mistake."""
        try:
            p = Path(path).resolve()
            home = Path.home().resolve()
        except OSError:
            return True
        if p == home or p.parent == p:
            return True
        return p.parent == home and p.name.lower() in {
            "desktop", "documents", "pictures", "downloads", "videos", "music",
            "onedrive", "dropbox"}

    def _on_archive_requested(self):
        """File Strap button clicked: file the current run as the next strap."""
        if not self.current_results:
            return

        # Say exactly what will move before moving anything.
        from dollar_detective.resource_path import straps_dir
        copy_mode = self.settings.processing.archive_copy_mode
        n_files = len({r.get(k) for r in self.current_results
                       for k in ("front_file", "back_file") if r.get(k)})
        out_dir = self._strap_output_dir()
        n_out = 0
        out_line = ""
        if out_dir and out_dir.exists():
            if self._is_general_folder(out_dir):
                out_line = (f"\n\nThe crop output folder ({out_dir}) looks like a general "
                            "folder, so its contents will be left where they are.")
            else:
                n_out = sum(1 for _ in out_dir.glob("*"))
                if n_out:
                    out_line = f"\n\nAlso {'copied' if copy_mode else 'moved'}: everything in\n{out_dir}\n({n_out} item(s))."
        verb = "Copy" if copy_mode else "Move"
        if QMessageBox.question(
                self, "File Strap",
                f"{verb} this run's {n_files} scan file(s) into the next strap folder "
                f"under\n{straps_dir()}?{out_line}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes) != QMessageBox.StandardButton.Yes:
            return

        self._archive_manual_batch()
        self.processing_panel.reset_archive_button()

    def _export_batch_csv(self, csv_path: Path):
        """Export results to batch CSV file."""
        import csv
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'position', 'front_file', 'back_file', 'serial', 'fancy_types',
                'confidence', 'baseline_variance', 'seal_x', 'seal_y', 'seal_containment',
                'is_fancy', 'needs_review', 'serial_region_path', 'error',
                'front_align_angle', 'front_align_flipped',
                'series_year', 'front_plate', 'back_plate', 'potential_mule', 'serial_mismatch',
                'viewed', 'cropped', 'sent_for_review', 'checked',
                'note', 'pattern_override', 'pattern_overrides'
            ], extrasaction='ignore')
            writer.writeheader()
            writer.writerows(self.current_results)


def run_gui():
    """Launch the GUI application."""
    from dollar_detective.debug_logger import dlog, dlog_raw, get_log_path, install_crash_diagnostics
    dlog("app.start", log=get_log_path())
    print(f"[DollarBill] Debug log: {get_log_path()}")

    # Arm crash diagnostics before any Qt/CUDA work so a hard crash (e.g. the
    # experimental live-scan Stop teardown) leaves a native stack instead of
    # vanishing silently. faulthandler -> crash.log; Qt messages -> debug_log.txt.
    install_crash_diagnostics()
    try:
        from PySide6.QtCore import qInstallMessageHandler, QtMsgType
        _QT_LEVEL = {
            QtMsgType.QtDebugMsg: "DEBUG", QtMsgType.QtInfoMsg: "INFO",
            QtMsgType.QtWarningMsg: "WARNING", QtMsgType.QtCriticalMsg: "CRITICAL",
            QtMsgType.QtFatalMsg: "FATAL",
        }

        def _qt_message_handler(mode, context, message):
            try:
                dlog_raw(f"[QT {_QT_LEVEL.get(mode, 'MSG')}] {message}")
            except Exception:
                pass
        qInstallMessageHandler(_qt_message_handler)
    except Exception:
        pass

    app = QApplication(sys.argv)
    app.setApplicationName("Dollar Detective")
    app.setOrganizationName("DollarDetective")

    # App / window / taskbar icon (bundled under assets/).
    from PySide6.QtGui import QIcon
    from dollar_detective.resource_path import app_base
    _icon_path = app_base() / "assets" / "icon.png"
    if _icon_path.exists():
        app.setWindowIcon(QIcon(str(_icon_path)))

    # Apply theme and font size from settings
    from .theme_manager import apply_theme, get_combined_stylesheet
    settings = get_settings()
    apply_theme(app, settings.ui.theme)
    stylesheet = get_combined_stylesheet(settings.ui.theme, settings.ui.font_size)
    app.setStyleSheet(stylesheet)

    window = MainWindow()
    window.show()

    exit_code = app.exec()

    # Qt widgets, the Lua runtimes (lupa) held by the several PatternEngine
    # instances, and onnxruntime all get torn down non-deterministically during
    # normal interpreter shutdown, which can segfault (core dump + a slow exit)
    # *after* all real work is done. Everything that must persist has already
    # been flushed by closeEvent (final autosave) and _cleanup_resources
    # (threads/processor stopped), and the debug log flushes per line, so skip
    # the crash-prone native teardown with a hard exit.
    import os
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(exit_code if isinstance(exit_code, int) else 0)


if __name__ == "__main__":
    run_gui()
