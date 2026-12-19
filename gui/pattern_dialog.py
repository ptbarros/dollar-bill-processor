"""
Pattern Dialog - Manage pattern enable/disable and testing.

Supports both YAML-based simple rules and Lua script patterns.
"""

import sys
import re
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTreeWidget, QTreeWidgetItem,
    QGroupBox, QLineEdit, QPushButton, QDialogButtonBox, QLabel,
    QTextEdit, QSplitter, QHeaderView, QCheckBox, QListWidget,
    QListWidgetItem, QFormLayout, QComboBox, QMessageBox, QColorDialog,
    QTabWidget, QWidget, QSpinBox, QFrame, QApplication, QPlainTextEdit,
    QInputDialog, QMenu, QSizePolicy, QScrollArea, QFileDialog, QStackedWidget
)
from PySide6.QtCore import Qt, QTimer, Signal, QThread
from PySide6.QtGui import QColor, QFont, QSyntaxHighlighter, QTextCharFormat, QFontMetrics

# Add parent for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from dollar_detective.pattern_engine_v3 import PatternEngineV3 as PatternEngine
HAS_V3_ENGINE = True

from dollar_detective.settings_manager import get_settings

# Import pattern recipes for wizard
from gui.pattern_recipes import get_all_recipes, ParameterDef
from gui.screen_fit import fit_to_screen, scrollable

# Import AI pattern generator
from gui.ai_pattern_generator import AIPatternGenerator

# Try to import QScintilla for better code editing
try:
    from PyQt5.Qsci import QsciScintilla, QsciLexerLua
    HAS_QSCINTILLA = True
except ImportError:
    HAS_QSCINTILLA = False


class ColorPickerDialog(QDialog):
    """Color picker dialog with Clear Color option."""

    # Result codes
    CANCELLED = 0
    COLOR_SELECTED = 1
    COLOR_CLEARED = 2

    def __init__(self, parent=None, title="Choose Color", initial_color=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.selected_color = None
        self.result_code = self.CANCELLED

        layout = QVBoxLayout(self)

        # Color dialog widget (non-modal, embedded)
        self.color_dialog = QColorDialog(self)
        self.color_dialog.setWindowFlags(Qt.Widget)  # Embed as widget, not separate window
        self.color_dialog.setOptions(
            QColorDialog.DontUseNativeDialog |
            QColorDialog.NoButtons  # We'll add our own buttons
        )
        if initial_color:
            self.color_dialog.setCurrentColor(initial_color)
        layout.addWidget(self.color_dialog)

        # Button row
        btn_layout = QHBoxLayout()

        clear_btn = QPushButton("Clear Color")
        clear_btn.clicked.connect(self._on_clear)
        btn_layout.addWidget(clear_btn)

        btn_layout.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)

        ok_btn = QPushButton("OK")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self._on_ok)
        btn_layout.addWidget(ok_btn)

        layout.addLayout(btn_layout)

    def _on_ok(self):
        self.selected_color = self.color_dialog.currentColor()
        self.result_code = self.COLOR_SELECTED
        self.accept()

    def _on_clear(self):
        self.selected_color = None
        self.result_code = self.COLOR_CLEARED
        self.accept()

    @staticmethod
    def getColor(initial=None, parent=None, title="Choose Color"):
        """Show dialog and return (result_code, color).

        Returns:
            (COLOR_SELECTED, QColor) - User picked a color
            (COLOR_CLEARED, None) - User clicked Clear Color
            (CANCELLED, None) - User cancelled
        """
        dialog = ColorPickerDialog(parent, title, initial)
        dialog.exec()
        return dialog.result_code, dialog.selected_color


class CorpusBuildThread(QThread):
    """Builds the "random matching serial" corpus off the GUI thread.

    Uses its OWN PatternEngine instance (a separate Lua runtime) so it never
    races the dialog's engine, and force-enables every pattern so disabled ones
    still get corpus hits (classify() skips disabled patterns). Emits the built
    corpus dict, or nothing if cancelled. It's a one-time ~2-minute warm-up; the
    result is cached to user-data and reused until the patterns change.
    """
    built = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            from dollar_detective import example_corpus
            from dollar_detective.pattern_engine_v3 import PatternEngineV3
            engine = PatternEngineV3()
            for info in engine.lua_patterns.values():
                info.enabled = True
            data = example_corpus.build(engine, cancel=lambda: self._cancel)
            if data is not None and not self._cancel:
                try:
                    example_corpus.save(data)
                except Exception as e:
                    print(f"[corpus] save failed: {e}")
                self.built.emit(data)
        except Exception as e:
            print(f"[corpus] build failed: {e}")


class OddsExactThread(QThread):
    """Computes a pattern's EXACT odds over all 96M serials off the GUI thread
    (~5 min, one core) and writes the precise Odds: header into its .lua file.

    The file rewrite is the durable deliverable and happens inside run(), so it
    completes even if the dialog has since closed. Emits progress(name, done,
    total) and done(name, result)."""
    progress = Signal(str, int, int)
    done = Signal(str, object)

    def __init__(self, name: str, script: str, file_path, helpers_path, parent=None):
        super().__init__(parent)
        self._name = name
        self._script = script
        self._file_path = file_path
        self._helpers = helpers_path
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        from dollar_detective import rarity_estimate
        try:
            result = rarity_estimate.sweep_exact(
                self._script, helpers_path=self._helpers,
                cancel=lambda: self._cancel,
                progress=lambda d, t: self.progress.emit(self._name, d, t))
        except Exception as e:
            result = {"estimable": True, "error": str(e)}
        # Bake the header for a clean, non-cancelled exact count.
        if (result.get("exact") and not result.get("cancelled")
                and result.get("count") and self._file_path):
            try:
                rarity_estimate.write_odds_header(
                    self._file_path, result["one_in_x"], result["count"])
                result["written"] = True
            except Exception as e:
                result["write_error"] = str(e)
        self.done.emit(self._name, result)


# Background exact-odds jobs are kept alive here so a running QThread is never
# garbage-collected when the dialog that launched it closes mid-sweep.
_EXACT_JOBS: list = []


class OddsEstimateThread(QThread):
    """Samples a pattern's match() off the GUI thread for a live odds estimate.

    Builds its OWN Lua runtime (via rarity_estimate.estimate), so it never races
    the dialog's engine. Emits (generation, result_dict); the dialog ignores a
    result whose generation is stale (a newer estimate has since been queued)."""
    done = Signal(int, object)

    def __init__(self, gen: int, script: str, helpers_path, sample_size: int = 150_000, parent=None):
        super().__init__(parent)
        self._gen = gen
        self._script = script
        self._helpers = helpers_path
        self._n = sample_size

    def run(self):
        try:
            from dollar_detective import rarity_estimate
            result = rarity_estimate.estimate(
                self._script, sample_size=self._n, helpers_path=self._helpers)
        except Exception as e:
            result = {"estimable": True, "error": str(e)}
        self.done.emit(self._gen, result)


class PatternDialog(QDialog):
    """Dialog for managing patterns and testing serials."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.engine = PatternEngine()
        self.settings = get_settings()
        self._patterns_modified = False  # Track if patterns were changed
        # Precomputed "random matching serial" corpus (see example_corpus.py):
        # loaded from cache or built lazily in the background on first use. Until
        # it's ready, Generate Random falls back to the structure-mutator.
        self._corpus = None
        self._corpus_thread = None
        self._corpus_notice_shown = False  # show the "building in background" notice once per session
        self._exact_thread = None          # background exact-odds sweep (one at a time)

        self.setWindowTitle("Pattern Manager")
        self.setMinimumSize(600, 400)  # layout sets the real floor (~800 wide); 600 tall blocked 1366x768 at 125%+
        self._setup_ui()
        self._load_patterns()
        self._restore_window_geometry()

    def patterns_were_modified(self) -> bool:
        """Return True if patterns were created, deleted, or modified during this session."""
        return self._patterns_modified

    def _setup_ui(self):
        """Setup the dialog UI."""
        layout = QVBoxLayout(self)

        # Name-collision banner: shown only when a user pattern's internal name
        # clashes with a built-in (the built-in wins; the duplicate is inactive).
        self.collision_bar = QWidget()
        _cb = QHBoxLayout(self.collision_bar)
        _cb.setContentsMargins(8, 4, 8, 4)
        self.collision_label = QLabel("")
        self.collision_label.setWordWrap(True)
        self.collision_label.setStyleSheet("color:#7a5300;")
        _cb.addWidget(self.collision_label, 1)
        self.collision_btn = QPushButton("Resolve…")
        self.collision_btn.clicked.connect(self._resolve_collisions)
        _cb.addWidget(self.collision_btn)
        self.collision_bar.setStyleSheet(
            "QWidget { background:#fff3cd; border:1px solid #ffe08a; border-radius:4px; }")
        self.collision_bar.hide()
        layout.addWidget(self.collision_bar)

        # Exact-odds bake banner: shown while a background sweep computes the
        # precise Odds: header for a just-saved digit-based pattern (~5 min).
        self.odds_bar = QWidget()
        _ob = QHBoxLayout(self.odds_bar)
        _ob.setContentsMargins(8, 4, 8, 4)
        self.odds_bar_label = QLabel("")
        self.odds_bar_label.setWordWrap(True)
        self.odds_bar_label.setStyleSheet("color:#15507a;")
        _ob.addWidget(self.odds_bar_label, 1)
        self.odds_bar_cancel = QPushButton("Cancel")
        self.odds_bar_cancel.clicked.connect(self._cancel_exact_odds)
        _ob.addWidget(self.odds_bar_cancel)
        # Style only the bar itself (an unscoped "QWidget {...}" also boxed the
        # label and Cancel button), and never let it grow taller than its text:
        # it used to soak up spare dialog height and shove the list down.
        self.odds_bar.setObjectName("oddsBar")
        self.odds_bar.setAttribute(Qt.WA_StyledBackground, True)
        self.odds_bar.setStyleSheet(
            "#oddsBar { background:#e6f0f7; border:1px solid #a9ccea; border-radius:4px; }")
        self.odds_bar.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.odds_bar.hide()
        layout.addWidget(self.odds_bar)

        # Main splitter
        splitter = QSplitter(Qt.Horizontal)

        # Left panel - Pattern list
        left_panel = QGroupBox("Patterns")
        left_layout = QVBoxLayout(left_panel)

        # Search/filter
        filter_layout = QHBoxLayout()
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter patterns...")
        self.filter_edit.textChanged.connect(self._filter_patterns)
        filter_layout.addWidget(self.filter_edit)

        self.show_disabled_check = QCheckBox("Show disabled")
        self.show_disabled_check.setChecked(True)
        self.show_disabled_check.stateChanged.connect(self._filter_patterns)
        filter_layout.addWidget(self.show_disabled_check)

        left_layout.addLayout(filter_layout)

        # Pattern tree - grouped by library, sortable by tier
        self.pattern_tree = QTreeWidget()
        self.pattern_tree.setHeaderLabels(["Pattern", "Tier", "Enabled", "Color", "Catalog", "Price"])
        self.pattern_tree.setRootIsDecorated(True)
        self.pattern_tree.itemChanged.connect(self._on_item_changed)
        self.pattern_tree.itemSelectionChanged.connect(self._on_selection_changed)
        self.pattern_tree.itemDoubleClicked.connect(self._on_item_double_click)
        self.pattern_tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.pattern_tree.customContextMenuRequested.connect(self._on_context_menu)
        self.pattern_tree.setSortingEnabled(True)

        header = self.pattern_tree.header()
        header.setSectionsMovable(True)  # Allow reordering columns by dragging
        header.setStretchLastSection(False)  # Pattern (col 0) absorbs slack instead
        header.setSortIndicatorShown(True)
        # Pattern name column stretches to fill; the metadata columns are fixed
        # width so Price stays narrow rather than ballooning as the last column.
        header.setSectionResizeMode(0, QHeaderView.Stretch)      # Pattern
        header.setSectionResizeMode(1, QHeaderView.Interactive)  # Tier
        header.setSectionResizeMode(2, QHeaderView.Interactive)  # Enabled
        header.setSectionResizeMode(3, QHeaderView.Interactive)  # Color
        header.setSectionResizeMode(4, QHeaderView.Interactive)  # Catalog
        header.setSectionResizeMode(5, QHeaderView.Interactive)  # Price

        # Restore saved column widths/order or use defaults
        self._restore_column_widths()

        # Save column widths and order when changed
        header.sectionResized.connect(self._save_column_widths)
        header.sectionMoved.connect(self._save_column_widths)

        left_layout.addWidget(self.pattern_tree)

        # Enable/disable all buttons
        btn_layout = QHBoxLayout()
        enable_all_btn = QPushButton("Enable All")
        enable_all_btn.clicked.connect(self._enable_all)
        btn_layout.addWidget(enable_all_btn)

        disable_all_btn = QPushButton("Disable All")
        disable_all_btn.clicked.connect(self._disable_all)
        btn_layout.addWidget(disable_all_btn)

        btn_layout.addSpacing(12)

        export_sel_btn = QPushButton("Export Selection…")
        export_sel_btn.setToolTip("Save which patterns are enabled/disabled to a file "
                                  "you can back up or share (e.g. send to a friend).")
        export_sel_btn.clicked.connect(self._export_selection)
        btn_layout.addWidget(export_sel_btn)

        import_sel_btn = QPushButton("Import Selection…")
        import_sel_btn.setToolTip("Load an enabled/disabled selection from a file — "
                                  "matches someone else's pattern setup exactly.")
        import_sel_btn.clicked.connect(self._import_selection)
        btn_layout.addWidget(import_sel_btn)

        left_layout.addLayout(btn_layout)

        # Pattern-bundle buttons (share the actual patterns, not just the on/off
        # list — includes any DataFile CSV/JSON a pattern needs).
        bundle_layout = QHBoxLayout()
        export_bundle_btn = QPushButton("Export Pattern…")
        export_bundle_btn.setToolTip(
            "Save the selected pattern — including any data file it uses — to a "
            ".ddpat file you can share. Select a pattern in the list first.")
        export_bundle_btn.clicked.connect(self._export_bundle)
        bundle_layout.addWidget(export_bundle_btn)

        import_bundle_btn = QPushButton("Import Pattern…")
        import_bundle_btn.setToolTip(
            "Add a pattern someone shared with you as a .ddpat file, including any "
            "data file it uses.")
        import_bundle_btn.clicked.connect(self._import_bundle)
        bundle_layout.addWidget(import_bundle_btn)

        remove_library_btn = QPushButton("Remove Library…")
        remove_library_btn.setToolTip(
            "Remove an add-on library you imported from a .ddpat file. "
            "Deletes that library's patterns; the built-in patterns are not affected.")
        remove_library_btn.clicked.connect(self._remove_library)
        bundle_layout.addWidget(remove_library_btn)

        bundle_layout.addStretch()
        left_layout.addLayout(bundle_layout)


        # (Removed from the UI while decluttering: the "Labels:" row — Strip
        # "CS-", Back Up…, Restore…. Label back up/restore is redundant with the
        # app's File -> Backup, which already includes custom labels. The
        # _strip_cs_labels/_backup_labels/_restore_labels methods are kept in
        # case we reintroduce them, e.g. in a Tools menu.)

        splitter.addWidget(left_panel)

        # Right panel - Details and testing
        right_panel = QGroupBox("Details && Testing")  # && = a literal & (single & is a shortcut marker)
        right_layout = QVBoxLayout(right_panel)

        # Pattern details
        details_group = QGroupBox("Selected Pattern")
        details_layout = QVBoxLayout(details_group)

        self.pattern_name_label = QLabel("-")
        self.pattern_name_label.setStyleSheet("font-weight: bold; font-size: 15px;")
        details_layout.addWidget(self.pattern_name_label)

        # ---- Info block (read-only): the DESCRIPTION is the headline, with Odds +
        # Price and Examples kept right beside it, grouped in a subtle accented card
        # so it reads as one thing instead of getting lost between the editable
        # override fields (which now live under "Customize" below). Card colors
        # adapt to the active theme.
        try:
            from .theme_manager import is_dark_theme
            _dark = is_dark_theme(self.settings.ui.theme)
        except Exception:
            _dark = True
        _card_bg, _card_bd = ("#262a30", "#363b42") if _dark else ("#eef1f5", "#c9d0d8")

        self.pattern_desc_label = QLabel("-")
        self.pattern_desc_label.setWordWrap(True)
        self.pattern_desc_label.setStyleSheet("font-size: 12px;")

        self.pattern_odds_label = QLabel("Odds: -")
        self.pattern_odds_label.setStyleSheet("color: #1976D2; font-weight: bold;")
        self.pattern_price_label = QLabel("Price: -")
        self.pattern_price_label.setStyleSheet("color: #2e7d32; font-weight: bold;")
        odds_price_row = QHBoxLayout()
        odds_price_row.addWidget(self.pattern_odds_label)
        odds_price_row.addSpacing(18)
        odds_price_row.addWidget(self.pattern_price_label)
        odds_price_row.addStretch(1)

        self.pattern_examples_label = QLabel("Examples: -")
        self.pattern_examples_label.setWordWrap(True)

        # "Also known as:" -- the pattern's effective searchable aliases (built-in
        # AKA header + any the user added). Muted; hidden when the pattern has none.
        self.pattern_aka_label = QLabel("")
        self.pattern_aka_label.setWordWrap(True)
        self.pattern_aka_label.setStyleSheet("color: gray; font-style: italic;")
        self.pattern_aka_label.setVisible(False)

        info_card = QFrame()
        info_card.setObjectName("patternInfoCard")
        info_card.setStyleSheet(
            "QFrame#patternInfoCard{background:%s; border:1px solid %s;"
            " border-left:3px solid #1976D2; border-radius:6px;}"
            "QFrame#patternInfoCard QLabel{background:transparent;}" % (_card_bg, _card_bd))
        info_layout = QVBoxLayout(info_card)
        info_layout.setContentsMargins(12, 10, 12, 10)
        info_layout.setSpacing(6)
        info_layout.addWidget(self.pattern_desc_label)
        info_layout.addLayout(odds_price_row)
        info_layout.addWidget(self.pattern_examples_label)
        info_layout.addWidget(self.pattern_aka_label)
        details_layout.addWidget(info_card)

        # ---- Customize: the editable settings-layer overrides, demoted below the
        # info block under a quiet header (they're touched far less often than the
        # description is read).
        customize_hdr = QLabel("CUSTOMIZE")
        customize_hdr.setStyleSheet(
            "color: #8a9199; font-size: 10px; font-weight: bold; margin-top: 4px;")
        details_layout.addWidget(customize_hdr)

        # Display name -- a settings-layer override of what the pattern is SHOWN as
        # (results column, dialogs, printed labels), distinct from the printed Avery
        # "labels". An editable combo: its drop-down lists the pattern's default name
        # plus every alias (built-in + your own), so you can PICK a shorter/alternate
        # name to display, or type a custom one. Reset restores the default. Picking
        # or typing stores the chosen STRING as the override (never an index), so it
        # degrades gracefully if the alias list later changes.
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Display name:"))
        self.label_edit = QComboBox()
        self.label_edit.setEditable(True)
        self.label_edit.setInsertPolicy(QComboBox.NoInsert)
        self.label_edit.setToolTip(
            "What this pattern is shown as (results column, dialogs, printed labels). "
            "Pick the default or any alias from the list, or type your own.")
        self.label_edit.activated.connect(lambda _i: self._on_label_edited())
        self.label_edit.lineEdit().editingFinished.connect(self._on_label_edited)
        name_row.addWidget(self.label_edit, 1)
        self.label_reset_btn = QPushButton("Reset")
        self.label_reset_btn.setToolTip("Reset to the pattern's default display name")
        self.label_reset_btn.clicked.connect(self._on_label_reset)
        name_row.addWidget(self.label_reset_btn)
        details_layout.addLayout(name_row)

        # Aliases -- extra names this pattern is findable by (search), and the source
        # of the Display-name drop-down's choices. A settings-layer override (like
        # tier) so you can give ANY pattern -- including a read-only core one -- extra
        # names without editing its .lua; merged with the built-in AKA header.
        aka_row = QHBoxLayout()
        aka_row.addWidget(QLabel("Aliases:"))
        self.aka_edit = QLineEdit()
        self.aka_edit.setPlaceholderText("your own names, comma-separated (merged with any built-in)")
        self.aka_edit.setToolTip("Extra names to search this pattern by (and pick as its display label). Comma-separated; merged with the pattern's built-in aliases.")
        self.aka_edit.editingFinished.connect(self._on_aka_edited)
        aka_row.addWidget(self.aka_edit, 1)
        self.aka_reset_btn = QPushButton("Reset")
        self.aka_reset_btn.setToolTip("Clear the aliases you added (built-in ones remain)")
        self.aka_reset_btn.clicked.connect(self._on_aka_reset)
        aka_row.addWidget(self.aka_reset_btn)
        details_layout.addLayout(aka_row)

        # Editable tier -- a settings-layer override (like the label above) so a
        # user can reorder a pattern by its perceived value WITHOUT editing the
        # .lua. Lower tier = rarer, and the serial overlay cycle shows lowest
        # tier first, so this directly controls cycle placement. Setting it back
        # to the pattern's own tier (shown to the right) clears the override.
        tier_row = QHBoxLayout()
        tier_row.addWidget(QLabel("Tier:"))
        self.tier_edit = QSpinBox()
        self.tier_edit.setRange(1, 10)
        self.tier_edit.setToolTip("Custom tier (1 = rarest). Lower tiers sort first in the overlay cycle. Set it to the default to clear the override.")
        self.tier_edit.valueChanged.connect(self._on_tier_edited)
        tier_row.addWidget(self.tier_edit)
        self.tier_default_label = QLabel("")
        self.tier_default_label.setStyleSheet("color: #888;")
        tier_row.addWidget(self.tier_default_label)
        self.tier_reset_btn = QPushButton("Reset")
        self.tier_reset_btn.setToolTip("Reset to the pattern's default tier")
        self.tier_reset_btn.clicked.connect(self._on_tier_reset)
        tier_row.addWidget(self.tier_reset_btn)
        tier_row.addStretch(1)
        details_layout.addLayout(tier_row)

        # "Overlay can be shown flipped" -- a settings-layer override of the
        # pattern's Flippable flag (mirrors the tier override). When on, Serial
        # Lookup also shows this pattern's overlay rotated 180 (for flippers /
        # rotators, so newcomers can see what it looks like upside down).
        self.flippable_check = QCheckBox("Overlay can be shown flipped (180°)")
        self.flippable_check.setToolTip(
            "Show a rotated-180° copy of this pattern's overlay in Serial Lookup "
            "(useful for flippers/rotators). Overrides the pattern's own setting.")
        self.flippable_check.toggled.connect(self._on_flippable_toggled)
        details_layout.addWidget(self.flippable_check)

        # Threshold editor for height_ratio patterns (like GAS_PUMP)
        self.threshold_layout = QHBoxLayout()
        self.threshold_label = QLabel("Threshold:")
        self.threshold_layout.addWidget(self.threshold_label)
        self.threshold_edit = QLineEdit()
        self.threshold_edit.setPlaceholderText("e.g., 0.085")
        self.threshold_edit.setMaximumWidth(100)
        self.threshold_layout.addWidget(self.threshold_edit)
        self.threshold_save_btn = QPushButton("Save")
        self.threshold_save_btn.clicked.connect(self._save_threshold)
        self.threshold_layout.addWidget(self.threshold_save_btn)
        self.threshold_layout.addStretch()
        details_layout.addLayout(self.threshold_layout)

        # Initially hidden - shown only for height_ratio patterns
        self.threshold_label.hide()
        self.threshold_edit.hide()
        self.threshold_save_btn.hide()
        self._current_threshold_pattern = None

        # Lua script viewer - shown for patterns with Lua implementations
        self.lua_script_layout = QHBoxLayout()
        # Badge kept as an (empty) placeholder so the surrounding show/hide wiring
        # stays valid; the "[Lua]" text is gone since every pattern is Lua now.
        # Not in the layout (it's always empty; as a row item its spacing indented
        # the first button). Parented + zero-size so show()/hide() stay harmless.
        self.lua_script_label = QLabel("", details_group)
        self.lua_script_label.setFixedSize(0, 0)
        self.view_script_btn = QPushButton("View Script")
        self.view_script_btn.setToolTip("View the Lua source code (can be copied as a template)")
        self.view_script_btn.clicked.connect(self._view_lua_script)
        self.lua_script_layout.addWidget(self.view_script_btn)

        self.duplicate_pattern_btn = QPushButton("Duplicate...")
        self.duplicate_pattern_btn.setToolTip(
            "Make an editable copy of this pattern (works on read-only core "
            "patterns too — the copy becomes your own editable pattern)")
        self.duplicate_pattern_btn.clicked.connect(self._duplicate_current_pattern)
        self.lua_script_layout.addWidget(self.duplicate_pattern_btn)

        self.ask_ai_btn = QPushButton("Ask Claude…")
        self.ask_ai_btn.setToolTip(
            "Chat with AI about this pattern — what it does, how it compares to "
            "another pattern, or ask for a change to the script. Requires an API "
            "key (Settings → AI).")
        self.ask_ai_btn.clicked.connect(self._ask_claude_about_pattern)
        self.lua_script_layout.addWidget(self.ask_ai_btn)

        # Second actions row: library management. Five buttons in one row needed
        # ~575px and forced the details column (and the dialog) wide.
        self.lua_script_layout.addStretch()
        details_layout.addLayout(self.lua_script_layout)
        self.lua_manage_layout = QHBoxLayout()

        self.move_pattern_btn = QPushButton("Move to Library…")
        self.move_pattern_btn.setToolTip(
            "Move this user pattern into another library (never into core or a "
            "built-in library)")
        self.move_pattern_btn.clicked.connect(self._move_pattern_to_library)
        self.lua_manage_layout.addWidget(self.move_pattern_btn)

        self.delete_pattern_btn = QPushButton("Delete")
        self.delete_pattern_btn.setToolTip("Delete this user pattern")
        self.delete_pattern_btn.setStyleSheet("QPushButton { color: #d32f2f; }")
        self.delete_pattern_btn.clicked.connect(self._delete_user_pattern)
        self.lua_manage_layout.addWidget(self.delete_pattern_btn)

        # End the pattern-actions rows and let their buttons left-align.
        self.lua_manage_layout.addStretch()
        details_layout.addLayout(self.lua_manage_layout)

        # Second row: the serial test area on its own line, so the actions row
        # above can't clip when several buttons show, and the input has room to
        # display a full serial without resizing the window.
        self.test_row_layout = QHBoxLayout()
        self.generate_serial_btn = QPushButton("Generate Random")
        self.generate_serial_btn.setToolTip("Generate a random matching serial")
        self.generate_serial_btn.clicked.connect(self._generate_test_serial)
        self.generate_serial_btn.setEnabled(False)
        self.test_row_layout.addWidget(self.generate_serial_btn)

        self.test_serial_edit = QLineEdit()
        self.test_serial_edit.setPlaceholderText("Test serial (e.g., 12345678)")
        self.test_serial_edit.setMinimumWidth(180)
        self.test_serial_edit.textChanged.connect(self._on_test_serial_changed)
        self.test_row_layout.addWidget(self.test_serial_edit, 1)
        details_layout.addLayout(self.test_row_layout)

        # Initially hidden
        self.lua_script_label.hide()
        self.view_script_btn.hide()
        self.duplicate_pattern_btn.hide()
        self.ask_ai_btn.hide()
        self.move_pattern_btn.hide()
        self.delete_pattern_btn.hide()
        self.generate_serial_btn.hide()
        self.test_serial_edit.hide()
        self._current_lua_pattern = None
        self._current_lua_editable = False  # True if pattern is not from 'core'

        # Pattern preview section
        self.pattern_preview = DigitPreviewWidget()
        self.pattern_preview.setMinimumHeight(150)
        details_layout.addWidget(self.pattern_preview)

        self.match_message_label = QLabel("")
        self.match_message_label.setWordWrap(True)
        self.match_message_label.setStyleSheet("color: #666; font-style: italic;")
        details_layout.addWidget(self.match_message_label)

        right_layout.addWidget(details_group)

        # Actions section
        actions_group = QGroupBox("Actions")
        actions_layout = QVBoxLayout(actions_group)

        # Row 1: Library and Pattern creation
        row1 = QHBoxLayout()

        new_library_btn = QPushButton("New Library...")
        new_library_btn.setToolTip("Create a new pattern library folder")
        new_library_btn.clicked.connect(self._create_new_library)
        row1.addWidget(new_library_btn)

        new_pattern_btn = QPushButton("New Pattern...")
        new_pattern_btn.setToolTip(
            "Create a pattern — recipe, list of numbers, copy, AI, or Lua")
        new_pattern_btn.clicked.connect(self._add_custom_pattern)
        row1.addWidget(new_pattern_btn)

        actions_layout.addLayout(row1)

        # Row 2: Documentation and utilities
        row2 = QHBoxLayout()

        api_docs_btn = QPushButton("API Docs")
        api_docs_btn.setToolTip("View Lua pattern scripting documentation")
        api_docs_btn.clicked.connect(self._show_api_docs)
        row2.addWidget(api_docs_btn)

        open_folder_btn = QPushButton("Open Patterns Folder")
        open_folder_btn.setToolTip("Open the patterns directory in file explorer")
        open_folder_btn.clicked.connect(self._open_patterns_folder)
        row2.addWidget(open_folder_btn)

        actions_layout.addLayout(row2)

        right_layout.addWidget(actions_group)

        right_layout.addStretch()

        # Scrolls when short/narrow (150%, 1366x768) instead of overlapping or
        # forcing the dialog wide (its content alone needed ~1070px total).
        _details_scroll = scrollable(right_panel)
        # Content wraps/scales to fit now, so no sideways scrolling: the column is
        # never narrower than its content's minimum.
        _details_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # (~350px of content with every action button showing + the scrollbar;
        # measured with a pattern selected -- at build time the buttons are hidden.)
        _details_scroll.setMinimumWidth(380)
        splitter.addWidget(_details_scroll)

        # Set splitter sizes
        splitter.setSizes([400, 400])

        layout.addWidget(splitter, 1)

        # Buttons
        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(self._save_and_close)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _restore_column_widths(self):
        """Restore saved column widths and order from settings."""
        header = self.pattern_tree.header()

        # Restore column order
        order = self.settings.get_custom_value('pattern_manager_column_order', None)
        if order and len(order) == 6:
            for visual_idx, logical_idx in enumerate(order):
                current_visual = header.visualIndex(logical_idx)
                if current_visual != visual_idx:
                    header.moveSection(current_visual, visual_idx)

        # Restore column widths
        widths = self.settings.get_custom_value('pattern_manager_columns_v3', None)
        if widths and len(widths) >= 4:
            self.pattern_tree.setColumnWidth(1, widths[1])  # Tier
            self.pattern_tree.setColumnWidth(2, widths[2])  # Enabled
            self.pattern_tree.setColumnWidth(3, widths[3])  # Color
            # Column 0 (Pattern) stretches to fill; Catalog/Price use defaults
            self.pattern_tree.setColumnWidth(4, 80)   # Catalog
            self.pattern_tree.setColumnWidth(5, 75)   # Price
        else:
            # Default widths (col 0 Pattern stretches, so no explicit width)
            self.pattern_tree.setColumnWidth(1, 40)   # Tier
            self.pattern_tree.setColumnWidth(2, 55)   # Enabled
            self.pattern_tree.setColumnWidth(3, 45)   # Color
            self.pattern_tree.setColumnWidth(4, 80)   # Catalog
            self.pattern_tree.setColumnWidth(5, 75)   # Price

    def _save_column_widths(self):
        """Save column widths and order to settings."""
        header = self.pattern_tree.header()

        # Save widths
        widths = [
            self.pattern_tree.columnWidth(0),
            self.pattern_tree.columnWidth(1),
            self.pattern_tree.columnWidth(2),
            self.pattern_tree.columnWidth(3),
        ]
        self.settings.set_custom_value('pattern_manager_columns_v3', widths)

        # Save column order (logical indices in visual order)
        order = [header.logicalIndex(i) for i in range(header.count())]
        self.settings.set_custom_value('pattern_manager_column_order', order)

    def _restore_window_geometry(self):
        """Restore saved window size and position."""
        geometry = self.settings.get_custom_value('pattern_manager_geometry', None)
        if geometry and len(geometry) == 4:
            x, y, w, h = geometry
            self.setGeometry(x, y, w, h)
        else:
            # Default size - wide enough to show all columns
            self.resize(1100, 700)

    def showEvent(self, event):
        # The default 1100x700 (or a size saved on a bigger screen) can put the
        # OK/Cancel row under the taskbar at 150% or on 1366x768.
        super().showEvent(event)
        if not getattr(self, '_fitted', False):
            self._fitted = True
            restored = bool(self.settings.get_custom_value('pattern_manager_geometry', None))
            fit_to_screen(self, center=not restored)

    def _save_window_geometry(self):
        """Save window size and position to settings."""
        geo = self.geometry()
        self.settings.set_custom_value('pattern_manager_geometry', [geo.x(), geo.y(), geo.width(), geo.height()])

    def _price_cell(self, name: str):
        """(cell_text, tooltip) for the Pattern tree Price column. The cell shows
        the circulated value as $N (dash if unknown); the tooltip carries the
        full free-text price range and any uncirculated value. CSV overrides
        apply via the engine, matching the results table."""
        try:
            circ, unc = self.engine.resolve_price_number(name)
        except Exception:
            circ, unc = (None, None)
        try:
            display = self.engine.resolve_price(name)
        except Exception:
            display = ""
        if circ is None:
            text = "-"
        else:
            text = f"${int(circ)}" if float(circ).is_integer() else f"${circ}"
        tip = []
        if display:
            tip.append(f"Price: {display}")
        if unc is not None:
            u = int(unc) if float(unc).is_integer() else unc
            tip.append(f"Uncirculated: ${u}")
        return text, "\n".join(tip)

    def _make_friendly_name(self, name: str) -> str:
        """Convert pattern name to friendly display name.

        Examples:
            LOW_RUN_6M -> Low Run 6M
            RADAR -> Radar
            DOUBLE_YEAR -> Double Year
        """
        joiners = {'OF', 'IN', 'OR', 'AND', 'FOR', 'THE', 'A', 'TO', 'ON', 'AT', 'BY'}
        words = name.replace('_', ' ').split()
        friendly_words = []
        for i, word in enumerate(words):
            # Lowercase joiner words mid-name (of/in/or/and), not the first word
            if i > 0 and word.upper() in joiners:
                friendly_words.append(word.lower())
            # Keep short alphanumeric tokens (like "6M", "3D") uppercase
            elif len(word) <= 3 and any(c.isdigit() for c in word):
                friendly_words.append(word.upper())
            else:
                friendly_words.append(word.capitalize())
        return ' '.join(friendly_words)

    def _load_patterns(self):
        """Load patterns into the tree, grouped by library."""
        self.pattern_tree.clear()
        self._update_collision_banner()

        # Temporarily disable sorting while loading
        self.pattern_tree.setSortingEnabled(False)

        # Get Lua pattern info (includes file paths for library detection)
        lua_pattern_info = self.engine.lua_patterns

        # Group patterns by library - Lua patterns are the only source
        libraries = {}  # library_name -> [(name, defn, lua_info), ...]

        # Add all Lua patterns
        for name, lua_info in lua_pattern_info.items():

            # Extract library from file path
            library = 'user'  # Default for Lua patterns without recognized path
            if lua_info.file_path:
                path_parts = Path(lua_info.file_path).parts
                if 'patterns' in path_parts:
                    patterns_idx = path_parts.index('patterns')
                    if patterns_idx + 1 < len(path_parts):
                        library = path_parts[patterns_idx + 1]

            # Build defn from Lua info. 'aka' = the EFFECTIVE alias set (built-in
            # header + user-added), so the filter search, "Also known as:" line and
            # the Display-name drop-down all see aliases without a reload.
            defn = {
                'description': lua_info.description,
                'tier': lua_info.tier,
                'examples': lua_info.examples,
                'odds': lua_info.odds,
                'price_range': lua_info.price,
                'aka': (self.engine._effective_aka(name, lua_info)
                        if hasattr(self.engine, '_effective_aka')
                        else list(getattr(lua_info, 'aka', []))),
            }

            if library not in libraries:
                libraries[library] = []
            libraries[library].append((name, defn, lua_info))

        # Library colors for visual distinction
        lib_colors = {
            'core': QColor("#607D8B"),   # Blue-gray
            'user': QColor("#4CAF50"),   # Green
        }

        # Show the user's own libraries even while empty, so one just made with
        # New Library… is visible (the flat 'user' folder only when it has some).
        try:
            for lib in self.engine.movable_pattern_libraries():
                if lib != 'user':
                    libraries.setdefault(lib, [])
        except Exception:
            pass

        # Sort libraries: core first, then alphabetically
        sorted_libs = sorted(libraries.keys(), key=lambda x: (x != 'core', x))

        for library in sorted_libs:
            patterns = libraries[library]
            lib_enabled = self.settings.get_library_enabled(library, default=True)

            # Create library header item (checkable)
            lib_item = QTreeWidgetItem()
            lib_item.setText(0, f"{library} ({len(patterns)} patterns)")
            lib_item.setData(0, Qt.UserRole, {'is_library': True, 'library': library})
            lib_item.setFlags(lib_item.flags() | Qt.ItemIsUserCheckable)
            lib_item.setCheckState(0, Qt.Checked if lib_enabled else Qt.Unchecked)

            # Style the library header
            font = lib_item.font(0)
            font.setBold(True)
            lib_item.setFont(0, font)
            if library in lib_colors:
                lib_item.setForeground(0, lib_colors[library])

            # Library color indicator (double-click to change)
            lib_color = self.settings.get_library_color(library)
            if lib_color:
                lib_item.setText(3, "●")
                lib_item.setForeground(3, QColor(lib_color))
            else:
                lib_item.setText(3, "○")
                lib_item.setForeground(3, QColor("#888888"))

            # Add patterns under this library
            for name, defn, lua_info in sorted(patterns, key=lambda x: x[0]):
                pattern_item = QTreeWidgetItem(lib_item)

                has_lua = lua_info is not None
                # Effective tier = user override (if any) over the .lua tier, so
                # the column + sort match the overlay cycle order.
                tier = self.settings.get_pattern_tier(name) or defn.get('tier', 10)

                # Label priority: user override -> Lua DisplayName -> auto-friendly.
                override = self.settings.get_pattern_label(name)
                if override:
                    friendly_name = override
                elif has_lua and lua_info.display_name:
                    friendly_name = lua_info.display_name
                else:
                    # Auto-generate: LOW_RUN_6M -> Low Run 6M
                    friendly_name = self._make_friendly_name(name)

                # Every pattern is Lua now, so a "[Lua]" tag conveys nothing --
                # show the plain name.
                pattern_item.setText(0, friendly_name)
                # Disambiguate rows that now share a display name (a user can set
                # one to an alias): the internal name + SKU is the stable identity.
                sku = defn.get('catalog', '')
                pattern_item.setToolTip(0, f"{name}  ({sku})" if sku else name)

                # Tier column (for sorting)
                pattern_item.setText(1, str(tier))
                pattern_item.setData(1, Qt.UserRole, tier)  # Store as int for proper sorting

                # Checkbox for enabled
                enabled = lua_info.enabled
                pattern_item.setCheckState(2, Qt.Checked if enabled else Qt.Unchecked)
                pattern_item.setData(0, Qt.UserRole, {'name': name, 'defn': defn, 'has_lua': has_lua, 'library': library})

                # Color indicator (double-click to change)
                color = self.settings.get_pattern_color(name)
                if color:
                    pattern_item.setText(3, "●")
                    pattern_item.setForeground(3, QColor(color))
                else:
                    pattern_item.setText(3, "○")
                    pattern_item.setForeground(3, QColor("#888888"))

                # Catalog SKU (double-click to edit): shipped header value,
                # overridden by a per-user setting when one exists.
                catalog = self.engine.resolve_pattern_catalog(name)
                pattern_item.setText(4, catalog if catalog else "-")
                pattern_item.setToolTip(4, "Double-click to edit the catalog number")

                # Price column: circulated value ($N); full range + uncirculated
                # in the tooltip. Override-aware (same source as the results table).
                price_text, price_tip = self._price_cell(name)
                pattern_item.setText(5, price_text)
                if price_tip:
                    pattern_item.setToolTip(5, price_tip)

                # Purple tint for Lua patterns
                if has_lua:
                    pattern_item.setForeground(0, QColor("#9C27B0"))

            self.pattern_tree.addTopLevelItem(lib_item)

        self.pattern_tree.expandAll()
        self.pattern_tree.setSortingEnabled(True)

    def _filter_patterns(self):
        """Filter patterns based on search text."""
        filter_text = self.filter_edit.text().lower()
        show_disabled = self.show_disabled_check.isChecked()

        for i in range(self.pattern_tree.topLevelItemCount()):
            lib_item = self.pattern_tree.topLevelItem(i)
            lib_data = lib_item.data(0, Qt.UserRole)
            library = lib_data.get('library', '').lower() if lib_data else ''
            visible_children = 0

            for j in range(lib_item.childCount()):
                pattern_item = lib_item.child(j)
                data = pattern_item.data(0, Qt.UserRole)
                name = data['name'].lower()
                desc = data['defn'].get('description', '').lower()
                enabled = pattern_item.checkState(2) == Qt.Checked  # Column 2 = Enabled

                # Filter by text. Search the DISPLAYED label too (what the user
                # actually sees, e.g. "Seal Shift"), and treat "_" and " " as
                # interchangeable so a multi-word search finds "SEAL_SHIFT" -- Ed
                # review (plain-name search missed every multi-word pattern).
                label = pattern_item.text(0).lower()
                # Aliases (AKA header) are searchable too, so "3OAK" or "trips"
                # finds THREE_OF_A_KIND. Presentation only -- not an identity key.
                aka = " ".join(data['defn'].get('aka', [])).lower()
                haystack = " ".join((name, name.replace("_", " "), label, desc,
                                     library, aka))
                needle = filter_text.replace("_", " ")
                text_match = not needle or needle in haystack

                # Filter by enabled state
                enabled_match = show_disabled or enabled

                visible = text_match and enabled_match
                pattern_item.setHidden(not visible)

                if visible:
                    visible_children += 1

            lib_item.setHidden(visible_children == 0)

    def _on_item_changed(self, item, column):
        """Handle item check state change."""
        data = item.data(0, Qt.UserRole)
        if not data:
            return

        # Handle library checkbox (column 0 for library headers)
        if data.get('is_library') and column == 0:
            lib_name = data['library']
            enabled = item.checkState(0) == Qt.Checked
            self.settings.set_library_enabled(lib_name, enabled)
            # Update all patterns in this library
            self._update_library_patterns(item, enabled)
            return

        # Handle pattern checkbox (column 2)
        if column != 2:
            return

        if data.get('is_library'):
            return

        name = data['name']
        enabled = item.checkState(2) == Qt.Checked
        self.engine.set_pattern_enabled(name, enabled)

    def _update_library_patterns(self, lib_item, enabled: bool):
        """Enable or disable all patterns under a library item.

        Persists an EXPLICIT enabled state per pattern (same as the individual
        checkboxes and the global Enable/Disable All buttons). We must NOT just
        clear the per-pattern override and rely on "inherit from library": a
        cleared pattern's default is `library_enabled AND (name in shipped
        whitelist)`, and user patterns aren't in that whitelist -- so enabling a
        user library would silently revert to unchecked on reload.
        """
        self.pattern_tree.blockSignals(True)
        for i in range(lib_item.childCount()):
            pattern_item = lib_item.child(i)
            pattern_item.setCheckState(2, Qt.Checked if enabled else Qt.Unchecked)
            data = pattern_item.data(0, Qt.UserRole)
            if data and 'name' in data:
                self.engine.set_pattern_enabled(data['name'], enabled)
        self.pattern_tree.blockSignals(False)

    def _select_pattern_by_name(self, pattern_name: str):
        """Find and select a pattern in the tree by name."""
        if not pattern_name:
            return

        # Iterate through all library items
        for i in range(self.pattern_tree.topLevelItemCount()):
            lib_item = self.pattern_tree.topLevelItem(i)
            # Iterate through patterns in this library
            for j in range(lib_item.childCount()):
                pattern_item = lib_item.child(j)
                data = pattern_item.data(0, Qt.UserRole)
                if data and data.get('name') == pattern_name:
                    # Found it - expand parent and select
                    lib_item.setExpanded(True)
                    self.pattern_tree.setCurrentItem(pattern_item)
                    return

    def _on_item_double_click(self, item, column):
        """Handle double-click on color or catalog column."""
        data = item.data(0, Qt.UserRole)
        if not data:
            return

        # Handle library row
        if data.get('is_library'):
            if column == 3:
                # Library color column - show color picker
                lib_name = data['library']
                current_color = self.settings.get_library_color(lib_name)
                initial = QColor(current_color) if current_color else QColor("#2e7d32")
                result, color = ColorPickerDialog.getColor(initial, self, f"Choose color for {lib_name} library")

                if result == ColorPickerDialog.COLOR_SELECTED and color.isValid():
                    hex_color = color.name()
                    self.settings.set_library_color(lib_name, hex_color)
                    item.setText(3, "●")
                    item.setForeground(3, color)
                elif result == ColorPickerDialog.COLOR_CLEARED:
                    self._clear_library_color(item, lib_name)
            return

        name = data['name']

        if column == 3:
            # Pattern color column - show color picker
            current_color = self.settings.get_pattern_color(name)
            initial = QColor(current_color) if current_color else QColor("#2e7d32")
            result, color = ColorPickerDialog.getColor(initial, self, f"Choose color for {name}")

            if result == ColorPickerDialog.COLOR_SELECTED and color.isValid():
                hex_color = color.name()
                self.settings.set_pattern_color(name, hex_color)
                item.setText(3, "●")
                item.setForeground(3, color)
            elif result == ColorPickerDialog.COLOR_CLEARED:
                self._clear_pattern_color(item, name)

        elif column == 4:
            # Catalog SKU column (double-click to edit). For an editable pattern
            # (user / add-on library) this rewrites the real Catalog: header in the
            # .lua file -- the canonical SKU that travels in bundles / to dd-web.
            # For a read-only built-in pattern it stores a per-user override only.
            current_catalog = self.engine.resolve_pattern_catalog(name)
            editable = self.engine.is_pattern_editable(name)
            prompt = ("Catalog number (e.g., U-003). Changes the number stored in\n"
                      "this pattern's file. Leave blank to remove it."
                      if editable else
                      "Catalog number (e.g., C-004). Blank clears your override and\n"
                      "restores the pattern's shipped number:")
            catalog, ok = QInputDialog.getText(
                self, f"Catalog for {name}", prompt, text=current_catalog)
            if not ok:
                return
            new_sku = catalog.strip()
            if editable:
                okr, msg = self.engine.set_pattern_catalog_header(name, new_sku)
                if okr:
                    self._patterns_modified = True
                    self._load_patterns()   # engine reloaded; refresh the whole tree
                else:
                    QMessageBox.warning(self, "Catalog", msg)
            else:
                # Per-user override; blank removes it so the shipped SKU shows again.
                self.settings.set_pattern_catalog(name, new_sku)
                item.setText(4, self.engine.resolve_pattern_catalog(name) or "-")

    def _on_context_menu(self, pos):
        """Show context menu for clearing colors."""
        item = self.pattern_tree.itemAt(pos)
        if not item:
            return

        data = item.data(0, Qt.UserRole)
        if not data:
            return

        menu = QMenu(self)

        if data.get('is_library'):
            # Library row
            lib_name = data['library']
            if self.settings.get_library_color(lib_name):
                clear_action = menu.addAction("Clear Library Color")
                clear_action.triggered.connect(lambda: self._clear_library_color(item, lib_name))
        else:
            # Pattern row
            name = data['name']
            # Duplicate: works for any Lua pattern (incl. read-only core patterns —
            # the copy becomes an editable user pattern), reusing the same flow as
            # the script dialog's "Create Copy...".
            lua_info = None
            if HAS_V3_ENGINE and hasattr(self.engine, 'lua_patterns'):
                lua_info = self.engine.lua_patterns.get(name)
            if lua_info is not None:
                dup_action = menu.addAction("Duplicate Pattern...")
                dup_action.triggered.connect(lambda: self._create_pattern_copy(lua_info))
            if self.settings.get_pattern_color(name):
                clear_action = menu.addAction("Clear Pattern Color")
                clear_action.triggered.connect(lambda: self._clear_pattern_color(item, name))

        if menu.actions():
            menu.exec(self.pattern_tree.viewport().mapToGlobal(pos))

    def _clear_library_color(self, item, lib_name):
        """Clear the color for a library."""
        self.settings.set_library_color(lib_name, '')
        item.setText(3, "○")
        item.setForeground(3, QColor("#888888"))

    def _clear_pattern_color(self, item, name):
        """Clear the color for a pattern."""
        self.settings.set_pattern_color(name, '')
        item.setText(3, "○")
        item.setForeground(3, QColor("#888888"))

    def _on_selection_changed(self):
        """Handle selection change to show details."""
        items = self.pattern_tree.selectedItems()
        if not items:
            return

        data = items[0].data(0, Qt.UserRole)
        if not data or data.get('is_library'):
            return

        name = data['name']
        defn = data['defn']
        has_lua = data.get('has_lua', False)

        # Check if there's a Lua implementation with more details
        lua_info = None
        if has_lua and HAS_V3_ENGINE and hasattr(self.engine, 'lua_patterns'):
            lua_info = self.engine.lua_patterns.get(name)

        # Default label (Lua DisplayName or auto-friendly) and effective label
        # (user override wins). The header + edit field show the effective label.
        default_label = (lua_info.display_name if (lua_info and lua_info.display_name)
                         else self._make_friendly_name(name))
        override = self.settings.get_pattern_label(name)
        effective_label = override or default_label
        self._selected_pattern_name = name
        self._selected_pattern_default_label = default_label
        self._selected_has_lua = has_lua
        self.pattern_name_label.setText(effective_label)
        self.label_reset_btn.setEnabled(bool(override))

        # Use Lua description if available and better
        if lua_info and lua_info.description:
            self.pattern_desc_label.setText(lua_info.description)
        else:
            self.pattern_desc_label.setText(defn.get('description', 'No description'))

        # Aliases: "Also known as:" shows the EFFECTIVE set (built-in + user-added),
        # which is what get_pattern_info put in defn['aka']. The edit field below
        # shows only the user's own additions (a settings override).
        aka = list(defn.get('aka', []) or [])
        self.pattern_aka_label.setText("Also known as: " + ", ".join(aka))
        self.pattern_aka_label.setVisible(bool(aka))
        self._populate_name_combo(aka, default_label, effective_label)
        user_aka = self.settings.get_pattern_aka(name)
        self.aka_edit.blockSignals(True)
        self.aka_edit.setText(", ".join(user_aka))
        self.aka_edit.blockSignals(False)
        self.aka_reset_btn.setEnabled(bool(user_aka))

        # Tier: show the effective value (override wins), with the pattern's own
        # tier noted alongside. Editing to the default clears the override.
        default_tier = int(lua_info.tier) if lua_info is not None else int(defn.get('tier', 10) or 10)
        tier_override = self.settings.get_pattern_tier(name)
        effective_tier = int(tier_override) if tier_override else default_tier
        self._selected_pattern_default_tier = default_tier
        self.tier_edit.blockSignals(True)
        self.tier_edit.setValue(effective_tier)
        self.tier_edit.blockSignals(False)
        self.tier_default_label.setText(f"(default {default_tier})")
        self.tier_reset_btn.setEnabled(bool(tier_override))

        # Flippable: show the effective value (user override wins over the .lua
        # Flippable header). Remember the header default so a toggle back to it
        # clears the override.
        default_flip = bool(getattr(lua_info, 'flippable', False)) if lua_info is not None else False
        flip_override = self.settings.get_pattern_flippable(name)
        effective_flip = bool(flip_override) if flip_override is not None else default_flip
        self._selected_pattern_default_flippable = default_flip
        self.flippable_check.blockSignals(True)
        self.flippable_check.setChecked(effective_flip)
        self.flippable_check.blockSignals(False)

        # Use Lua examples if available
        examples = defn.get('examples', [])
        if lua_info and lua_info.examples:
            examples = lua_info.examples
        if examples:
            self.pattern_examples_label.setText(f"Examples: {', '.join(examples)}")
        else:
            self.pattern_examples_label.setText("Examples: (none)")

        # Use Lua odds if available
        odds = defn.get('odds', '')
        if lua_info and lua_info.odds:
            odds = lua_info.odds
        if odds:
            self.pattern_odds_label.setText(f"Odds: {odds}")
        else:
            self.pattern_odds_label.setText("Odds: (not calculated)")

        # Price: override-aware (CSV wins over the Lua header), matching the
        # results table and the tree Price column. Falls back to the header.
        try:
            price = self.engine.resolve_price(name)
        except Exception:
            price = ""
        if not price:
            price = (lua_info.price if lua_info else "") or defn.get('price_range', '')
        try:
            _circ, unc = self.engine.resolve_price_number(name)
        except Exception:
            unc = None
        if price and unc is not None:
            u = int(unc) if float(unc).is_integer() else unc
            self.pattern_price_label.setText(f"Price: {price}  (unc. ${u})")
        elif price:
            self.pattern_price_label.setText(f"Price: {price}")
        else:
            self.pattern_price_label.setText("Price: -")

        # Show threshold editor for height_ratio patterns
        rules = defn.get('rules', {})
        height_ratio_rule = None
        for rule_type in ['baseline_variance_min', 'baseline_variance_max']:
            if rule_type in rules:
                height_ratio_rule = (rule_type, rules[rule_type])
                break

        if height_ratio_rule:
            self._current_threshold_pattern = name
            rule_type, value = height_ratio_rule
            # Check for user override in SettingsManager first
            override = self.settings.get_pattern_override(name, rule_type)
            if override is not None:
                value = override
            self.threshold_label.setText(f"Threshold ({rule_type}):")
            self.threshold_edit.setText(str(value))
            self.threshold_label.show()
            self.threshold_edit.show()
            self.threshold_save_btn.show()
        else:
            self._current_threshold_pattern = None
            self.threshold_label.hide()
            self.threshold_edit.hide()
            self.threshold_save_btn.hide()

        # Show/hide Lua script viewer/editor
        if has_lua and lua_info:
            self._current_lua_pattern = name
            # Check if editable (not from core library)
            library = data.get('library', 'core')
            self._current_lua_editable = library != 'core'
            # Movable = user-side (not core or any shipped library).
            _shipped = getattr(self.engine, 'SHIPPED_LIBRARIES',
                               frozenset({'core', 'Nicks', 'Essentials'}))
            self._current_lua_movable = library not in _shipped

            self.lua_script_label.show()
            self.view_script_btn.show()
            self.duplicate_pattern_btn.show()  # works on core + user patterns
            # "Ask Claude…" only when an AI provider is configured.
            try:
                from dollar_detective.ai_pattern_chat import is_configured
                from dollar_detective.settings_manager import get_settings
                self.ask_ai_btn.setVisible(is_configured(get_settings()))
            except Exception:
                self.ask_ai_btn.hide()
            self.generate_serial_btn.show()
            self.generate_serial_btn.setEnabled(True)
            self.test_serial_edit.show()
            self.test_serial_edit.clear()

            # Update button text based on editability
            if self._current_lua_editable:
                self.view_script_btn.setText("Edit Script")
                self.view_script_btn.setToolTip("Edit this Lua pattern script")
                self.delete_pattern_btn.show()
            else:
                self.view_script_btn.setText("View Script")
                self.view_script_btn.setToolTip("View the Lua source code (core patterns are read-only)")
                self.delete_pattern_btn.hide()
            self.move_pattern_btn.setVisible(self._current_lua_movable)
        else:
            self._current_lua_pattern = None
            self._current_lua_editable = False
            self._current_lua_movable = False
            self.lua_script_label.hide()
            self.view_script_btn.hide()
            self.duplicate_pattern_btn.hide()
            self.ask_ai_btn.hide()
            self.move_pattern_btn.hide()
            self.delete_pattern_btn.hide()
            self.generate_serial_btn.hide()
            self.test_serial_edit.hide()

        # Update pattern preview
        self._update_pattern_preview(name, lua_info)

    def _populate_name_combo(self, aka, default_label, effective_label):
        """Fill the Display-name combo's drop-down with the pattern's default name
        plus every alias (built-in + user-added), de-duped, and show the current
        effective name. Picking from the list or typing is handled by
        _on_label_edited, which stores the chosen STRING as the override."""
        combo = self.label_edit
        combo.blockSignals(True)
        combo.clear()
        seen, items = set(), []
        for it in [default_label] + list(aka or []):
            key = (it or "").strip().lower()
            if it and key not in seen:
                seen.add(key)
                items.append(it)
        combo.addItems(items)
        combo.setCurrentText(effective_label or default_label)
        combo.blockSignals(False)

    def _on_aka_edited(self):
        """Persist the user-added aliases for the selected pattern and refresh the
        effective-alias displays (so search / dropdown / 'Also known as' update)."""
        name = getattr(self, '_selected_pattern_name', None)
        if not name:
            return
        aliases = [a.strip() for a in self.aka_edit.text().split(',') if a.strip()]
        self.settings.set_pattern_aka(name, aliases)
        self.settings.save()
        self.aka_reset_btn.setEnabled(bool(self.settings.get_pattern_aka(name)))
        self._refresh_effective_aka(name)

    def _on_aka_reset(self):
        """Clear the user-added aliases for the selected pattern (built-in remain)."""
        name = getattr(self, '_selected_pattern_name', None)
        if not name:
            return
        self.settings.set_pattern_aka(name, [])
        self.settings.save()
        self.aka_edit.blockSignals(True)
        self.aka_edit.clear()
        self.aka_edit.blockSignals(False)
        self.aka_reset_btn.setEnabled(False)
        self._refresh_effective_aka(name)

    def _refresh_effective_aka(self, name):
        """Recompute effective aliases for a pattern after a user edit and update
        the 'Also known as' line, the alias dropdown, and the cached tree defn (so
        the filter searches the new aliases immediately)."""
        info = self.engine.get_pattern_info(name) if HAS_V3_ENGINE else None
        aka = list((info or {}).get('aka', []) or [])
        self.pattern_aka_label.setText("Also known as: " + ", ".join(aka))
        self.pattern_aka_label.setVisible(bool(aka))
        default_label = getattr(self, '_selected_pattern_default_label', '')
        override = self.settings.get_pattern_label(name)
        self._populate_name_combo(aka, default_label, override or default_label)
        # Keep the selected tree row's cached defn in sync so _filter_patterns
        # (which reads data['defn']['aka']) finds the new aliases without a reload.
        item = self.pattern_tree.currentItem() if hasattr(self, 'pattern_tree') else None
        if item is not None:
            data = item.data(0, Qt.UserRole)
            if data and 'defn' in data:
                data['defn']['aka'] = aka
                item.setData(0, Qt.UserRole, data)

    def _on_label_edited(self):
        """Persist the edited display-label override for the selected pattern."""
        name = getattr(self, '_selected_pattern_name', None)
        if not name:
            return
        default_label = getattr(self, '_selected_pattern_default_label', '')
        text = self.label_edit.currentText().strip()
        # Store an override only when it differs from the default; else clear it.
        self.settings.set_pattern_label(name, text if (text and text != default_label) else "")
        self.settings.save()
        effective = text or default_label
        self.pattern_name_label.setText(effective)
        self.label_reset_btn.setEnabled(bool(self.settings.get_pattern_label(name)))
        self._refresh_selected_tree_label(effective)

    def _on_label_reset(self):
        """Clear the selected pattern's label override (back to default)."""
        name = getattr(self, '_selected_pattern_name', None)
        if not name:
            return
        self.settings.set_pattern_label(name, "")
        self.settings.save()
        default_label = getattr(self, '_selected_pattern_default_label', '')
        self.label_edit.blockSignals(True)
        self.label_edit.setCurrentText(default_label)
        self.label_edit.blockSignals(False)
        self.pattern_name_label.setText(default_label)
        self.label_reset_btn.setEnabled(False)
        self._refresh_selected_tree_label(default_label)

    def _refresh_selected_tree_label(self, effective_label):
        """Update the current tree row to show the (possibly overridden) label."""
        item = self.pattern_tree.currentItem() if hasattr(self, 'pattern_tree') else None
        if item is not None:
            item.setText(0, effective_label)

    def _on_tier_edited(self, value):
        """Persist the edited tier override for the selected pattern.

        Stored only when it differs from the pattern's own tier; setting it
        back to the default clears the override (mirrors the label field)."""
        name = getattr(self, '_selected_pattern_name', None)
        if not name:
            return
        default_tier = getattr(self, '_selected_pattern_default_tier', 10)
        self.settings.set_pattern_tier(name, value if value != default_tier else None)
        self.settings.save()
        self.tier_reset_btn.setEnabled(bool(self.settings.get_pattern_tier(name)))
        self._refresh_selected_tree_tier(value)

    def _on_flippable_toggled(self, checked):
        """Persist the Flippable override for the selected pattern. Stored only
        when it differs from the pattern's own Flippable header; toggling back to
        the default clears the override (mirrors the tier field). Read live by the
        engine, so Serial Lookup picks it up immediately -- no reload needed."""
        name = getattr(self, '_selected_pattern_name', None)
        if not name:
            return
        default_flip = getattr(self, '_selected_pattern_default_flippable', False)
        self.settings.set_pattern_flippable(name, checked if checked != default_flip else None)
        self.settings.save()

    def _on_tier_reset(self):
        """Clear the selected pattern's tier override (back to its .lua tier)."""
        name = getattr(self, '_selected_pattern_name', None)
        if not name:
            return
        self.settings.set_pattern_tier(name, None)
        self.settings.save()
        default_tier = getattr(self, '_selected_pattern_default_tier', 10)
        self.tier_edit.blockSignals(True)
        self.tier_edit.setValue(default_tier)
        self.tier_edit.blockSignals(False)
        self.tier_reset_btn.setEnabled(False)
        self._refresh_selected_tree_tier(default_tier)

    def _refresh_selected_tree_tier(self, tier):
        """Update the current tree row's Tier column (and its sort key)."""
        item = self.pattern_tree.currentItem() if hasattr(self, 'pattern_tree') else None
        if item is not None:
            item.setText(1, str(tier))
            item.setData(1, Qt.UserRole, tier)

    def _update_pattern_preview(self, name: str, lua_info):
        """Update the pattern preview widget for the selected pattern."""
        print(f"[DEBUG] _update_pattern_preview called for: {name}")

        # Reset preview
        self.pattern_preview.set_serial("--------")
        self.pattern_preview.set_highlights([], [])
        self.pattern_preview.set_group_boxes([])
        self.match_message_label.setText("")

        # Patterns that can't generate test serials
        skip_patterns = {'GAS_PUMP', 'STAR', 'LOW_RUN_6M', 'LOW_RUN_12M', 'LOW_RUNS', 'KNOWN_SERIALS'}

        # Enable/disable button based on whether pattern can generate serials
        can_generate = name not in skip_patterns
        self.generate_serial_btn.setEnabled(can_generate)
        if not can_generate:
            self.generate_serial_btn.setToolTip(
                "This pattern is about the note itself (plate, seal, or serial range), "
                "not a digit shape, so there's no example serial to generate.")
        else:
            self.generate_serial_btn.setToolTip("Generate a random matching serial")

        # Show first example if available
        examples = lua_info.examples if lua_info else []
        if examples and examples[0]:
            ex = examples[0]
            serial = f"A{ex}B" if len(ex) == 8 and ex.isdigit() else ex
            self.pattern_preview.set_serial(serial)

            # Temporarily enable pattern if disabled (for preview purposes)
            was_enabled = True
            if lua_info and name in self.engine.lua_patterns:
                was_enabled = self.engine.lua_patterns[name].enabled
                if not was_enabled:
                    self.engine.lua_patterns[name].enabled = True

            try:
                viz = self.engine.get_digit_highlights(serial, [name])
                highlights = self._flatten_highlights(viz.get('highlights', []))
                self.pattern_preview.set_highlights(highlights, viz.get('connectors', []))
                self.pattern_preview.set_group_boxes(viz.get('group_boxes', []))
            finally:
                # Restore original enabled state
                if not was_enabled and name in self.engine.lua_patterns:
                    self.engine.lua_patterns[name].enabled = False

            self.match_message_label.setText(f"Example: {serial}")

    def _flatten_highlights(self, position_highlights: list) -> list:
        """Convert per-position highlight format to simple format.

        The engine returns: [{'position': 0, 'digit': '1', 'highlights': [{'color': 'orange'}]}, ...]
        The widget expects: [{'positions': [0], 'color': 'orange'}, ...]
        """
        result = []
        for ph in position_highlights:
            pos = ph.get('position')
            for h in ph.get('highlights', []):
                result.append({
                    'positions': [pos],
                    'color': h.get('color', 'gray'),
                    # Preserve the render style ('x'/'boxed_x'/'box'). Without this
                    # the Pattern Manager preview dropped style and drew an excluded
                    # digit as a muted box, while Serial Lookup (raw highlights) drew
                    # the intended X -- the two views disagreed. Keep them in sync.
                    'style': h.get('style', ''),
                    'label': h.get('label', '')
                })
        return result

    def _on_test_serial_changed(self, text: str):
        """Handle manual serial input for testing against the selected pattern."""
        # Get selected pattern
        items = self.pattern_tree.selectedItems()
        if not items:
            return
        data = items[0].data(0, Qt.UserRole)
        if not data or data.get('is_library'):
            return
        name = data['name']

        # Clean up input - extract just digits
        digits = ''.join(c for c in text if c.isdigit())

        if not digits:
            # Empty input - show default example
            lua_info = self.engine.lua_patterns.get(name)
            self._update_pattern_preview(name, lua_info)
            return

        # Pad or truncate to 8 digits
        if len(digits) < 8:
            digits = digits.ljust(8, '-')
        else:
            digits = digits[:8]

        # Build full serial
        serial = f"A{digits}B"
        self.pattern_preview.set_serial(serial)

        # Check if it matches the pattern
        if '-' not in digits:
            # Temporarily enable the pattern so a DISABLED pattern still reports
            # its match/overlay here -- classify_simple skips disabled patterns,
            # matching how the example preview and Generate Random already work.
            was_enabled = True
            if name in self.engine.lua_patterns:
                was_enabled = self.engine.lua_patterns[name].enabled
                if not was_enabled:
                    self.engine.lua_patterns[name].enabled = True
            try:
                matches = self.engine.classify_simple(serial)
            finally:
                if not was_enabled and name in self.engine.lua_patterns:
                    self.engine.lua_patterns[name].enabled = False
            if name in matches:
                # It matches! Show highlights
                viz = self.engine.get_digit_highlights(serial, [name])
                highlights = self._flatten_highlights(viz.get('highlights', []))
                self.pattern_preview.set_highlights(highlights, viz.get('connectors', []))
                self.pattern_preview.set_group_boxes(viz.get('group_boxes', []))
                info = self.engine.get_pattern_info(name)
                display = info.get('display_name', name) if info else name
                self.match_message_label.setText(f"Matches {display}")
                self.match_message_label.setStyleSheet("color: #2E7D32; font-style: italic; font-weight: bold;")
            else:
                # No match
                self.pattern_preview.set_highlights([], [])
                self.pattern_preview.set_group_boxes([])
                self.match_message_label.setText("No match")
                self.match_message_label.setStyleSheet("color: #666; font-style: italic;")
        else:
            # Incomplete serial
            self.pattern_preview.set_highlights([], [])
            self.pattern_preview.set_group_boxes([])
            self.match_message_label.setText("")
            self.match_message_label.setStyleSheet("color: #666; font-style: italic;")

    def _generate_test_serial(self):
        """Generate and display a random serial matching the selected pattern."""
        import random

        print("[DEBUG] _generate_test_serial called")

        # Warm up the verified-example corpus (background build on first use).
        self._ensure_corpus()

        # Clear manual test input
        self.test_serial_edit.blockSignals(True)
        self.test_serial_edit.clear()
        self.test_serial_edit.blockSignals(False)

        # Get selected pattern
        items = self.pattern_tree.selectedItems()
        if not items:
            print("[DEBUG] No items selected")
            return
        data = items[0].data(0, Qt.UserRole)
        if not data or data.get('is_library'):
            print("[DEBUG] Selected item is library or no data")
            return
        name = data['name']
        print(f"[DEBUG] Selected pattern name: {name}")

        # Temporarily enable pattern if disabled (for preview purposes)
        was_enabled = True
        if name in self.engine.lua_patterns:
            was_enabled = self.engine.lua_patterns[name].enabled
            if not was_enabled:
                self.engine.lua_patterns[name].enabled = True
                print(f"[DEBUG] Temporarily enabled pattern for preview")

        try:
            # Generate a truly random matching serial
            serial, error = self._generate_random_matching_serial(name)
            if not serial:
                self.match_message_label.setText(error or "Could not generate matching serial")
                return

            print(f"[DEBUG] Setting preview serial to: {serial}")
            self.pattern_preview.set_serial(serial)

            # Get visualization
            viz = self.engine.get_digit_highlights(serial, [name])
            raw_highlights = viz.get('highlights', [])
            connectors = viz.get('connectors', [])
            group_boxes = viz.get('group_boxes', [])

            # Count how many positions actually have highlight data
            positions_with_highlights = sum(1 for h in raw_highlights if h.get('highlights'))
            print(f"[DEBUG] Visualization: {positions_with_highlights} positions with highlights, {len(connectors)} connectors, {len(group_boxes)} group_boxes")

            highlights = self._flatten_highlights(raw_highlights)
            if highlights:
                print(f"[DEBUG]   Flattened highlights: {highlights}")
            else:
                print(f"[DEBUG]   No highlights returned by pattern!")

            self.pattern_preview.set_highlights(highlights, connectors)
            self.pattern_preview.set_group_boxes(group_boxes)
            self.match_message_label.setText(f"Generated: {serial}")
            print(f"[DEBUG] Preview update complete")
        finally:
            # Restore original enabled state
            if not was_enabled and name in self.engine.lua_patterns:
                self.engine.lua_patterns[name].enabled = False
                print(f"[DEBUG] Restored pattern to disabled state")

    def _reload_engine(self):
        """Reload patterns and drop the in-memory example corpus so it rebuilds.

        A pattern edit changes what serials match, so any corpus built against
        the old definitions is stale (its verified serials may no longer match).
        Clearing it makes the next Generate Random reload the cache -- whose
        signature won't match -- and rebuild in the background."""
        self.engine.reload()
        self._corpus = None

    def _maybe_bake_exact_odds(self, name: str):
        """After saving a Lua pattern, compute its exact odds in the background
        and bake the Odds: header. Only for digit-deterministic patterns (the
        sweep can't score image/data/date patterns); one job at a time."""
        info = self.engine.lua_patterns.get(name)
        if not info or not info.file_path:
            return
        from dollar_detective import rarity_estimate
        ok, reason = rarity_estimate.can_estimate(info.script or "")
        if not ok:
            return  # odds stay hand-set / blank; nothing to compute
        if self._exact_thread is not None and self._exact_thread.isRunning():
            # Let the in-flight one finish rather than piling up 5-min sweeps.
            return
        helpers = None
        try:
            helpers = self.engine.patterns_dir / "lib" / "helpers.lua"
        except Exception:
            helpers = None
        thread = OddsExactThread(name, info.script, info.file_path, helpers)
        thread.progress.connect(self._on_exact_odds_progress)
        thread.done.connect(self._on_exact_odds_done)
        self._exact_thread = thread
        _EXACT_JOBS.append(thread)
        thread.finished.connect(
            lambda t=thread: _EXACT_JOBS.remove(t) if t in _EXACT_JOBS else None)
        self.odds_bar_label.setText(
            f"Computing exact odds for {name} in the background "
            f"(about 5 minutes)…")
        self.odds_bar.show()
        thread.start()

    def _cancel_exact_odds(self):
        if self._exact_thread is not None and self._exact_thread.isRunning():
            self._exact_thread.cancel()
            self.odds_bar_label.setText("Cancelling exact-odds computation…")

    def _on_exact_odds_progress(self, name: str, done: int, total: int):
        pct = int(done / total * 100) if total else 0
        self.odds_bar_label.setText(
            f"Computing exact odds for {name} — {pct}%…")

    def _on_exact_odds_done(self, name: str, result: object):
        if result.get("cancelled"):
            self.odds_bar_label.setText(f"Exact odds for {name}: cancelled.")
        elif result.get("error") or result.get("write_error"):
            self.odds_bar_label.setText(
                f"Exact odds for {name}: couldn't compute "
                f"({result.get('error') or result.get('write_error')}).")
        elif result.get("exact") and result.get("count"):
            from dollar_detective import rarity_estimate
            self.odds_bar_label.setText(
                f"Exact odds for {name}: "
                f"{rarity_estimate.odds_string(result['one_in_x'], result['count'])} "
                f"— saved to the pattern.")
            # Pick up the rewritten header and refresh the list.
            self._reload_engine()
            self._load_patterns()
        else:
            self.odds_bar_label.setText(f"Exact odds for {name}: no matches found.")
        # Leave the result visible; hide the Cancel button now it's finished.
        self.odds_bar_cancel.setVisible(bool(
            self._exact_thread is not None and self._exact_thread.isRunning()))

    def _ensure_corpus(self):
        """Load the cached example corpus, or start building it in the background.

        Called lazily on first use of Generate Random. Until the build finishes,
        Generate Random uses the structure-mutator, so there's never a wait."""
        if self._corpus is not None or self._corpus_thread is not None:
            return
        from dollar_detective import example_corpus
        try:
            data = example_corpus.load(self.engine)
        except Exception:
            data = None
        if data:
            self._corpus = data
            return
        # A build is actually starting -- tell the user once so a slower app (or a
        # slower processing run) isn't a mystery. This click still gets an instant
        # serial from the fallback generator below.
        if not self._corpus_notice_shown:
            self._corpus_notice_shown = True
            QMessageBox.information(
                self, "Building example library",
                "Building a library of example serials in the background "
                "(about 2 minutes, one time).\n\n"
                "You can keep working, but the app -- and any processing run you "
                "start -- may be a little slower until it finishes. This click uses "
                "the quick generator; richer examples appear once it's done.\n\n"
                "It rebuilds only when you change patterns.")
        self._corpus_thread = CorpusBuildThread(self)
        self._corpus_thread.built.connect(self._on_corpus_built)
        self._corpus_thread.start()

    def _on_corpus_built(self, data):
        """Adopt a freshly built corpus (arrives ~2 min after first use)."""
        self._corpus = data or None
        self._corpus_thread = None

    def _generate_random_matching_serial(self, pattern_name: str) -> tuple:
        """Generate a random serial that matches the given pattern.

        Strategy:
        1. Get examples from Lua pattern header
        2. Analyze example structure (which positions must match)
        3. Generate new digits following that structure with random values
        4. Verify it matches, fall back to using example directly if needed

        Returns:
            tuple: (serial, None) on success, (None, error_message) on failure
        """
        import random

        # Prefer a verified serial from the precomputed corpus: it's varied and
        # includes serials generated for other families that this pattern also
        # matches. Falls through to structure-mutation when the corpus isn't
        # ready yet or recorded no hits for this pattern.
        if self._corpus:
            from dollar_detective import example_corpus
            corpus_serial = example_corpus.random_serial(self._corpus, pattern_name)
            if corpus_serial:
                return corpus_serial, None

        prefixes = 'ABCDEFGHIJKL'
        suffixes = 'ABCDEFGHIJKLMNOPQRSTUVWXY'

        print(f"[DEBUG] Generating random serial for pattern: {pattern_name}")

        # Get pattern info and examples
        info = self.engine.lua_patterns.get(pattern_name)
        if not info or not info.examples:
            print(f"[DEBUG] No examples found for {pattern_name}")
            return None, "Pattern has no Examples defined in header"

        examples = [ex for ex in info.examples if len(ex) == 8 and ex.isdigit()]
        if not examples:
            print(f"[DEBUG] No valid 8-digit examples for {pattern_name}")
            return None, "Examples must be 8-digit numbers (e.g. \"12345678\")"

        # Special handling for patterns with mathematical constraints
        if 'SUM' in pattern_name.upper():
            digits = self._generate_sum_pattern(pattern_name, examples)
            if digits:
                prefix = random.choice(prefixes)
                suffix = random.choice(suffixes)
                serial = f"{prefix}{digits}{suffix}"
                matches = self.engine.classify_simple(serial)
                if pattern_name in matches:
                    print(f"[DEBUG] Generated sum pattern: {serial}")
                    return serial, None

        # Shuffle examples and try each one's structure
        random.shuffle(examples)

        for example in examples:
            print(f"[DEBUG] Trying example: {example}")

            # Find structure: which positions share the same digit?
            structure = self._analyze_serial_structure(example)
            print(f"[DEBUG] Structure groups: {structure}")

            # Generate new digits following the structure
            # Try up to 5 times per example to get a valid match
            for attempt in range(5):
                new_digits = self._generate_from_structure(structure, example)
                prefix = random.choice(prefixes)
                suffix = random.choice(suffixes)
                serial = f"{prefix}{new_digits}{suffix}"

                matches = self.engine.classify_simple(serial)
                if pattern_name in matches:
                    print(f"[DEBUG] Generated matching serial: {serial} (example {example}, attempt {attempt + 1})")
                    return serial, None

            # This example's structure didn't work, try next example
            print(f"[DEBUG] Structure from {example} didn't produce matches, trying next...")

        # Fallback: use a random valid example directly (with random prefix/suffix)
        print(f"[DEBUG] All structure attempts failed, finding valid example...")
        random.shuffle(examples)
        for ex in examples:
            prefix = random.choice(prefixes)
            suffix = random.choice(suffixes)
            serial = f"{prefix}{ex}{suffix}"
            matches = self.engine.classify_simple(serial)
            if pattern_name in matches:
                print(f"[DEBUG] Using example directly: {serial}")
                return serial, None

        # Last resort: return first example
        print(f"[DEBUG] No valid examples, using first anyway")
        prefix = random.choice(prefixes)
        suffix = random.choice(suffixes)
        return f"{prefix}{examples[0]}{suffix}", None

    def _analyze_serial_structure(self, example: str) -> list:
        """Analyze which positions in the serial share the same digit.

        Returns list of position groups, where each group shares the same digit.
        Example: "12344321" -> [[0,7], [1,6], [2,5], [3,4]] (radar structure)
        Example: "11122233" -> [[0,1,2], [3,4,5], [6,7]] (triple-triple-double)
        """
        # Group positions by their digit value
        digit_positions = {}
        for i, d in enumerate(example):
            if d not in digit_positions:
                digit_positions[d] = []
            digit_positions[d].append(i)

        # Return list of position groups
        return list(digit_positions.values())

    def _generate_from_structure(self, structure: list, example: str) -> str:
        """Generate new digits following the analyzed structure.

        Each group of positions gets a random digit, but all positions
        in the same group get the same digit.
        """
        import random

        new_digits = list(example)  # Start with example as template
        used_digits = set()

        for group in structure:
            # Pick a random digit for this group
            # Try to pick a digit not used by other groups (for variety)
            available = [d for d in range(10) if d not in used_digits]
            if available:
                new_digit = random.choice(available)
            else:
                new_digit = random.randint(0, 9)

            used_digits.add(new_digit)

            # Apply to all positions in this group
            for pos in group:
                new_digits[pos] = str(new_digit)

        return ''.join(new_digits)

    def _generate_sum_pattern(self, pattern_name: str, examples: list) -> str:
        """Generate digits for sum-based patterns.

        Analyzes examples to find target sums, then generates random digits
        that add up to those targets.
        """
        import random

        # Find target sums from examples
        target_sums = set()
        for ex in examples:
            if len(ex) == 8 and ex.isdigit():
                s = sum(int(d) for d in ex)
                target_sums.add(s)

        if not target_sums:
            return None

        print(f"[DEBUG] Sum pattern targets: {target_sums}")

        # Pick a random target sum
        target = random.choice(list(target_sums))

        # Generate random digits that sum to target
        if target <= 36:  # Low sum (like 7) - start with zeros, add up
            digits = [0] * 8
            remaining = target
            while remaining > 0:
                pos = random.randint(0, 7)
                add = min(remaining, 9 - digits[pos], random.randint(1, min(3, remaining)))
                digits[pos] += add
                remaining -= add
        else:  # High sum (like 65) - start with 9s, subtract down
            digits = [9] * 8
            current_sum = 72
            while current_sum > target:
                pos = random.randint(0, 7)
                sub = min(current_sum - target, digits[pos], random.randint(1, min(3, current_sum - target)))
                digits[pos] -= sub
                current_sum -= sub

        result = ''.join(str(d) for d in digits)
        print(f"[DEBUG] Generated sum={sum(digits)} digits: {result}")
        return result

    def _save_threshold(self):
        """Save threshold override for the selected pattern."""
        if not self._current_threshold_pattern:
            return

        try:
            value = float(self.threshold_edit.text().strip())
        except ValueError:
            QMessageBox.warning(self, "Invalid Value", "Please enter a valid number (e.g., 0.085)")
            return

        name = self._current_threshold_pattern

        # GAS_PUMP uses baseline_variance_min
        if name == 'GAS_PUMP':
            self.engine.set_gas_pump_threshold(value)
        else:
            # For other patterns, store generic threshold override
            self.settings.set_pattern_override(name, 'threshold', value)
            self.settings.save()
            self._reload_engine()

        QMessageBox.information(self, "Saved", f"Threshold for {name} set to {value}")

    def _duplicate_current_pattern(self):
        """Duplicate the selected pattern into an editable user copy.

        Same flow as the right-click "Duplicate Pattern..." — works on read-only
        core patterns too (the copy becomes an editable user pattern)."""
        name = getattr(self, '_current_lua_pattern', None)
        if not name:
            return
        lua_info = self.engine.lua_patterns.get(name) if HAS_V3_ENGINE else None
        if lua_info is None:
            QMessageBox.information(self, "Duplicate Pattern",
                                    "Select a pattern to duplicate first.")
            return
        self._create_pattern_copy(lua_info)

    def _move_pattern_to_library(self):
        """Move the selected user pattern into another (user-side) library."""
        name = getattr(self, '_current_lua_pattern', None)
        if not name:
            return
        info = self.engine.lua_patterns.get(name)
        if info is None:
            return
        cur_lib = info.library
        try:
            dests = [l for l in self.engine.movable_pattern_libraries() if l != cur_lib]
        except Exception:
            dests = []
        NEW = "New library…"
        items = dests + [NEW]
        friendly = info.display_name or name
        choice, ok = QInputDialog.getItem(
            self, "Move to Library", f"Move “{friendly}” to:", items, 0, False)
        if not ok or not choice:
            return
        target = choice
        if choice == NEW:
            target, ok = QInputDialog.getText(self, "New Library", "New library name:")
            if not ok or not target.strip():
                return
            target = target.strip()
        okr, msg = self.engine.move_pattern(name, target)
        if okr:
            self._patterns_modified = True
            self._load_patterns()
            QMessageBox.information(self, "Move to Library", msg)
        else:
            QMessageBox.warning(self, "Move to Library", msg)

    def _update_collision_banner(self):
        """Show/hide the name-collision banner from the engine's current state."""
        cols = []
        try:
            if hasattr(self.engine, 'get_name_collisions'):
                cols = self.engine.get_name_collisions()
        except Exception:
            cols = []
        self._collisions = cols
        if not cols:
            if hasattr(self, 'collision_bar'):
                self.collision_bar.hide()
            return
        names = ", ".join(sorted({c.display_name or c.name for c in cols}))
        n = len(cols)
        self.collision_label.setText(
            f"⚠ {n} user pattern{'s' if n != 1 else ''} "
            f"{'share' if n != 1 else 'shares'} a name with a built-in and "
            f"{'are' if n != 1 else 'is'} inactive (the built-in is used instead): "
            f"{names}. Rename or remove the duplicate to clear this.")
        self.collision_bar.show()

    def _resolve_collisions(self):
        """Offer to delete the shadowed duplicate file(s) that hide a built-in."""
        cols = list(getattr(self, '_collisions', None) or [])
        if not cols:
            return
        detail = "\n".join(f"  • {c.display_name or c.name}  —  {c.file_path}"
                           for c in cols)
        box = QMessageBox(self)
        box.setWindowTitle("Resolve Name Conflicts")
        box.setIcon(QMessageBox.Warning)
        box.setText("These user patterns duplicate a built-in's name and are being "
                    "ignored. Delete the duplicate file(s) so the built-in is used "
                    "normally?")
        box.setInformativeText(detail)
        del_btn = box.addButton("Delete duplicate(s)", QMessageBox.DestructiveRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is not del_btn:
            return
        removed = 0
        for c in cols:
            try:
                if self.engine.delete_collision(c.file_path):
                    removed += 1
            except Exception:
                pass
        if removed:
            self._patterns_modified = True
            self._load_patterns()
        QMessageBox.information(
            self, "Resolve Name Conflicts",
            f"Removed {removed} duplicate pattern file(s)."
            + ("" if removed == len(cols) else "\nSome could not be removed."))

    def _delete_user_pattern(self):
        """Delete the currently selected user pattern after confirmation."""
        if not self._current_lua_pattern or not self._current_lua_editable:
            return

        pattern_name = self._current_lua_pattern

        # Confirm deletion
        reply = QMessageBox.question(
            self,
            "Delete Pattern",
            f"Are you sure you want to delete the pattern '{pattern_name}'?\n\n"
            "This will permanently delete the Lua file and cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        # Delete the pattern
        if self.engine.delete_user_pattern(pattern_name):
            QMessageBox.information(self, "Deleted", f"Pattern '{pattern_name}' has been deleted.")
            # Mark that patterns were modified
            self._patterns_modified = True
            # Reload engine to get clean state
            self._reload_engine()
            # Clear selection state
            self._current_lua_pattern = None
            self._current_lua_editable = False
            # Hide pattern action buttons
            self.lua_script_label.hide()
            self.view_script_btn.hide()
            self.delete_pattern_btn.hide()
            self.generate_serial_btn.hide()
            self.test_serial_edit.hide()
            # Clear details panel
            self.pattern_name_label.setText("Select a pattern")
            self._selected_pattern_name = None
            self.label_edit.blockSignals(True)
            self.label_edit.clear()
            self.label_edit.blockSignals(False)
            self.label_reset_btn.setEnabled(False)
            self.pattern_desc_label.setText("")
            self._selected_pattern_default_tier = 10
            self.tier_edit.blockSignals(True)
            self.tier_edit.setValue(10)
            self.tier_edit.blockSignals(False)
            self.tier_default_label.setText("")
            self.tier_reset_btn.setEnabled(False)
            self.pattern_odds_label.setText("Odds: -")
            self.pattern_price_label.setText("Price: -")
            self.pattern_examples_label.setText("Examples: -")
            self.pattern_preview.set_serial("--------")
            self.pattern_preview.set_highlights([], [])
            self.pattern_preview.set_group_boxes([])
            self.match_message_label.setText("")
            # Refresh the pattern list
            self._load_patterns()
        else:
            QMessageBox.warning(
                self,
                "Delete Failed",
                f"Could not delete pattern '{pattern_name}'.\n"
                "Built-in patterns can't be deleted (disable them instead), "
                "or the file may be in use or protected."
            )

    def _ask_claude_about_pattern(self):
        """Open the AI chat for the selected pattern."""
        if not self._current_lua_pattern:
            return
        try:
            from dollar_detective.settings_manager import get_settings
            from dollar_detective.ai_pattern_chat import is_configured
            from gui.pattern_chat_dialog import PatternChatDialog
        except Exception as e:
            QMessageBox.warning(self, "Chat unavailable", str(e))
            return
        settings = get_settings()
        if not is_configured(settings):
            QMessageBox.warning(
                self, "AI Not Configured",
                "Add an Anthropic or OpenAI API key in Settings → AI first.")
            return
        dlg = PatternChatDialog(self.engine, settings, self._current_lua_pattern, self)
        dlg.exec()

    def _view_lua_script(self):
        """View or edit the Lua script for the selected pattern."""
        if not self._current_lua_pattern:
            return

        if not HAS_V3_ENGINE or not hasattr(self.engine, 'lua_patterns'):
            return

        lua_info = self.engine.lua_patterns.get(self._current_lua_pattern)
        if not lua_info:
            return

        is_editable = self._current_lua_editable

        if is_editable:
            # Use CustomPatternDialog for editing user patterns
            self._edit_pattern_with_dialog(lua_info)
        else:
            # Use read-only view for core patterns
            self._view_core_pattern(lua_info)

    def _edit_pattern_with_dialog(self, lua_info):
        """Edit a user pattern using CustomPatternDialog."""
        dialog = CustomPatternDialog(
            self,
            name=lua_info.name,
            defn={
                'description': lua_info.description,
                'display_name': lua_info.display_name or '',
                'tier': lua_info.tier,
                'price': getattr(lua_info, 'price', ''),
            },
            script=lua_info.script,
            libraries=self._discover_libraries(),
            library=lua_info.library,
        )

        # Store file path for saving
        dialog._edit_file_path = lua_info.file_path
        # Prefill the catalog field with the current number so an edit can change it.
        _orig_catalog = self.engine.resolve_pattern_catalog(lua_info.name)
        dialog.set_catalog(_orig_catalog)

        if dialog.exec() == QDialog.Accepted:
            name, defn = dialog.get_pattern()
            if name and defn.get('source') == 'list':
                # List pattern re-saved from the list editor (same library/SKU).
                self._save_list_pattern(name, defn, lua_info.library)
                return
            if name and defn.get('source') == 'lua':
                script = defn.get('script', '')

                # Validate before saving
                valid, error = self.engine.validate_script(script)
                if not valid:
                    QMessageBox.warning(
                        self, "Script Error",
                        f"Cannot save - syntax error:\n{error}"
                    )
                    return

                # Save to the existing file
                try:
                    with open(lua_info.file_path, 'w') as f:
                        f.write(script)

                    # Mark that patterns were modified
                    self._patterns_modified = True

                    # Reload the engine to pick up changes
                    self._reload_engine()
                    self._load_patterns()

                    # Find the pattern by file path (name might have changed in script header)
                    new_pattern_name = None
                    for pname, pinfo in self.engine.lua_patterns.items():
                        if pinfo.file_path == lua_info.file_path:
                            new_pattern_name = pname
                            break

                    # If the user changed the Catalog FIELD, apply it to the file's
                    # header now (only when actually changed, so a catalog edited
                    # directly in the Lua text isn't clobbered by the stale field).
                    entered_catalog = dialog.get_catalog()
                    if (new_pattern_name and entered_catalog != _orig_catalog
                            and self.engine.is_pattern_editable(new_pattern_name)):
                        okc, msgc = self.engine.set_pattern_catalog_header(
                            new_pattern_name, entered_catalog)
                        if okc:
                            self._load_patterns()
                        else:
                            QMessageBox.warning(self, "Catalog", msgc)

                    # Re-select the pattern in the tree
                    if new_pattern_name:
                        self._select_pattern_by_name(new_pattern_name)
                        # The rule changed, so recompute exact odds in the
                        # background (digit-based patterns only).
                        self._maybe_bake_exact_odds(new_pattern_name)

                    QMessageBox.information(
                        self, "Saved",
                        f"Script saved to:\n{lua_info.file_path}\n\nPatterns have been reloaded."
                    )

                except Exception as e:
                    QMessageBox.critical(self, "Save Error", f"Failed to save script:\n{e}")

    def _view_core_pattern(self, lua_info):
        """View a core (read-only) pattern."""
        dialog = QDialog(self)
        dialog.setWindowTitle(f"View Script: {lua_info.name}")
        dialog.setMinimumSize(700, 500)

        layout = QVBoxLayout(dialog)

        # Info label
        info_text = (
            f"<b>{lua_info.name}</b> - {lua_info.description}<br>"
            f"<i>File: {lua_info.file_path}</i><br><br>"
            "Core patterns are read-only. Use 'Create Copy' to make an editable version."
        )
        info_label = QLabel(info_text)
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        # Script viewer (read-only)
        script_edit = QPlainTextEdit()
        script_edit.setReadOnly(True)
        script_edit.setPlainText(lua_info.script)
        font = QFont()
        font.setFamilies(["Consolas", "Menlo", "Monaco", "DejaVu Sans Mono", "Courier New"])
        font.setPointSize(11)
        script_edit.setFont(font)
        script_edit.setLineWrapMode(QPlainTextEdit.NoWrap)

        # Add syntax highlighting
        highlighter = LuaSyntaxHighlighter(script_edit.document())

        layout.addWidget(script_edit)

        # Buttons
        btn_layout = QHBoxLayout()

        copy_btn = QPushButton("Copy to Clipboard")
        copy_btn.clicked.connect(lambda: self._copy_script_to_clipboard(script_edit.toPlainText()))
        btn_layout.addWidget(copy_btn)

        create_copy_btn = QPushButton("Create Copy...")
        create_copy_btn.setToolTip("Create a new pattern based on this script")
        create_copy_btn.clicked.connect(lambda: self._create_pattern_copy(lua_info, dialog))
        btn_layout.addWidget(create_copy_btn)

        btn_layout.addStretch()

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dialog.accept)
        btn_layout.addWidget(close_btn)

        layout.addLayout(btn_layout)

        dialog.exec()

    def _copy_script_to_clipboard(self, script: str):
        """Copy script to clipboard."""
        clipboard = QApplication.clipboard()
        clipboard.setText(script)
        QMessageBox.information(self, "Copied", "Script copied to clipboard!")

    def _create_pattern_copy(self, lua_info, parent_dialog=None):
        """Create a new pattern based on an existing one.

        Same experience as the chooser's "Start from an existing pattern" card,
        but it skips the picker (the pattern is already selected) and jumps
        straight to the "Modify with AI / Edit the Lua" choice — restoring the
        old right-click/Duplicate route's access to AI-described changes.
        """
        # Close the view dialog if we were launched from one.
        if parent_dialog is not None:
            parent_dialog.accept()

        dialog = CustomPatternDialog(
            self,
            libraries=self._discover_libraries(),
            library='user',
        )
        # Skip the chooser's dropdown; go straight into the modify choice.
        if not dialog.apply_existing_pattern(lua_info):
            return  # user cancelled the modify choice

        if dialog.exec() == QDialog.Accepted and self._save_from_dialog(dialog):
            QMessageBox.information(
                self, "Pattern Created",
                "Created a new pattern based on the original.\n\n"
                "You may want to disable the original pattern if you want "
                "only your modified version to be used."
            )

    def _enable_all(self):
        """Enable all patterns and libraries (guarded)."""
        if QMessageBox.question(
                self, "Enable All Patterns",
                "This ENABLES every pattern, replacing your current selection.\n\n"
                "Tip: use “Export Selection…” first so you can restore your setup.\n\n"
                "Continue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        for i in range(self.pattern_tree.topLevelItemCount()):
            lib_item = self.pattern_tree.topLevelItem(i)
            lib_item.setCheckState(0, Qt.Checked)  # Library checkbox
            for j in range(lib_item.childCount()):
                pattern_item = lib_item.child(j)
                pattern_item.setCheckState(2, Qt.Checked)  # Column 2 = Enabled

    def _disable_all(self):
        """Disable all patterns and libraries (guarded)."""
        if QMessageBox.question(
                self, "Disable All Patterns",
                "This DISABLES every pattern, replacing your current selection.\n\n"
                "Tip: use “Export Selection…” first so you can restore your setup.\n\n"
                "Continue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        for i in range(self.pattern_tree.topLevelItemCount()):
            lib_item = self.pattern_tree.topLevelItem(i)
            lib_item.setCheckState(0, Qt.Unchecked)  # Library checkbox
            for j in range(lib_item.childCount()):
                pattern_item = lib_item.child(j)
                pattern_item.setCheckState(2, Qt.Unchecked)  # Column 2 = Enabled

    # --- shared apply + named presets ---------------------------------------
    def _apply_selection_states(self, pstates, lstates=None) -> int:
        """Apply an on/off map to the engine + settings and rebuild the tree.
        Returns how many patterns were applied (i.e. are installed here)."""
        for lib, en in (lstates or {}).items():
            try:
                self.settings.set_library_enabled(lib, bool(en))
            except Exception:
                pass
        applied = 0
        for name, en in (pstates or {}).items():
            if name in self.engine.lua_patterns:
                self.engine.set_pattern_enabled(name, bool(en))
                applied += 1
        self.settings.save()
        self._load_patterns()   # rebuild the tree to reflect the new states
        return applied

    def _export_selection(self):
        """Save the current enabled/disabled selection to a shareable JSON file."""
        from PySide6.QtWidgets import QFileDialog
        import json
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Pattern Selection", "pattern_selection.json",
            "Pattern selection (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        # Effective on/off state of every loaded pattern, so it reproduces exactly
        # on another machine regardless of that machine's defaults.
        states = {name: bool(getattr(p, "enabled", True))
                  for name, p in self.engine.lua_patterns.items()}
        data = {
            "format": "dollar-detective-pattern-selection",
            "version": 1,
            "pattern_states": states,
            "library_states": dict(getattr(self.settings, "library_states", {}) or {}),
        }
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True)
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return
        QMessageBox.information(
            self, "Selection exported",
            f"Saved {len(states)} pattern settings to:\n{path}\n\n"
            "Share this file to give someone your exact pattern setup.")

    def _import_selection(self):
        """Load an enabled/disabled selection from a JSON file and apply it."""
        from PySide6.QtWidgets import QFileDialog
        import json
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Pattern Selection", "", "Pattern selection (*.json)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            QMessageBox.critical(self, "Import failed", f"Could not read the file:\n{e}")
            return
        if not isinstance(data, dict) or data.get("format") != "dollar-detective-pattern-selection":
            QMessageBox.warning(self, "Import failed",
                                "That doesn't look like a Dollar Detective pattern-selection file.")
            return
        pstates = data.get("pattern_states", {}) or {}
        lstates = data.get("library_states", {}) or {}
        enabled_count = sum(1 for v in pstates.values() if v)
        if QMessageBox.question(
                self, "Import Pattern Selection",
                f"Apply this selection ({enabled_count} of {len(pstates)} patterns enabled)?\n\n"
                "This replaces your current enabled/disabled setup.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        applied = self._apply_selection_states(pstates, lstates)
        missing = len(pstates) - applied
        QMessageBox.information(
            self, "Selection imported",
            f"Applied {applied} pattern settings."
            + (f"\n({missing} patterns in the file aren't installed here.)" if missing else ""))

    def _default_label_for(self, name) -> str:
        """The default display label for a pattern (Lua DisplayName or friendly)."""
        p = self.engine.lua_patterns.get(name)
        if p and getattr(p, 'display_name', ''):
            return p.display_name
        return self._make_friendly_name(name)

    def _strip_cs_labels(self):
        """Bulk-remove the leading "CS-" prefix from every pattern's label.

        For each pattern whose effective label starts with "CS-", store a
        display-label override with the prefix removed. This is the Green Guide
        relabel (e.g. "CS-Triple" -> "Triple") in one click instead of ~190
        manual edits. Reversible per-pattern via Reset, or wholesale via Restore.
        """
        import re
        targets = []  # (name, new_label)
        for name in self.engine.lua_patterns:
            default_label = self._default_label_for(name)
            effective = self.settings.get_pattern_label(name) or default_label
            stripped = re.sub(r'^\s*CS[\-\s]+', '', effective).strip()
            if stripped and stripped != effective:
                targets.append((name, stripped))

        if not targets:
            QMessageBox.information(
                self, "Strip \"CS-\"",
                "No pattern labels start with \"CS-\", so there's nothing to change.")
            return

        if QMessageBox.question(
                self, "Strip \"CS-\" Prefix",
                f"Remove the \"CS-\" prefix from {len(targets)} pattern label(s)?\n\n"
                "Each becomes a display-label override (e.g. \"CS-Triple\" -> "
                "\"Triple\"). You can undo one with the Reset button, or all of "
                "them by restoring a backup.\n\nTip: use \"Back Up…\" first if you "
                "want a safety copy.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return

        for name, new_label in targets:
            # If the stripped text happens to equal the default, clearing keeps
            # things tidy; otherwise store the override.
            default_label = self._default_label_for(name)
            self.settings.set_pattern_label(
                name, "" if new_label == default_label else new_label)
        self.settings.save()
        self._load_patterns()
        # Refresh the details pane if a pattern is still selected.
        self._on_selection_changed()
        QMessageBox.information(
            self, "Strip \"CS-\"",
            f"Renamed {len(targets)} pattern label(s).")

    def _backup_labels(self):
        """Save all custom display-label overrides to a shareable JSON file."""
        from PySide6.QtWidgets import QFileDialog
        import json
        labels = dict(getattr(self.settings, 'pattern_labels', {}) or {})
        if not labels:
            QMessageBox.information(
                self, "Back Up Labels",
                "You don't have any custom pattern labels yet, so there's nothing "
                "to back up.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Back Up Pattern Labels", "pattern_labels.json",
            "Pattern labels (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        data = {
            "format": "dollar-detective-pattern-labels",
            "version": 1,
            "pattern_labels": labels,
        }
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True)
        except Exception as e:
            QMessageBox.critical(self, "Back Up failed", str(e))
            return
        QMessageBox.information(
            self, "Labels backed up",
            f"Saved {len(labels)} custom label(s) to:\n{path}")

    def _restore_labels(self):
        """Load custom display-label overrides from a backup JSON file."""
        from PySide6.QtWidgets import QFileDialog, QMessageBox as _QMB
        import json
        path, _ = QFileDialog.getOpenFileName(
            self, "Restore Pattern Labels", "", "Pattern labels (*.json)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            QMessageBox.critical(self, "Restore failed", f"Could not read the file:\n{e}")
            return
        if not isinstance(data, dict) or data.get("format") != "dollar-detective-pattern-labels":
            QMessageBox.warning(
                self, "Restore failed",
                "That doesn't look like a Dollar Detective pattern-labels backup.")
            return
        labels = data.get("pattern_labels", {}) or {}
        if not labels:
            QMessageBox.information(self, "Restore Labels", "The backup has no labels in it.")
            return

        box = _QMB(self)
        box.setWindowTitle("Restore Pattern Labels")
        box.setIcon(_QMB.Question)
        box.setText(f"The backup has {len(labels)} custom label(s).")
        box.setInformativeText(
            "Merge: add/overwrite from the backup, keep your other labels.\n"
            "Replace: discard your current labels and use only the backup.")
        merge_btn = box.addButton("Merge", _QMB.AcceptRole)
        replace_btn = box.addButton("Replace", _QMB.DestructiveRole)
        box.addButton("Cancel", _QMB.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked not in (merge_btn, replace_btn):
            return

        if clicked is replace_btn:
            self.settings.pattern_labels.clear()
        for name, label in labels.items():
            self.settings.set_pattern_label(name, label or "")
        self.settings.save()
        self._load_patterns()
        self._on_selection_changed()
        installed = sum(1 for n in labels if n in self.engine.lua_patterns)
        missing = len(labels) - installed
        QMessageBox.information(
            self, "Labels restored",
            f"Restored {len(labels)} label(s)."
            + (f"\n({missing} are for patterns not installed here; kept in case "
               "you add them later.)" if missing else ""))

    def _selected_pattern_names(self) -> list:
        """Names of the Lua patterns currently selected (highlighted) in the tree."""
        names = []
        for item in self.pattern_tree.selectedItems():
            data = item.data(0, Qt.UserRole)
            if isinstance(data, dict) and not data.get('is_library') and data.get('name'):
                if data['name'] in self.engine.lua_patterns:
                    names.append(data['name'])
        return names

    def _export_bundle(self):
        """Export the selected pattern — plus any data file — to a .ddpat file."""
        from PySide6.QtWidgets import QFileDialog
        from dollar_detective import pattern_bundle
        names = self._selected_pattern_names()
        if not names:
            QMessageBox.information(
                self, "Export Pattern",
                "Select a pattern in the list first, then click Export Pattern.")
            return

        default_name = names[0] + pattern_bundle.BUNDLE_EXT
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Pattern", default_name,
            f"Dollar Detective pattern (*{pattern_bundle.BUNDLE_EXT})")
        if not path:
            return
        if not path.lower().endswith(pattern_bundle.BUNDLE_EXT):
            path += pattern_bundle.BUNDLE_EXT

        labels = {n: self.settings.get_pattern_label(n) for n in names
                  if self.settings.get_pattern_label(n)}
        aka = {n: self.settings.get_pattern_aka(n) for n in names
               if self.settings.get_pattern_aka(n)}
        try:
            summary = pattern_bundle.export_bundle(
                self.engine, names, path, pattern_labels=labels, pattern_aka=aka)
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return

        msg = (f"Exported {names[0]}"
               + (f" and {summary['data_files']} data file(s)" if summary['data_files'] else "")
               + (f" with {summary['labels']} custom label(s)" if summary.get('labels') else "")
               + (f" with {summary['aka']} alias set(s)" if summary.get('aka') else "")
               + f" to:\n{summary['path']}\n\nShare this file — the recipient uses "
                 "“Import Pattern…” in the Pattern Manager to add it.")
        if summary["missing_data"]:
            miss = ", ".join(f"{n} ({df})" for n, df in summary["missing_data"])
            msg += f"\n\nNote: data file(s) not found, so those patterns may not work "\
                   f"for the recipient: {miss}"
        QMessageBox.information(self, "Pattern exported", msg)

    def _import_bundle(self):
        """Import from a shared .ddpat file. Export writes one pattern per file now,
        but older files can hold several, so import still handles any number."""
        from PySide6.QtWidgets import QFileDialog
        from dollar_detective import pattern_bundle
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Pattern", "",
            f"Dollar Detective pattern (*{pattern_bundle.BUNDLE_EXT} *.zip)")
        if not path:
            return

        try:
            manifest = pattern_bundle.read_manifest(path)
        except Exception as e:
            QMessageBox.warning(self, "Import failed", str(e))
            return

        total = len(manifest.get("patterns", []))
        if not total:
            QMessageBox.information(self, "Import Pattern", "This file has no patterns in it.")
            return

        collisions = pattern_bundle.bundle_collisions(self.engine, manifest)
        overwrite = False
        only = manifest["patterns"][0].get("name", "") if total == 1 else ""
        rename = {}
        if collisions and only and pattern_bundle.is_builtin(self.engine, only):
            # The built-in always wins a name clash, so the import needs its own name.
            suggestion = pattern_bundle.suggest_free_name(self.engine, only)
            prompt = (f"{only} is a built-in pattern, so it can't be replaced.\n\n"
                      "Import this one under a different name:")
            while True:
                new_name, ok = QInputDialog.getText(
                    self, "Import Pattern", prompt, text=suggestion)
                if not ok:
                    return
                new_name = re.sub(r"[^A-Za-z0-9_]+", "_", new_name.strip()).strip("_").upper()
                if new_name and new_name not in self.engine.lua_patterns:
                    break
                prompt = (f"{new_name} is already in use. Choose another name:"
                          if new_name else "Enter a name for the pattern:")
            rename = {only: new_name}
        elif collisions and only:
            # The normal case: one pattern per file, so it's simply replace or not.
            if QMessageBox.question(
                    self, "Import Pattern",
                    f"You already have a pattern named {only}.\n\n"
                    "Replace yours with the one in this file?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            overwrite = True
        elif collisions:
            preview = ", ".join(collisions[:6]) + ("…" if len(collisions) > 6 else "")
            choice = QMessageBox.question(
                self, "Import Pattern",
                f"This file has {total} pattern(s). {len(collisions)} already exist "
                f"here:\n{preview}\n\nOverwrite the existing ones? "
                "(Choose No to keep yours and add only the new ones.)",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.No)
            if choice == QMessageBox.Cancel:
                return
            overwrite = (choice == QMessageBox.Yes)
        else:
            if QMessageBox.question(
                    self, "Import Pattern",
                    f"Add the pattern {only}?" if only
                    else f"Add {total} patterns from this file?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) != QMessageBox.Yes:
                return

        try:
            summary = pattern_bundle.import_bundle(
                self.engine, path, overwrite=overwrite, rename=rename)
        except Exception as e:
            QMessageBox.critical(self, "Import failed", str(e))
            return
        if summary["imported"]:
            self._patterns_modified = True   # the preview panel reloads on close
            self._corpus = None              # example serials may be stale now

        # Apply any display-label overrides that travelled with the bundle.
        bundled_labels = summary.get("pattern_labels", {}) or {}
        bundled_aka = summary.get("pattern_aka", {}) or {}
        if bundled_labels or bundled_aka:
            for name, label in bundled_labels.items():
                self.settings.set_pattern_label(name, label)
            for name, aliases in bundled_aka.items():
                self.settings.set_pattern_aka(name, aliases)
            self.settings.save()

        # User patterns load switched off by default. Turn a newly imported one on
        # (like a pattern made from a number list), or it would silently never
        # match. A replaced pattern keeps the on/off state it had.
        replaced = bool(only) and overwrite
        switch_on = bool(only) and not replaced and bool(summary["imported"])
        if switch_on:
            self.engine.set_pattern_enabled(summary["imported"][0], True)
            self.settings.save()

        self._load_patterns()  # rebuild the tree to show the imported patterns

        lib = summary.get("library") or "user"
        n_in = len(summary["imported"])
        if not n_in and summary["errors"]:
            QMessageBox.warning(self, "Import failed", "\n".join(summary["errors"][:8]))
            return
        what = summary["imported"][0] if n_in == 1 else f"{n_in} pattern" + ("" if n_in == 1 else "s")
        verb = "Replaced" if replaced else "Imported"
        parts = [f"{verb} {what} {'in' if replaced else 'into'} the “{lib}” library"]
        if summary["data_files"]:
            parts.append(f"with {summary['data_files']} data file(s)")
        if bundled_labels:
            parts.append(f"and {len(bundled_labels)} custom label(s)")
        tail = ""
        if switch_on:
            tail += "\nIt's switched on."
        elif n_in and any(not self.engine.lua_patterns[n].enabled
                          for n in summary["imported"] if n in self.engine.lua_patterns):
            tail += ("\nIt's switched off. Tick it in the list to use it." if only else
                     "\nSome are switched off. Tick the ones you want to use in the list.")
        if summary["skipped"]:
            tail += f"\nSkipped {len(summary['skipped'])} that already existed."
        if summary["builtin"]:
            tail += (f"\nSkipped {len(summary['builtin'])} with the same name as a "
                     "built-in pattern (those can't be replaced).")
        if summary["errors"]:
            tail += "\n\nProblems:\n- " + "\n- ".join(summary["errors"][:8])
        QMessageBox.information(self, "Pattern imported", " ".join(parts) + "." + tail)

    def _remove_library(self):
        """Remove an add-on library imported from a .ddpat file (deletes its folder)."""
        removable = self.engine.removable_libraries()
        if not removable:
            QMessageBox.information(
                self, "Remove Library",
                "There are no add-on libraries to remove. Built-in patterns and your "
                "own saved patterns can't be removed here.")
            return

        name, ok = QInputDialog.getItem(
            self, "Remove Library",
            "Remove which add-on library? Its patterns will be deleted.",
            removable, 0, False)
        if not ok or not name:
            return

        count = sum(1 for p in self.engine.lua_patterns.values() if p.library == name)
        if QMessageBox.question(
                self, "Remove Library",
                f"Remove the “{name}” library and its {count} pattern(s)? "
                "This can't be undone from the app (re-import the .ddpat file to get it back).",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return

        if self.engine.remove_library(name):
            self._patterns_modified = True
            self._corpus = None
            self._load_patterns()  # rebuild the tree without the removed library
            QMessageBox.information(self, "Library removed", f"Removed the “{name}” library.")
        else:
            QMessageBox.warning(
                self, "Remove failed",
                f"Could not remove “{name}”. It may be a built-in library or already gone.")

    def _save_and_close(self):
        """Save pattern states and close."""
        # Pattern states are persisted via SettingsManager when changed
        self._save_window_geometry()
        self.settings.save()
        self.accept()

    def closeEvent(self, event):
        """Save geometry when dialog is closed."""
        # Stop a background corpus build cleanly (it checks the cancel flag every
        # ~200 serials, so this returns within ~1s).
        if self._corpus_thread is not None:
            self._corpus_thread.cancel()
            self._corpus_thread.wait(3000)
            self._corpus_thread = None
        self._save_window_geometry()
        self.settings.save()
        super().closeEvent(event)

    def _discover_libraries(self) -> list:
        """Libraries a pattern can be SAVED into: the flat 'user' folder first,
        then created/imported add-on libraries. Never core or another built-in
        library -- those live in the install folder, which updates wipe."""
        try:
            libs = self.engine.movable_pattern_libraries()
        except Exception:
            libs = ['user']
        return sorted(set(libs) | {'user'}, key=lambda x: (x != 'user', x.lower()))

    def _create_new_library(self):
        """Create a new pattern library folder."""
        name, ok = QInputDialog.getText(
            self, "New Library",
            "Enter library name:",
            text=""
        )

        if not ok or not name:
            return

        # Created in the writable per-user patterns tree (never the install
        # folder, which updates wipe).
        ok, msg = self.engine.create_library(name)
        if not ok:
            QMessageBox.warning(self, "New Library", msg)
            return
        self._load_patterns()  # show the new (empty) library right away
        QMessageBox.information(
            self, "Library Created",
            f"Library '{msg}' created at:\n{self.engine.library_dir(msg)}\n\n"
            "Pick it in the Library list when you save a new pattern, or use "
            "Move to Library… on an existing one."
        )

    def _open_patterns_folder(self):
        """Open the patterns directory in the system file explorer."""
        import subprocess
        import sys

        # The user's own (writable) patterns folder; the built-ins are read-only.
        patterns_dir = self.engine.user_libraries_root()
        try:
            patterns_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

        if sys.platform == 'win32':
            subprocess.Popen(['explorer', str(patterns_dir)])
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', str(patterns_dir)])
        else:
            subprocess.Popen(['xdg-open', str(patterns_dir)])

    def _show_api_docs(self):
        """Show API documentation in a popup dialog."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Lua Pattern API Documentation")
        dialog.setMinimumSize(700, 500)

        layout = QVBoxLayout(dialog)

        # Copy button
        copy_btn = QPushButton("Copy to Clipboard")
        copy_btn.clicked.connect(lambda: self._copy_api_docs_text())
        layout.addWidget(copy_btn)

        # Documentation
        docs = QTextEdit()
        docs.setReadOnly(True)
        docs.setHtml(self._get_api_docs_html())
        layout.addWidget(docs)

        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dialog.accept)
        layout.addWidget(close_btn)

        dialog.exec()

    def _copy_api_docs_text(self):
        """Copy API docs as plain text to clipboard."""
        # Reuse the existing method from CustomPatternDialog
        docs = self._get_api_docs_plain_text()
        clipboard = QApplication.clipboard()
        clipboard.setText(docs)
        QMessageBox.information(self, "Copied", "API documentation copied to clipboard!")

    def _get_api_docs_html(self) -> str:
        """Get API documentation as HTML (reused from CustomPatternDialog)."""
        return '''
<h2>Pattern Script API</h2>

<h3>Script Header</h3>
<pre>
--[[
Pattern: PATTERN_NAME
DisplayName: Friendly Name With Spaces
Description: What it matches
Tier: 1-10 (1=rarest, 10=common)
Examples: ["12345678", "87654321"]
DataFile: optional_data.csv
--]]
</pre>
<p><b>DisplayName</b> is optional - if provided, it's shown in the GUI instead of the pattern name.</p>
<p><b style="color: #c9622c;">Examples</b> is required for the random preview generator to work. Without it, clicking "Generate Random" won't produce matching serials.</p>

<h3>Input Context (ctx)</h3>
<pre>
ctx.digits      -- "12345678" (8 numeric characters)
ctx.full_serial -- "A12345678B" (with prefix/suffix letters)
ctx.digit_list  -- {1,2,3,4,5,6,7,8} as integer array
ctx.metadata    -- bill features beyond the serial (guard each; absent when quick-testing a bare serial):
                   .series_year      -- series string e.g. "2013" ("" if none); tonumber() to compare
                   .front_plate      -- front plate letter+number string e.g. "E 84" ("" if none)
                   .back_plate       -- back plate number string ("" if none); mules = 1988+ w/ small back plate
                   .seal_x / .seal_y -- treasury-seal offset vs "ONE" beneath, % (0 = aligned)
                   .seal_containment -- % of seal inside "ONE" bbox (100 = normal, < 97 = seal shift)
                   .baseline_variance-- largest vertical digit misalignment px (gas-pump signal)
                   .gas_pump_threshold -- current px threshold for gas-pump
                   .current_year / .current_month / .current_day -- today (date patterns)
ctx.data        -- External data (if DataFile specified)
ctx.data_by_key -- Key lookup dict (CSV only, keyed by first column)
</pre>

<h3>Return Value</h3>
<pre>
return {
    matched = true,  -- or false
    highlights = {{positions = {0, 7}, color = "orange"}},
    connectors = {{from = 0, to = 7, color = "orange", style = "arc"}},
    group_boxes = {{from = 0, to = 2, color = "gold", thickness = 3}},
    message = "Optional description"
}
</pre>

<h3>Available Colors</h3>
<p>purple, blue, cyan, orange, coral, gold, salmon, magenta, yellow, teal, red, gray</p>

<h3>Connector Styles</h3>
<p>arc, line, dashed, bracket, arrow</p>

<h3>Helper Functions</h3>
<pre>
-- Analysis
count_digits(s), find_runs(s), unique_count(s), digit_sum(s), most_common(s)

-- Pattern checks
is_ladder(s), is_palindrome(s), is_repeater(s), is_alternating(s)
has_n_consecutive(s, n), all_flip_valid(s), flip_string(s)

-- String utilities
only_digits(s, allowed), starts_with(s, prefix), ends_with(s, suffix)
contains(s, substr), is_bookended(s, n)

-- Visualization helpers
highlight(positions, color, label), highlight_range(start, stop, color, label)
connector(from, to, color, style), find_digit_positions(s, digit)
</pre>

<h3>Debug Logging</h3>
<pre>
log(value1, value2, ...)  -- Log values for debugging
</pre>
<p>Use <code>log()</code> to trace script execution during batch testing. Logs appear in test results and "Copy for AI Debug" output.</p>
'''

    def _get_api_docs_plain_text(self) -> str:
        """Get API docs as plain text for clipboard."""
        return '''# Lua Pattern Script API

## Script Header
--[[
Pattern: PATTERN_NAME
DisplayName: Friendly Name With Spaces (optional)
Description: What it matches
Tier: 1-10 (1=rarest, 10=common)
Examples: ["12345678"]
DataFile: optional_data.csv
--]]

**IMPORTANT:** Examples is required for the random preview generator to work!

## Input Context (ctx)
- ctx.digits: "12345678" (8 numeric characters)
- ctx.full_serial: "A12345678B" (with prefix/suffix)
- ctx.digit_list: {1,2,3,4,5,6,7,8} as integers
- ctx.metadata: table of bill features beyond the serial (guard each field; absent when quick-testing a bare serial):
    - ctx.metadata.series_year: series string, e.g. "2013" ("" if not detected); tonumber() to compare
    - ctx.metadata.front_plate: front plate check-letter + number string, e.g. "E 84" ("" if not detected)
    - ctx.metadata.back_plate: back plate number string ("" if not detected); mules are 1988+ with a small back plate
    - ctx.metadata.seal_x / seal_y: treasury-seal overprint offset vs the "ONE" beneath, as % (0 = aligned)
    - ctx.metadata.seal_containment: % of seal inside the "ONE" bbox (100 = normal, < 97 = seal shift)
    - ctx.metadata.baseline_variance: largest vertical digit misalignment in px (gas-pump signal)
    - ctx.metadata.gas_pump_threshold: current px threshold for baseline_variance to count as gas-pump
    - ctx.metadata.current_year / current_month / current_day: today's date, for date-based patterns
  (Serial-only patterns -- repeaters, ladders, ranges like tonumber(ctx.digits) > 96000000 -- don't need metadata.)
- ctx.data: External data (if DataFile specified)
- ctx.data_by_key: Key lookup dict (CSV only)

## Return Value
return {
    matched = true,
    highlights = {{positions = {0, 7}, color = "orange"}},
    connectors = {{from = 0, to = 7, color = "orange", style = "arc"}},
    group_boxes = {{from = 0, to = 2, color = "gold"}},
    message = "Description"
}

## Colors
purple, blue, cyan, orange, coral, gold, salmon, magenta, yellow, teal, red, gray

## Connector Styles
arc, line, dashed, bracket, arrow

## Helper Functions
count_digits(s), find_runs(s), unique_count(s), digit_sum(s)
is_ladder(s), is_palindrome(s), is_repeater(s), is_alternating(s)
has_n_consecutive(s, n), all_flip_valid(s), flip_string(s)
highlight(positions, color), connector(from, to, color, style)

## Debug Logging
log(value1, value2, ...)  -- trace execution during testing
Logs appear in batch test results and "Copy for AI Debug" output.
'''

    def _add_custom_pattern(self):
        """Add a new pattern via the guided creation dialog (chooser -> editor)."""
        libraries = self._discover_libraries()
        if 'user' not in libraries:
            libraries.append('user')

        dialog = CustomPatternDialog(self, libraries=libraries, library='user')
        if dialog.exec() == QDialog.Accepted:
            self._save_from_dialog(dialog)

    def _save_from_dialog(self, dialog) -> bool:
        """Persist whatever a CustomPatternDialog produced (list / lua / legacy).
        Shared by New Pattern and the Duplicate paths."""
        name, defn = dialog.get_pattern()
        if not name:
            return False
        library = dialog.get_library()
        source = defn.get('source')

        if source == 'list' and HAS_V3_ENGINE:
            self._save_list_pattern(name, defn, library)
            return True

        if source == 'lua' and HAS_V3_ENGINE:
            saved = self.engine.save_user_pattern(
                name,
                defn.get('script', ''),
                defn.get('description', ''),
                defn.get('tier', 5),
                examples=defn.get('examples'),
                library=library,
                display_name=defn.get('display_name', ''),
                aka=defn.get('aka'),
                catalog=dialog.get_catalog(),   # '' = auto-assign next free SKU
            )
            if not saved:
                QMessageBox.warning(
                    self, "Could Not Save Pattern",
                    f"Could not save '{name}' to the '{library}' library.\n"
                    "Built-in libraries are read-only; pick your own library.")
                return False
        else:
            # Legacy YAML rule pattern.
            self.engine.add_custom_pattern(name, defn)

        # A pattern the user just authored should be ON. New patterns otherwise
        # ship DISABLED under the curated whitelist (`_shipped_enabled`), which is
        # meant for shipped patterns -- a freshly-made one looked like it "never
        # saved" because it was created unchecked and never matched (Jon's bug).
        if HAS_V3_ENGINE:
            self.engine.set_pattern_enabled(name, True)

        self._patterns_modified = True
        self._reload_engine()
        self._load_patterns()

        if source == 'lua' and HAS_V3_ENGINE:
            self._maybe_bake_exact_odds(name)
        return True

    def _save_list_pattern(self, name: str, defn: dict, library: str):
        """Create a list pattern from a 'list'-source definition and report."""
        res = self.engine.save_list_pattern(
            name,
            defn.get('numbers', ''),
            mode=defn.get('mode', 'exact'),
            display_name=defn.get('display_name', ''),
            description=defn.get('description', ''),
            tier=defn.get('tier', 5),
            price=defn.get('price', ''),
            library=library,
            aka=defn.get('aka'),
        )
        if not res.get('ok'):
            QMessageBox.warning(self, "Could Not Create Pattern",
                                res.get('error') or "No valid numbers found.")
            return

        # A deliberately-created list pattern should be ON immediately (new user
        # patterns otherwise ship disabled under the curated whitelist).
        self.engine.set_pattern_enabled(name, True)
        self._patterns_modified = True
        self._reload_engine()
        self._load_patterns()

        label = defn.get('display_name') or name
        noun = "number" if res.get('mode') == "contains" else "serial"
        lines = [f"Created \"{label}\" with {res['count']:,} "
                 f"{noun}{'s' if res['count'] != 1 else ''}."]
        if res.get('mode') == "contains":
            lines.append("Matches when a serial contains any of these numbers.")
        if res.get('catalog'):
            lines.append(f"Catalog: {res['catalog']}")
        if res.get('odds'):
            lines.append(f"Odds: {res['odds']}")
        elif res.get('mode') == "contains":
            lines.append("Odds: left blank (set manually if you want a rarity).")
        if res.get('duplicates'):
            lines.append(f"Removed {res['duplicates']:,} duplicate(s).")
        if res.get('skipped'):
            lines.append(f"Skipped {res['skipped']:,} entr(ies) longer than 8 digits.")
        QMessageBox.information(self, "Pattern Created", "\n".join(lines))


class LuaSyntaxHighlighter(QSyntaxHighlighter):
    """Simple Lua syntax highlighter for QPlainTextEdit."""

    def __init__(self, parent=None):
        super().__init__(parent)

        # Keyword format
        self.keyword_format = QTextCharFormat()
        self.keyword_format.setForeground(QColor("#569CD6"))
        self.keyword_format.setFontWeight(QFont.Bold)

        # String format
        self.string_format = QTextCharFormat()
        self.string_format.setForeground(QColor("#CE9178"))

        # Comment format
        self.comment_format = QTextCharFormat()
        self.comment_format.setForeground(QColor("#6A9955"))
        self.comment_format.setFontItalic(True)

        # Number format
        self.number_format = QTextCharFormat()
        self.number_format.setForeground(QColor("#B5CEA8"))

        # Function format
        self.function_format = QTextCharFormat()
        self.function_format.setForeground(QColor("#DCDCAA"))

        # Keywords
        self.keywords = [
            'and', 'break', 'do', 'else', 'elseif', 'end', 'false',
            'for', 'function', 'if', 'in', 'local', 'nil', 'not',
            'or', 'repeat', 'return', 'then', 'true', 'until', 'while'
        ]

    def highlightBlock(self, text):
        import re

        # Keywords
        for keyword in self.keywords:
            pattern = rf'\b{keyword}\b'
            for match in re.finditer(pattern, text):
                self.setFormat(match.start(), match.end() - match.start(), self.keyword_format)

        # Strings (single and double quotes)
        for match in re.finditer(r'"[^"]*"', text):
            self.setFormat(match.start(), match.end() - match.start(), self.string_format)
        for match in re.finditer(r"'[^']*'", text):
            self.setFormat(match.start(), match.end() - match.start(), self.string_format)

        # Numbers
        for match in re.finditer(r'\b\d+\.?\d*\b', text):
            self.setFormat(match.start(), match.end() - match.start(), self.number_format)

        # Single-line comments
        for match in re.finditer(r'--.*$', text):
            self.setFormat(match.start(), match.end() - match.start(), self.comment_format)

        # Function calls
        for match in re.finditer(r'\b(\w+)\s*\(', text):
            self.setFormat(match.start(1), match.end(1) - match.start(1), self.function_format)


class DigitPreviewWidget(QWidget):
    """Widget showing digit boxes with highlights and connectors."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.serial = "A--------B"  # Full serial with prefix/suffix
        self.highlights = []
        self.connectors = []
        self.group_boxes = []
        # Optional {name: BGR} palette (from serial_overlay.build_palette) for the
        # Overlay Colors tool's live preview; None => use the global palette.
        self._palette_override = None
        # Tall enough that CENTERED digits still leave room above for the deepest
        # nested arcs (radar mirror pairs, ~43px), so every pattern's digit row
        # sits at the same height whether it has arcs or not.
        self.setMinimumHeight(150)
        # Draws at full size from ~580px wide and scales down below that (see
        # paintEvent), so a narrow Pattern Manager doesn't clip the tiles.
        self.setMinimumWidth(300)

    def set_palette_override(self, palette_bgr):
        """Preview a hypothetical palette ({name: BGR}) without touching globals."""
        self._palette_override = palette_bgr
        self.update()

    def set_serial(self, serial: str):
        """Set the serial number to display."""
        # Keep dashes as placeholder
        if serial == "--------":
            self.serial = "A--------B"
        elif len(serial) == 8:
            # Just digits, add default prefix/suffix
            self.serial = f"A{serial}B"
        elif len(serial) >= 10:
            # Full serial with prefix/suffix
            self.serial = serial[:10]
        else:
            # Pad to 10 characters
            self.serial = serial.ljust(10, '-')[:10]
        self.update()

    def set_highlights(self, highlights: list, connectors: list):
        """Set highlights and connectors."""
        self.highlights = highlights or []
        self.connectors = connectors or []
        self.update()

    def set_group_boxes(self, group_boxes: list):
        """Set group boxes for multi-digit highlighting."""
        self.group_boxes = group_boxes or []
        self.update()

    def paintEvent(self, event):
        from PySide6.QtGui import QPainter, QPen, QBrush, QPainterPath
        from PySide6.QtCore import QRect, QPoint

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Bill-like colors
        bg_color = QColor("#D4C4A8")  # Tan/cream - bill paper
        digit_color = QColor("#1B5E20")  # Dark green - bill ink
        border_color = QColor("#5D4037")  # Brown border

        # Fill background with tan color
        painter.fillRect(self.rect(), bg_color)

        # Calculate box dimensions - 1.5x size with tighter boxes
        box_width = 48
        box_height = 63
        spacing = 9
        num_chars = 10  # prefix + 8 digits + suffix
        total_width = num_chars * box_width + (num_chars - 1) * spacing
        # Narrower than the full-size row (+ margin)? Draw everything scaled down
        # uniformly; view_w/view_h are the widget size in drawing units.
        scale = min(1.0, self.width() / float(total_width + 20))
        if scale < 1.0:
            painter.scale(scale, scale)
        view_w = self.width() / scale
        view_h = self.height() / scale
        start_x = int(view_w - total_width) // 2
        # Vertical placement. Center the boxes in the available height, then only
        # push them down if connector arcs need MORE headroom than centering already
        # gives (deeply-nested arcs lift higher). A fixed headroom made every arc'd
        # pattern sit low even when its one shallow arc fit fine above a centered
        # row. No arcs -> just centered.
        centered_y = max(10, int(view_h - box_height) // 2)
        if self.connectors:
            spans_tmp = []
            for c in self.connectors:
                fp, tp = c.get('from', 0), c.get('to', 0)
                if 0 <= fp < 8 and 0 <= tp < 8:
                    spans_tmp.append((min(fp, tp), max(fp, tp)))
            max_level = 0
            for lo, hi in spans_tmp:
                lvl = sum(1 for l2, h2 in spans_tmp
                          if lo <= l2 and h2 <= hi and (l2, h2) != (lo, hi))
                max_level = max(max_level, lvl)
            # Headroom the deepest arc needs above the box tops: endpoint lift
            # (6 + level*6) + arc bulge (11) + a small top margin.
            needed_headroom = 6 + max_level * 6 + 11 + 8
            start_y = max(centered_y, needed_headroom)
        else:
            start_y = centered_y

        # Build color + style map for each digit position (0-7 -> char pos 1-8)
        position_colors = {}
        position_styles = {}
        for h in self.highlights:
            positions = h.get('positions', [])
            color = h.get('color', 'gray')
            style = (h.get('style') or 'box').lower()
            for pos in positions:
                if 0 <= pos < 8:
                    # Offset by 1 for prefix letter
                    position_colors[pos + 1] = color
                    position_styles[pos + 1] = style

        # Color mapping -- derived from the SINGLE source of truth
        # (serial_overlay.PATTERN_COLORS, including any user overrides from the
        # Overlay Colors tool), converting BGR -> QColor, so the preview always
        # matches the drawn crop with no second palette to keep in sync.
        from dollar_detective import serial_overlay
        _palette = self._palette_override or serial_overlay.PATTERN_COLORS
        color_map = {nm: QColor(bgr[2], bgr[1], bgr[0])
                     for nm, bgr in _palette.items()}

        # Remap requested color names onto the strong rotation by first-seen order
        # (same idea as serial_overlay._build_color_rotation), so preview colors are
        # contrast-strong and mutually distinct regardless of which names the pattern
        # picked. 'gray' stays muted and is never rotated.
        _rotation = serial_overlay._ROTATION
        _seen = []

        def _note(nm):
            if nm and nm not in ('gray', 'charcoal') and nm not in _seen:
                _seen.append(nm)

        for _h in self.highlights:
            _note(_h.get('color'))
        for _c in self.connectors:
            _note(_c.get('color'))
        for _gb in self.group_boxes:
            _note(_gb.get('color'))
        _rot_map = {nm: color_map[_rotation[i % len(_rotation)]]
                    for i, nm in enumerate(_seen)}

        def _resolve(nm):
            if nm in _rot_map:
                return _rot_map[nm]
            return color_map.get(nm, color_map['gray'])

        # Draw characters (prefix letter + 8 digits + suffix letter)
        font = painter.font()
        font.setPointSize(33)
        font.setBold(True)
        painter.setFont(font)

        box_rects = []  # Only store digit box rects (indices 1-8)
        for i, char in enumerate(self.serial):
            x = start_x + i * (box_width + spacing)
            rect = QRect(x, start_y, box_width, box_height)

            is_letter = (i == 0 or i == 9)  # First and last are letters

            if is_letter:
                # Letters: no box, just draw the character
                painter.setPen(QPen(digit_color))
                painter.drawText(rect, Qt.AlignCenter, char)
                box_rects.append(None)  # Placeholder for indexing
            else:
                box_rects.append(rect)

                # Background and border for each digit box
                if i in position_colors:
                    # Highlighted digit - use highlight color for border
                    hl_color = _resolve(position_colors[i])
                    style = position_styles.get(i, 'box')
                    if style in ('x', 'boxed_x'):
                        # X marks an EXCLUDED digit (box optional for 'boxed_x').
                        painter.setBrush(Qt.NoBrush)
                        painter.setPen(QPen(hl_color, 3))
                        if style == 'boxed_x':
                            painter.drawRoundedRect(rect, 5, 5)
                        r = rect.adjusted(3, 3, -3, -3)
                        painter.drawLine(r.topLeft(), r.bottomRight())
                        painter.drawLine(r.bottomLeft(), r.topRight())
                    else:
                        painter.setBrush(QBrush(bg_color.lighter(105)))
                        painter.setPen(QPen(hl_color, 3))
                        painter.drawRoundedRect(rect, 5, 5)

                # Draw digit in green
                painter.setPen(QPen(digit_color))
                painter.drawText(rect, Qt.AlignCenter, char)

        # Draw group boxes (spans multiple digits with a single box)
        # Note: digit positions 0-7 map to box_rects indices 1-8 (offset for prefix letter)
        for gb in self.group_boxes:
            from_pos = gb.get('from', 0)
            to_pos = gb.get('to', 0)
            color = gb.get('color', 'gold')
            thickness = gb.get('thickness', 3)

            if 0 <= from_pos < 8 and 0 <= to_pos < 8 and from_pos <= to_pos:
                from_rect = box_rects[from_pos + 1]  # +1 for prefix letter offset
                to_rect = box_rects[to_pos + 1]

                if from_rect and to_rect:
                    # Create spanning rectangle with some padding
                    padding = 4
                    span_rect = QRect(
                        from_rect.left() - padding,
                        from_rect.top() - padding,
                        to_rect.right() - from_rect.left() + 2 * padding,
                        from_rect.height() + 2 * padding
                    )

                    pen = QPen(_resolve(color), thickness)
                    painter.setPen(pen)
                    painter.setBrush(Qt.NoBrush)
                    painter.drawRoundedRect(span_rect, 8, 8)

        # Draw connectors (arcs above the boxes)
        # Note: digit positions 0-7 map to box_rects indices 1-8 (offset for prefix letter)
        # Stagger by nesting depth so concentric arcs (e.g. radar mirror pairs)
        # stack as clean nested curves instead of converging at their endpoints:
        # an arc that CONTAINS other arcs is lifted higher. Endpoints then float
        # slightly above the box tops (with a short stub back to the box).
        spans = []
        for conn in self.connectors:
            fp, tp = conn.get('from', 0), conn.get('to', 0)
            if 0 <= fp < 8 and 0 <= tp < 8:
                spans.append((min(fp, tp), max(fp, tp)))

        box_top = start_y - 2
        for conn in self.connectors:
            from_pos = conn.get('from', 0)
            to_pos = conn.get('to', 0)
            color = conn.get('color', 'gray')
            style = conn.get('style', 'arc')

            if 0 <= from_pos < 8 and 0 <= to_pos < 8:
                from_rect = box_rects[from_pos + 1]  # +1 for prefix letter offset
                to_rect = box_rects[to_pos + 1]

                if from_rect and to_rect:
                    lo, hi = min(from_pos, to_pos), max(from_pos, to_pos)
                    # Nesting level = how many other arcs this one contains.
                    level = sum(1 for (l2, h2) in spans
                                if lo <= l2 and h2 <= hi and (l2, h2) != (lo, hi))
                    from_x = from_rect.center().x()
                    to_x = to_rect.center().x()
                    arc_height = 11
                    # Lift endpoints by nesting level; clamp so the peak keeps a
                    # small top margin no matter how deep the nesting goes.
                    y = max(5 + arc_height, (start_y - 6) - level * 6)

                    pen = QPen(_resolve(color), 2)
                    if style == 'dashed':
                        pen.setStyle(Qt.DashLine)
                    painter.setPen(pen)

                    # Short stubs tie each lifted endpoint back down to its box top.
                    if y < box_top:
                        painter.drawLine(from_x, box_top, from_x, y)
                        painter.drawLine(to_x, box_top, to_x, y)

                    # Draw arc
                    mid_x = (from_x + to_x) // 2
                    path = QPainterPath()
                    path.moveTo(from_x, y)
                    path.quadTo(mid_x, y - arc_height, to_x, y)
                    painter.drawPath(path)

        painter.end()


class _ChooserCard(QFrame):
    """A clickable card for the pattern-creation chooser: a bold title with a
    muted one-line description. Sized to its contents (unlike a QPushButton with
    a nested layout, which clips), with a hover highlight."""

    clicked = Signal(str)

    def __init__(self, key, title, subtitle, enabled=True, parent=None):
        super().__init__(parent)
        self._key = key
        self._card_enabled = enabled
        self.setObjectName("chooserCard")
        self.setCursor(Qt.PointingHandCursor if enabled else Qt.ArrowCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setSpacing(2)
        t = QLabel(title)
        tf = t.font()
        tf.setBold(True)
        t.setFont(tf)
        if not enabled:
            t.setStyleSheet("color: gray;")
        s = QLabel(subtitle)
        s.setWordWrap(True)
        s.setStyleSheet("color: gray;")
        lay.addWidget(t)
        lay.addWidget(s)

        base = ("QFrame#chooserCard { border: 1px solid palette(mid); "
                "border-radius: 6px; }")
        if enabled:
            base += ("QFrame#chooserCard:hover { background: palette(midlight); }")
        self.setStyleSheet(base)

    def mouseReleaseEvent(self, event):
        if (self._card_enabled and event.button() == Qt.LeftButton
                and self.rect().contains(event.position().toPoint())):
            self.clicked.emit(self._key)
        super().mouseReleaseEvent(event)


class CustomPatternDialog(QDialog):
    """Dialog for adding/editing a custom pattern (simple rule or Lua script)."""

    def __init__(self, parent=None, name: str = "", defn: dict = None, script: str = None,
                 libraries=None, library: str = "user"):
        super().__init__(parent)
        self.setWindowTitle("Add Custom Pattern" if not name else "Edit Custom Pattern")
        # Low minimum so the dialog can shrink to fit short / scaled screens
        # (the real size is set by _fit_to_screen below).
        self.setMinimumSize(700, 480)

        self.original_name = name
        self.defn = defn or {}
        self.original_script = script
        self.is_lua_pattern = script is not None
        self._editing = bool(name)
        # Library choices now live in the dialog header (no upfront modal prompt).
        self._libraries = list(libraries) if libraries else ["user"]
        if "user" not in self._libraries:
            self._libraries.append("user")
        self._initial_library = library or "user"
        # Source selected via the creation chooser: 'simple'|'wizard'|'ai'|'lua'|'list'.
        # None until a card is picked (or set directly in edit mode).
        self._list_mode = ""  # 'exact'|'contains' when the list editor is active
        self._list_file_buffer = None  # raw text from a large loaded file (not shown)

        # Try to get the v3 engine for Lua support
        self.engine = None
        if HAS_V3_ENGINE:
            try:
                self.engine = PatternEngine()
            except Exception:
                pass

        # Batch testing instance variables
        self.should_match_edit: QLineEdit = None
        self.should_not_match_edit: QLineEdit = None
        self.copy_debug_btn: QPushButton = None
        self._last_batch_results: list = []
        self._last_script: str = ""

        # Wizard mode instance variables
        self._is_wizard_pattern: bool = False
        self._wizard_generated_script: str = ""
        self._wizard_examples: list = []
        self.param_widgets: dict = {}  # Will be populated by _create_wizard_tab

        # Live odds estimate (wizard tab): a debounced background sample of the
        # generated Lua, so the estimate updates as parameters change without
        # blocking the UI. _odds_gen guards against a stale thread's result
        # overwriting a newer one.
        self._odds_gen: int = 0
        self._odds_pending_script: str = ""
        self._odds_threads: list = []
        self._odds_timer = QTimer(self)
        self._odds_timer.setSingleShot(True)
        self._odds_timer.setInterval(450)
        self._odds_timer.timeout.connect(self._start_odds_estimate)

        self._setup_ui()
        if name:
            self._load_existing()

    def showEvent(self, event):
        # Size and center on the first real show. Doing it here (not via a timer
        # in __init__) keeps the window centered even when a modal runs before
        # exec() -- e.g. the Duplicate path pops the "Modify with AI" choice
        # first, which otherwise fired the old timer at (0,0) = upper-left.
        super().showEvent(event)
        if not getattr(self, '_fitted', False):
            self._fitted = True
            self._fit_to_screen()

    def _fit_to_screen(self):
        """Size the dialog to a comfortable default (never larger than the work
        area) and center it over the parent window, nudged fully on-screen so the
        bottom buttons never land under the taskbar on scaled/short screens."""
        try:
            from PySide6.QtWidgets import QApplication
            scr = self.screen() or QApplication.primaryScreen()
            ag = scr.availableGeometry()
            w = max(500, min(700, ag.width() - 40))
            h = max(440, min(800, ag.height() - 40))
            self.resize(w, h)
            # Center over the parent window if it's visible, else on the screen.
            par = self.parentWidget()
            if par is not None and par.isVisible():
                center = par.frameGeometry().center()
            else:
                center = ag.center()
            x = min(max(center.x() - self.width() // 2, ag.x()),
                    ag.x() + ag.width() - self.width())
            y = min(max(center.y() - self.height() // 2, ag.y()),
                    ag.y() + ag.height() - self.height())
            self.move(x, y)
        except Exception:
            self.resize(700, 800)

    def _setup_ui(self):
        """Setup the dialog UI with tabs."""
        layout = QVBoxLayout(self)

        # Header - pattern name and description (always visible)
        header_group = QGroupBox("Pattern Info")
        header_layout = QFormLayout(header_group)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g., MY_BIRTHDAY, CUSTOM_RADAR")
        self.name_edit.textChanged.connect(self._auto_generate_display_name)
        header_layout.addRow("Pattern Name:", self.name_edit)

        self.display_name_edit = QLineEdit()
        self.display_name_edit.setPlaceholderText("e.g., My Birthday, Custom Radar (shown in GUI)")
        header_layout.addRow("Display Name:", self.display_name_edit)

        self.desc_edit = QLineEdit()
        self.desc_edit.setPlaceholderText("Brief description of what this pattern matches")
        header_layout.addRow("Description:", self.desc_edit)

        # Optional example serials. These feed the preview's "Generate Random"
        # and are written into the Lua header as Examples: [...]. Having the field
        # here (not only in the AI tab) is what Jon was hunting for.
        self.examples_edit = QLineEdit()
        self.examples_edit.setPlaceholderText(
            "optional — matching serials, e.g. 12345678, 87654321 (helps the preview)")
        header_layout.addRow("Examples:", self.examples_edit)

        # Optional search aliases, written to the Lua header as AKA: a, b, c.
        # Purely presentation -- makes the pattern findable by other names and
        # offers them as one-click display labels in the Pattern Manager.
        self.aka_edit = QLineEdit()
        self.aka_edit.setPlaceholderText(
            "optional — other names, e.g. 3OAK, Three of a Kind, Trips (searchable)")
        header_layout.addRow("Aliases (AKA):", self.aka_edit)

        tier_layout = QHBoxLayout()
        self.tier_spin = QSpinBox()
        self.tier_spin.setRange(1, 10)
        self.tier_spin.setValue(5)
        tier_layout.addWidget(self.tier_spin)
        tier_layout.addWidget(QLabel("(1=rare/valuable, 10=common/novelty)"))
        tier_layout.addStretch()
        header_layout.addRow("Tier:", tier_layout)

        self.library_combo = QComboBox()
        self.library_combo.addItems(self._libraries)
        _li = self.library_combo.findText(self._initial_library)
        if _li < 0:  # never fall back to the first entry blindly
            _li = self.library_combo.findText('user')
        if _li >= 0:
            self.library_combo.setCurrentIndex(_li)
        header_layout.addRow("Library:", self.library_combo)

        # Catalog number (SKU). Blank = auto-assign the next free number for the
        # chosen library; set/change it to control the pattern's catalog id (used
        # for prices, labels and bundle sharing). Prefilled when editing.
        self.catalog_edit = QLineEdit()
        self.catalog_edit.setPlaceholderText("auto (leave blank to assign automatically)")
        self.catalog_edit.setToolTip(
            "Catalog number for this pattern, e.g. U-003. Leave blank to have one "
            "assigned automatically; set it to choose or change the number.")
        header_layout.addRow("Catalog:", self.catalog_edit)

        # Tab widget holds every editor. We keep its original tab indices
        # (0=Simple, 1=Wizard, 2=AI, 3=Lua, 4=Test, 5=API Docs, 6=List) because
        # the save/test logic keys off them -- but we HIDE the tab bar and drive
        # it from a creation chooser, so the user only ever sees one editor.
        self.tab_widget = QTabWidget()

        self.simple_tab = self._create_simple_tab()               # 0
        self.tab_widget.addTab(self.simple_tab, "Simple Rule")
        if HAS_V3_ENGINE:
            self.wizard_tab = self._create_wizard_tab()           # 1
            self.tab_widget.addTab(self.wizard_tab, "Pattern Wizard")
            self.ai_tab = self._create_ai_tab()                   # 2
            self.tab_widget.addTab(self.ai_tab, "AI Generate")
            self.script_tab = self._create_script_tab()           # 3
            self.tab_widget.addTab(self.script_tab, "Lua Script")
            self.test_tab = self._create_test_tab()               # 4
            self.tab_widget.addTab(self.test_tab, "Test")
            self.docs_tab = self._create_docs_tab()               # 5
            self.tab_widget.addTab(self.docs_tab, "API Docs")
            self.list_tab = self._create_list_tab()               # 6
            self.tab_widget.addTab(self.list_tab, "From a List")
            self.dates_tab = self._create_dates_tab()             # 7
            self.tab_widget.addTab(self.dates_tab, "From Dates")
        self.tab_widget.tabBar().hide()
        # A QTabWidget reserves room for its TALLEST page (the Test page), even
        # though the tab bar is hidden and only one editor is ever shown. Size it
        # by the current page only.
        self.tab_widget.currentChanged.connect(self._size_tabs_to_current)
        self._size_tabs_to_current(self.tab_widget.currentIndex())

        # Re-check the AI tab's key state whenever it's shown, so a key added in
        # Settings (via the tab's own button) takes effect on return.
        if HAS_V3_ENGINE:
            self.tab_widget.currentChanged.connect(
                lambda _i: self._update_ai_tab_state())

        # ---- Editor page: back bar + header + the (single visible) editor + footer.
        editor_page = QWidget()
        editor_layout = QVBoxLayout(editor_page)
        editor_layout.setContentsMargins(0, 0, 0, 0)

        back_bar = QHBoxLayout()
        self.back_btn = QPushButton("‹ Back")
        self.back_btn.setToolTip("Choose a different way to create this pattern")
        self.back_btn.clicked.connect(self._back_to_chooser)
        back_bar.addWidget(self.back_btn)
        self.method_title = QLabel("")
        self.method_title.setStyleSheet("font-weight: bold;")
        back_bar.addWidget(self.method_title)
        back_bar.addStretch()
        editor_layout.addLayout(back_bar)

        # Header + editor scroll together, so on a short screen (1080p with a
        # taskbar, 1366x768, 125-150% scaling) the window can shrink to the work
        # area and the OK/Cancel row below stays reachable.
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.addWidget(header_group)
        body_layout.addWidget(self.tab_widget)
        self._body_scroll = QScrollArea()
        self._body_scroll.setWidgetResizable(True)
        self._body_scroll.setFrameShape(QFrame.NoFrame)
        self._body_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._body_scroll.setWidget(body)
        editor_layout.addWidget(self._body_scroll, 1)

        button_layout = QHBoxLayout()
        self.test_toggle_btn = QPushButton("Test / Preview")
        self.test_toggle_btn.setCheckable(True)
        self.test_toggle_btn.setToolTip("Try the pattern against a serial")
        self.test_toggle_btn.toggled.connect(self._toggle_test)
        button_layout.addWidget(self.test_toggle_btn)
        if HAS_V3_ENGINE:
            validate_btn = QPushButton("Validate Script")
            validate_btn.clicked.connect(self._validate_script)
            button_layout.addWidget(validate_btn)
            self._validate_btn = validate_btn
        button_layout.addStretch()
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self._validate_and_accept)
        button_box.rejected.connect(self.reject)
        button_layout.addWidget(button_box)
        editor_layout.addLayout(button_layout)

        # ---- Chooser page (step 1): "how do you want to create this?"
        chooser_page = self._create_chooser_page()

        # ---- Outer stack: 0 = chooser, 1 = editor.
        self.outer_stack = QStackedWidget()
        self.outer_stack.addWidget(chooser_page)   # index 0
        self.outer_stack.addWidget(editor_page)     # index 1
        layout.addWidget(self.outer_stack)

        self._method = None            # current editor method key
        self._test_return_index = 3    # tab to return to when leaving Test
        self.outer_stack.setCurrentIndex(0)

    def _size_tabs_to_current(self, index: int):
        for i in range(self.tab_widget.count()):
            page = self.tab_widget.widget(i)
            pol = QSizePolicy.Preferred if i == index else QSizePolicy.Ignored
            page.setSizePolicy(pol, pol)
        self.tab_widget.updateGeometry()

    # ---- Creation chooser (step 1) ------------------------------------------

    # method key -> (tab index, title shown in the editor, whether Test applies)
    _METHOD_TABS = {
        'simple': (0, "Simple Rule", False),
        'wizard': (1, "From a Recipe", False),
        'ai':     (2, "Describe It (AI)", True),
        'lua':    (3, "Write Lua", True),
        'list':   (6, "From a List of Numbers", True),
        'dates':  (7, "From Dates", False),
    }

    def _create_chooser_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        title = QLabel("How do you want to create this pattern?")
        title.setStyleSheet("font-size: 14px; font-weight: bold;")
        v.addWidget(title)
        v.addSpacing(2)

        # Flat list, simplest first. (method, title, description)
        cards = [
            ('simple', "Simple rule",
             "A basic rule: starts with, contains, or ends with a value."),
            ('wizard', "From a recipe",
             "Pick a shape (ladder, repeater, radar…) and tweak it. No coding."),
            ('list', "From a list of numbers",
             "Paste serials; match the whole serial, or 'contains'."),
            ('dates', "From a list of dates",
             "Paste dates (birthdays, etc.); match the serials that spell them."),
            ('copy', "Start from an existing pattern",
             "Duplicate one you already have and change it."),
            ('ai', "Describe it in plain English",
             "Tell the AI what to match and it writes the pattern."),
            ('lua', "Write it myself (Lua)",
             "Advanced: write the Lua script directly."),
        ]
        for key, caption, subtitle in cards:
            enabled = True
            if key == 'ai':
                try:
                    s = get_settings()
                    enabled = bool(s.ai.anthropic_api_key) or bool(s.ai.openai_api_key)
                except Exception:
                    enabled = False
                if not enabled:
                    subtitle = "Add an AI key in Settings to enable."
            card = _ChooserCard(key, caption, subtitle, enabled)
            card.clicked.connect(self._on_chooser_card)
            v.addWidget(card)

        v.addStretch()
        foot = QHBoxLayout()
        foot.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        foot.addWidget(cancel)
        v.addLayout(foot)
        return page

    def _on_chooser_card(self, key: str):
        if key == 'copy':
            self._pick_existing_pattern()
            return
        self._goto_method(key)

    def _goto_method(self, key: str):
        """Switch to a single editor (hides the chooser)."""
        idx, title, can_test = self._METHOD_TABS[key]
        self._method = key
        if key == 'lua':
            self.is_lua_pattern = True
        self.tab_widget.setCurrentIndex(idx)
        self.method_title.setText(title)
        self.test_toggle_btn.setVisible(can_test)
        self.test_toggle_btn.setChecked(False)
        if hasattr(self, '_validate_btn'):
            self._validate_btn.setVisible(key in ('lua', 'ai', 'list'))
        self._test_return_index = idx
        self.outer_stack.setCurrentIndex(1)
        self._grow_to_fit_page()

    def _grow_to_fit_page(self):
        """If the editor page needs more height than the window has, grow the
        window -- only as far as the work area allows -- so the page doesn't get
        an outer scrollbar on top of its own text box's (e.g. Describe It (AI)
        at the default 800px). On a short screen the body still scrolls."""
        if not self.isVisible():
            return
        try:
            from PySide6.QtWidgets import QApplication
            self._body_scroll.widget().adjustSize()
            need = (self._body_scroll.widget().minimumSizeHint().height()
                    - self._body_scroll.viewport().height())
            if need <= 0:
                return
            ag = (self.screen() or QApplication.primaryScreen()).availableGeometry()
            frame_h = self.frameGeometry().height() - self.height()
            room = ag.y() + ag.height() - self.frameGeometry().bottom() - 1
            extra = min(need + 4, max(0, (ag.height() - frame_h) - self.height()))
            if extra <= 0:
                return
            self.resize(self.width(), self.height() + extra)
            if extra > room:  # keep the bottom (OK/Cancel) on screen
                self.move(self.x(), max(ag.y(), self.y() - (extra - room)))
        except Exception:
            pass

    def _back_to_chooser(self):
        self.test_toggle_btn.setChecked(False)
        self._method = None
        self.outer_stack.setCurrentIndex(0)

    def _toggle_test(self, on: bool):
        """Flip the hidden tab widget between the current editor and the Test page."""
        if on:
            # Push the current script into the Test tab's context (Lua test reads
            # self.script_edit); for AI/list the generated script is produced on
            # accept, so Test is most useful for Lua. Just show the Test page.
            self.tab_widget.setCurrentIndex(4)
            self.test_toggle_btn.setText("‹ Back to editor")
        else:
            self.tab_widget.setCurrentIndex(self._test_return_index)
            self.test_toggle_btn.setText("Test / Preview")
        self._grow_to_fit_page()  # the Test page is taller than most editors

    def _pick_existing_pattern(self):
        """'Start from an existing pattern' -> pick one, clone into the Lua editor."""
        if not (HAS_V3_ENGINE and self.engine):
            QMessageBox.information(self, "Not Available",
                                    "Duplicating requires the Lua engine.")
            return
        infos = [i for i in self.engine.lua_patterns.values() if i.script]
        if not infos:
            QMessageBox.information(self, "No Patterns", "There are no patterns to copy.")
            return
        labels = sorted(
            (f"{(i.display_name or i.name)}  [{i.name}]", i.name) for i in infos)
        choice, ok = QInputDialog.getItem(
            self, "Start From an Existing Pattern",
            "Copy and modify which pattern?",
            [lbl for lbl, _ in labels], 0, False)
        if not ok or not choice:
            return
        src_name = dict(labels)[choice]
        self.apply_existing_pattern(self.engine.lua_patterns.get(src_name))

    def apply_existing_pattern(self, info) -> bool:
        """Load an existing pattern into the editor as the basis for a new one,
        then (if an AI key is set) offer "Modify with AI" vs "Edit the Lua".

        Shared by the chooser's "Start from an existing pattern" card and the
        external Duplicate button / right-click (which skip the picker and pass
        the already-selected pattern). Returns True if an editor was opened.
        """
        if not info:
            return False
        disp = info.display_name or info.name.replace('_', ' ').title()
        self.name_edit.setText(f"{info.name}_CUSTOM")
        self.display_name_edit.setText(f"{disp} (Custom)")
        self.desc_edit.setText(f"Modified version of {info.name}")
        self.tier_spin.setValue(info.tier)
        self.script_edit.setPlainText(info.script)
        self.is_lua_pattern = True

        # If an AI key is set, let the user modify it with AI (the AI generator
        # picks up the loaded script as context) instead of editing Lua by hand.
        ai_available = False
        try:
            s = get_settings()
            ai_available = bool(s.ai.anthropic_api_key) or bool(s.ai.openai_api_key)
        except Exception:
            ai_available = False

        if ai_available:
            # Parent to the visible window: in the Duplicate path this dialog
            # isn't shown yet, so parenting the box to it would pop it top-left.
            box = QMessageBox(self.parentWidget() or self)
            box.setWindowTitle("Modify Existing Pattern")
            box.setText(f"Starting from \"{disp}\".\n\nHow do you want to change it?")
            ai_btn = box.addButton("Modify with AI", QMessageBox.AcceptRole)
            lua_btn = box.addButton("Edit the Lua", QMessageBox.ActionRole)
            box.addButton(QMessageBox.Cancel)
            box.exec()
            clicked = box.clickedButton()
            if clicked is ai_btn:
                self.ai_description_edit.setPlaceholderText(
                    "Describe what to change about this pattern "
                    "(e.g. 'also allow the run to start at position 2').")
                self.ai_status_label.setText(
                    f"Modifying \"{info.name}\" — describe your changes, then Generate.")
                self._goto_method('ai')
                return True
            if clicked is lua_btn:
                self._goto_method('lua')
                return True
            return False  # cancelled

        self._goto_method('lua')
        return True

    # ---- List editor (step 2 for the "From a list" card) --------------------

    def _create_list_tab(self) -> QWidget:
        widget = QWidget()
        v = QVBoxLayout(widget)

        form = QFormLayout()
        self.list_mode_combo = QComboBox()
        self.list_mode_combo.addItem("Whole serial is on the list", "exact")
        self.list_mode_combo.addItem("Serial contains a number from the list", "contains")
        self.list_mode_combo.currentIndexChanged.connect(self._list_mode_changed)
        form.addRow("Match type:", self.list_mode_combo)
        self.list_price_edit = QLineEdit()
        self.list_price_edit.setPlaceholderText("optional, e.g. $20-$60")
        form.addRow("Price:", self.list_price_edit)
        v.addLayout(form)

        self.list_hint = QLabel()
        self.list_hint.setWordWrap(True)
        v.addWidget(self.list_hint)

        self.list_numbers_edit = QPlainTextEdit()
        self.list_numbers_edit.textChanged.connect(self._list_text_changed)
        v.addWidget(self.list_numbers_edit)

        # Debounce the live count so a big paste doesn't re-parse on every
        # keystroke (that would freeze the dialog for a large list).
        self._list_count_timer = QTimer(self)
        self._list_count_timer.setSingleShot(True)
        self._list_count_timer.setInterval(350)
        self._list_count_timer.timeout.connect(self._do_list_count)

        row = QHBoxLayout()
        load_btn = QPushButton("Load from File...")
        load_btn.clicked.connect(self._list_load_file)
        row.addWidget(load_btn)
        clear_btn = QPushButton("Clear")
        clear_btn.setToolTip("Clear the numbers (and any loaded file)")
        clear_btn.clicked.connect(self._list_clear)
        row.addWidget(clear_btn)
        row.addStretch()
        self.list_count_label = QLabel("0 valid numbers")
        self.list_count_label.setStyleSheet("color: #666;")
        row.addWidget(self.list_count_label)
        v.addLayout(row)

        self._list_mode_changed()
        return widget

    # Above this many parsed entries we don't dump the text into the editor
    # widget (Qt chokes on millions of lines); we keep it in a buffer instead.
    _LIST_SHOW_LIMIT = 20_000
    # At/above this many entries, warn before saving (memory + first-match delay).
    _LIST_WARN_LIMIT = 100_000

    def _list_current_mode(self) -> str:
        return self.list_mode_combo.currentData() or "exact"

    def _list_source_text(self) -> str:
        """The numbers to use: a loaded-file buffer if one is held (too big to
        show), else whatever is typed in the editor."""
        buf = getattr(self, '_list_file_buffer', None)
        return buf if buf is not None else self.list_numbers_edit.toPlainText()

    def _list_mode_changed(self, *args):
        if self._list_current_mode() == "contains":
            self.list_hint.setText(
                "Paste numbers that can appear <b>anywhere</b> in the serial "
                "(e.g. years). Separate by new lines, spaces or commas:")
            self.list_numbers_edit.setPlaceholderText("1776\n1974\n2002\n...")
        else:
            self.list_hint.setText(
                "Paste <b>whole 8-digit serials</b> (shorter numbers are "
                "zero-padded). Separate by new lines, spaces or commas:")
            self.list_numbers_edit.setPlaceholderText("12345678\n87654321\n...")
        self._do_list_count()

    def _list_text_changed(self):
        # The user typed/pasted -> any loaded-file buffer no longer applies.
        if not self.list_numbers_edit.isReadOnly():
            self._list_file_buffer = None
        self._list_count_timer.start()  # debounced

    def _do_list_count(self):
        try:
            vals, _, _ = PatternEngine.normalize_serial_list(
                self._list_source_text(),
                pad=(self._list_current_mode() == "exact"))
            n = len(vals)
        except Exception:
            n = 0
        self.list_count_label.setText(f"{n:,} valid number{'s' if n != 1 else ''}")

    def _list_load_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Numbers", "", "Text/CSV (*.txt *.csv);;All Files (*)")
        if not path:
            return
        try:
            text = Path(path).read_text(encoding='utf-8', errors='replace')
        except Exception as e:
            QMessageBox.warning(self, "Could Not Read File", str(e))
            return

        vals, _, _ = PatternEngine.normalize_serial_list(
            text, pad=(self._list_current_mode() == "exact"))
        n = len(vals)
        if n > self._LIST_SHOW_LIMIT:
            # Too many to render in the widget: hold the text in a buffer and
            # show a summary instead, so the dialog stays responsive.
            self._list_file_buffer = text
            self.list_numbers_edit.blockSignals(True)
            self.list_numbers_edit.setReadOnly(True)
            self.list_numbers_edit.setPlainText(
                f"[Loaded {n:,} numbers from {Path(path).name}]\n"
                "Too many to display here — they'll be saved with the pattern.\n"
                "Use Clear to discard and enter numbers manually.")
            self.list_numbers_edit.blockSignals(False)
            self.list_count_label.setText(f"{n:,} valid numbers")
            return

        # Small enough to edit inline.
        self._list_file_buffer = None
        self.list_numbers_edit.setReadOnly(False)
        existing = self.list_numbers_edit.toPlainText()
        if existing and not existing.endswith('\n'):
            existing += '\n'
        self.list_numbers_edit.setPlainText(existing + text)

    def _list_clear(self):
        """Discard numbers and any loaded-file buffer; re-enable manual entry."""
        self._list_file_buffer = None
        self.list_numbers_edit.setReadOnly(False)
        self.list_numbers_edit.clear()  # fires _list_text_changed -> recount
        self.list_numbers_edit.setFocus()

    # ---- Dates editor ("From a list of dates" card) -------------------------

    def _create_dates_tab(self) -> QWidget:
        widget = QWidget()
        v = QVBoxLayout(widget)

        form = QFormLayout()
        self.dates_input_combo = QComboBox()
        self.dates_input_combo.addItem("Month / Day / Year (US)", "MDY")
        self.dates_input_combo.addItem("Day / Month / Year", "DMY")
        self.dates_input_combo.addItem("Year / Month / Day", "YMD")
        self.dates_input_combo.currentIndexChanged.connect(self._dates_changed)
        form.addRow("I'm typing dates as:", self.dates_input_combo)
        self.dates_price_edit = QLineEdit()
        self.dates_price_edit.setPlaceholderText("optional, e.g. $20-$60")
        form.addRow("Price:", self.dates_price_edit)
        v.addLayout(form)

        fmt_box = QGroupBox("Match the serials that spell each date, in these formats")
        fl = QHBoxLayout(fmt_box)
        self.date_fmt_checks = {}
        for key, label in (("MDY", "M/D/Y  (MMDDYYYY)"),
                           ("DMY", "D/M/Y  (DDMMYYYY)"),
                           ("YMD", "Y/M/D  (YYYYMMDD)")):
            cb = QCheckBox(label)
            cb.setChecked(True)
            cb.stateChanged.connect(self._dates_changed)
            self.date_fmt_checks[key] = cb
            fl.addWidget(cb)
        v.addWidget(fmt_box)

        v.addWidget(QLabel("Paste one date per line (e.g. 11/22/1975):"))
        self.dates_edit = QPlainTextEdit()
        self.dates_edit.setPlaceholderText("11/22/1975\n07/04/1976\n12/25/2000")
        self.dates_edit.textChanged.connect(lambda: self._dates_count_timer.start())
        v.addWidget(self.dates_edit)

        self._dates_count_timer = QTimer(self)
        self._dates_count_timer.setSingleShot(True)
        self._dates_count_timer.setInterval(350)
        self._dates_count_timer.timeout.connect(self._dates_update_count)

        row = QHBoxLayout()
        load_btn = QPushButton("Load from File...")
        load_btn.clicked.connect(self._dates_load_file)
        row.addWidget(load_btn)
        row.addStretch()
        self.dates_count_label = QLabel("0 dates")
        self.dates_count_label.setStyleSheet("color: #666;")
        row.addWidget(self.dates_count_label)
        v.addLayout(row)
        return widget

    def _dates_input_order(self) -> str:
        return self.dates_input_combo.currentData() or "MDY"

    def _dates_formats(self) -> list:
        return [k for k, cb in self.date_fmt_checks.items() if cb.isChecked()]

    def _dates_computed_serials(self):
        """(serials, valid_dates, skipped) from the dates box + chosen formats."""
        return PatternEngine.dates_to_serials(
            self.dates_edit.toPlainText(), self._dates_formats(),
            self._dates_input_order())

    def _dates_changed(self, *args):
        self._dates_update_count()

    def _dates_update_count(self):
        try:
            serials, valid, skipped = self._dates_computed_serials()
        except Exception:
            serials, valid, skipped = [], 0, 0
        msg = (f"{valid:,} date{'s' if valid != 1 else ''} "
               f"→ {len(serials):,} serial{'s' if len(serials) != 1 else ''}")
        if skipped:
            msg += f"  ({skipped} skipped)"
        self.dates_count_label.setText(msg)

    def _dates_load_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Dates", "", "Text/CSV (*.txt *.csv);;All Files (*)")
        if not path:
            return
        try:
            text = Path(path).read_text(encoding='utf-8', errors='replace')
        except Exception as e:
            QMessageBox.warning(self, "Could Not Read File", str(e))
            return
        existing = self.dates_edit.toPlainText()
        if existing and not existing.endswith('\n'):
            existing += '\n'
        self.dates_edit.setPlainText(existing + text)

    def get_library(self) -> str:
        return self.library_combo.currentText()

    def get_catalog(self) -> str:
        """User-entered catalog number ('' = auto-assign)."""
        return self.catalog_edit.text().strip()

    def set_catalog(self, value: str):
        self.catalog_edit.setText(value or "")

    def _create_simple_tab(self) -> QWidget:
        """Create the simple rules tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        form = QFormLayout()

        # Rule type
        self.rule_type = QComboBox()
        self.rule_type.addItems([
            "contains", "starts_with", "ends_with", "regex",
            "baseline_variance_min", "baseline_variance_max"
        ])
        self.rule_type.currentTextChanged.connect(self._update_hint)
        form.addRow("Rule Type:", self.rule_type)

        # Value
        self.value_edit = QLineEdit()
        self.value_edit.setPlaceholderText("e.g., 0704 for July 4th")
        form.addRow("Value:", self.value_edit)

        # Hint
        self.hint_label = QLabel()
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color: gray; font-style: italic;")
        self._update_hint()
        form.addRow("", self.hint_label)

        layout.addLayout(form)
        layout.addStretch()

        return widget

    def _create_wizard_tab(self) -> QWidget:
        """Create the Pattern Wizard tab for recipe-based pattern creation."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Recipe selector
        recipe_group = QGroupBox("Recipe Type")
        recipe_layout = QVBoxLayout(recipe_group)

        self.recipe_combo = QComboBox()
        self.recipes = get_all_recipes()
        for recipe in self.recipes:
            self.recipe_combo.addItem(recipe.display_name)
        self.recipe_combo.currentIndexChanged.connect(self._on_recipe_changed)
        recipe_layout.addWidget(self.recipe_combo)

        # Recipe description
        self.recipe_desc_label = QLabel()
        self.recipe_desc_label.setWordWrap(True)
        self.recipe_desc_label.setStyleSheet("color: gray; font-style: italic;")
        recipe_layout.addWidget(self.recipe_desc_label)

        layout.addWidget(recipe_group)

        # Parameters section (dynamic)
        self.params_group = QGroupBox("Parameters")
        self.params_layout = QVBoxLayout(self.params_group)
        self.param_widgets = {}  # name -> widget

        layout.addWidget(self.params_group)

        # Visualization options
        viz_group = QGroupBox("Visualization")
        viz_layout = QFormLayout(viz_group)

        self.wizard_color_combo = QComboBox()
        self.wizard_color_combo.addItems([
            "cyan", "orange", "blue", "purple", "coral",
            "gold", "salmon", "magenta", "yellow", "teal", "red", "gray"
        ])
        self.wizard_color_combo.currentTextChanged.connect(self._on_wizard_param_changed)
        viz_layout.addRow("Highlight color:", self.wizard_color_combo)

        layout.addWidget(viz_group)

        # Live preview
        preview_group = QGroupBox("Live Preview")
        preview_layout = QVBoxLayout(preview_group)

        # Example serials
        self.wizard_examples_label = QLabel("Matching examples will appear here")
        self.wizard_examples_label.setWordWrap(True)
        preview_layout.addWidget(self.wizard_examples_label)

        # Digit preview widget
        self.wizard_preview = DigitPreviewWidget()
        self.wizard_preview.setMinimumHeight(100)
        preview_layout.addWidget(self.wizard_preview)

        # Preview message
        self.wizard_preview_message = QLabel("")
        self.wizard_preview_message.setWordWrap(True)
        self.wizard_preview_message.setStyleSheet("color: #666; font-style: italic;")
        preview_layout.addWidget(self.wizard_preview_message)

        # Live odds estimate (sampled; the exact figure is baked on save/with
        # the compute_rarity tool). Updates as parameters change.
        self.wizard_odds_label = QLabel("")
        self.wizard_odds_label.setWordWrap(True)
        self.wizard_odds_label.setStyleSheet("color: #666; font-style: italic;")
        preview_layout.addWidget(self.wizard_odds_label)

        layout.addWidget(preview_group)

        # Generated code section (collapsible)
        self.code_group = QGroupBox("Generated Lua Code")
        self.code_group.setCheckable(True)
        self.code_group.setChecked(False)
        code_layout = QVBoxLayout(self.code_group)

        self.wizard_code_preview = QPlainTextEdit()
        self.wizard_code_preview.setReadOnly(True)
        self.wizard_code_preview.setMaximumHeight(200)
        font = QFont()
        font.setFamilies(["Consolas", "Menlo", "Monaco", "DejaVu Sans Mono", "Courier New"])
        font.setPointSize(10)
        self.wizard_code_preview.setFont(font)
        code_layout.addWidget(self.wizard_code_preview)

        # Connect checkbox to show/hide content
        self.code_group.toggled.connect(self._on_code_group_toggled)

        layout.addWidget(self.code_group)

        # Initialize with first recipe
        self._on_recipe_changed(0)

        # The wizard has several stacked groups (recipe / params / visualization
        # / live preview / generated code). On a short or display-scaled dialog
        # they don't all fit, and without scrolling the tall digit preview would
        # overflow onto the message/odds labels below it. Wrap in a scroll area
        # so the content keeps its natural height and never overlaps.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(widget)
        return scroll

    def _on_code_group_toggled(self, checked: bool):
        """Show/hide generated code content."""
        self.wizard_code_preview.setVisible(checked)
        if checked:
            self._update_wizard_preview()

    def _on_recipe_changed(self, index: int):
        """Handle recipe type change."""
        if index < 0 or index >= len(self.recipes):
            return

        recipe = self.recipes[index]
        self.recipe_desc_label.setText(recipe.description)

        # Clear existing parameter widgets
        while self.params_layout.count():
            item = self.params_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                self._clear_layout(item.layout())

        self.param_widgets = {}

        # Create widgets for each parameter
        for param_def in recipe.get_parameter_definitions():
            self._create_param_widget(param_def)

        # Update preview
        self._update_wizard_preview()

    def _clear_layout(self, layout):
        """Recursively clear a layout."""
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                self._clear_layout(item.layout())

    def _create_param_widget(self, param_def: ParameterDef):
        """Create a widget for a parameter definition."""
        row_layout = QHBoxLayout()

        label = QLabel(param_def.label + ":")
        label.setMinimumWidth(120)
        row_layout.addWidget(label)

        if param_def.widget_type == "dropdown":
            widget = QComboBox()
            widget.addItems(param_def.options)
            if param_def.default:
                idx = widget.findText(str(param_def.default))
                if idx >= 0:
                    widget.setCurrentIndex(idx)
            widget.currentTextChanged.connect(self._on_wizard_param_changed)
            self.param_widgets[param_def.name] = widget
            row_layout.addWidget(widget)

        elif param_def.widget_type == "spinbox":
            widget = QSpinBox()
            if param_def.min_value is not None:
                widget.setMinimum(param_def.min_value)
            if param_def.max_value is not None:
                widget.setMaximum(param_def.max_value)
            if param_def.default is not None:
                widget.setValue(param_def.default)
            widget.valueChanged.connect(self._on_wizard_param_changed)
            self.param_widgets[param_def.name] = widget
            row_layout.addWidget(widget)

        elif param_def.widget_type == "text":
            widget = QLineEdit()
            if param_def.default is not None:
                widget.setText(str(param_def.default))
            if param_def.description:
                widget.setPlaceholderText(param_def.description)
            widget.textChanged.connect(self._on_wizard_param_changed)
            self.param_widgets[param_def.name] = widget
            row_layout.addWidget(widget)

        elif param_def.widget_type == "checkbox_group":
            # Create a horizontal layout with checkboxes
            check_layout = QVBoxLayout()

            # First row: checkboxes for each option
            checkbox_row = QHBoxLayout()
            checkboxes = {}
            for opt in param_def.options:
                cb = QCheckBox(opt)
                if param_def.default and opt in param_def.default:
                    cb.setChecked(True)
                cb.stateChanged.connect(self._on_wizard_param_changed)
                checkbox_row.addWidget(cb)
                checkboxes[opt] = cb
            check_layout.addLayout(checkbox_row)

            # Second row: preset buttons
            preset_row = QHBoxLayout()
            presets = {
                "Binary (0,1)": ["0", "1"],
                "Flipper (0,1,6,8,9)": ["0", "1", "6", "8", "9"],
                "Evens (0,2,4,6,8)": ["0", "2", "4", "6", "8"],
                "Odds (1,3,5,7,9)": ["1", "3", "5", "7", "9"],
            }
            for preset_name, preset_digits in presets.items():
                btn = QPushButton(preset_name.split(" ")[0])  # Just "Binary", "Flipper", etc.
                btn.setMaximumWidth(70)
                btn.clicked.connect(
                    lambda checked, cbs=checkboxes, digits=preset_digits:
                    self._apply_digit_preset(cbs, digits)
                )
                preset_row.addWidget(btn)
            preset_row.addStretch()
            check_layout.addLayout(preset_row)

            self.param_widgets[param_def.name] = checkboxes
            row_layout.addLayout(check_layout)

        elif param_def.widget_type == "radio":
            # Create radio buttons
            radio_layout = QHBoxLayout()
            from PySide6.QtWidgets import QButtonGroup, QRadioButton
            group = QButtonGroup(self)
            radios = {}
            for i, opt in enumerate(param_def.options):
                rb = QRadioButton(opt)
                if param_def.default and opt == param_def.default:
                    rb.setChecked(True)
                elif i == 0 and not param_def.default:
                    rb.setChecked(True)
                rb.toggled.connect(self._on_wizard_param_changed)
                group.addButton(rb)
                radio_layout.addWidget(rb)
                radios[opt] = rb
            self.param_widgets[param_def.name] = radios
            row_layout.addLayout(radio_layout)

        row_layout.addStretch()

        # Add description as tooltip on the label
        if param_def.description:
            label.setToolTip(param_def.description)

        self.params_layout.addLayout(row_layout)

    def _apply_digit_preset(self, checkboxes: dict, digits: list):
        """Apply a digit preset to checkboxes."""
        for digit, cb in checkboxes.items():
            cb.setChecked(digit in digits)

    def _on_wizard_param_changed(self, *args):
        """Handle parameter change in wizard."""
        self._update_wizard_preview()

    def _get_wizard_params(self) -> dict:
        """Get current parameter values from wizard widgets."""
        params = {}
        for name, widget in self.param_widgets.items():
            if isinstance(widget, QComboBox):
                params[name] = widget.currentText()
            elif isinstance(widget, QSpinBox):
                params[name] = widget.value()
            elif isinstance(widget, QLineEdit):
                params[name] = widget.text()
            elif isinstance(widget, dict):
                # Checkbox group or radio group
                first_widget = next(iter(widget.values()))
                if isinstance(first_widget, QCheckBox):
                    # Checkbox group - return list of checked values
                    params[name] = [k for k, cb in widget.items() if cb.isChecked()]
                else:
                    # Radio group - return selected value
                    for k, rb in widget.items():
                        if rb.isChecked():
                            params[name] = k
                            break
        return params

    def _get_current_recipe(self):
        """Get the currently selected recipe."""
        index = self.recipe_combo.currentIndex()
        if 0 <= index < len(self.recipes):
            return self.recipes[index]
        return None

    def _update_wizard_preview(self):
        """Update the wizard preview with current settings."""
        recipe = self._get_current_recipe()
        if not recipe:
            return

        params = self._get_wizard_params()
        color = self.wizard_color_combo.currentText()

        # Generate examples
        try:
            examples = recipe.generate_examples(params)
            if examples:
                self.wizard_examples_label.setText("Examples: " + ", ".join(examples[:5]))

                # Show first example in preview
                test_serial = examples[0]

                # Generate Lua and test it
                pattern_name = self.name_edit.text().strip().upper().replace(' ', '_') or "WIZARD_PATTERN"
                description = self.desc_edit.text().strip() or recipe.description
                tier = self.tier_spin.value()

                lua_code = recipe.generate_lua(params, pattern_name, description, tier, color)

                # Update code preview
                self.wizard_code_preview.setPlainText(lua_code)

                # Queue a live odds estimate for the generated Lua (debounced,
                # runs off-thread). Show a transient note until it lands.
                self._odds_pending_script = lua_code
                if hasattr(self, "wizard_odds_label"):
                    self.wizard_odds_label.setText("Estimating odds…")
                    self.wizard_odds_label.setStyleSheet("color: #666; font-style: italic;")
                    self._odds_timer.start()

                # Test the pattern
                if self.engine:
                    try:
                        result = self.engine.test_script(lua_code, f"A{test_serial}B")
                        # DigitPreviewWidget takes serial / highlights / group
                        # boxes as SEPARATE calls (set_serial is serial-only);
                        # the old 4-arg set_serial raised and the preview showed
                        # "Error: ..." instead of the match.
                        self.wizard_preview.set_serial(test_serial)
                        if result and result.matched:
                            self.wizard_preview.set_highlights(
                                result.highlights or [], result.connectors or [])
                            self.wizard_preview.set_group_boxes(result.group_boxes or [])
                            self.wizard_preview_message.setText(result.message or 'Pattern matched')
                            self.wizard_preview_message.setStyleSheet("color: #2e7d32; font-weight: bold;")
                        else:
                            self.wizard_preview.set_highlights([], [])
                            self.wizard_preview.set_group_boxes([])
                            self.wizard_preview_message.setText("Pattern did not match (check parameters)")
                            self.wizard_preview_message.setStyleSheet("color: #d32f2f;")
                    except Exception as e:
                        self.wizard_preview.set_serial(test_serial)
                        self.wizard_preview.set_highlights([], [])
                        self.wizard_preview.set_group_boxes([])
                        self.wizard_preview_message.setText(f"Error: {str(e)[:50]}")
                        self.wizard_preview_message.setStyleSheet("color: #d32f2f;")
            else:
                self.wizard_examples_label.setText("No examples could be generated")
                self.wizard_preview_message.setText("")
                self._clear_odds_estimate()
        except Exception as e:
            self.wizard_examples_label.setText(f"Error: {str(e)[:50]}")
            self.wizard_preview_message.setText("")
            self._clear_odds_estimate()

    def _clear_odds_estimate(self):
        """Blank the live odds estimate and cancel any pending/in-flight run."""
        self._odds_pending_script = ""
        self._odds_gen += 1  # invalidate any running thread's result
        self._odds_timer.stop()
        if hasattr(self, "wizard_odds_label"):
            self.wizard_odds_label.setText("")

    def _start_odds_estimate(self):
        """Kick off a background odds sample for the latest generated Lua."""
        script = getattr(self, "_odds_pending_script", "")
        if not script:
            return
        self._odds_gen += 1
        gen = self._odds_gen
        helpers = None
        try:
            if self.engine is not None:
                helpers = self.engine.patterns_dir / "lib" / "helpers.lua"
        except Exception:
            helpers = None
        thread = OddsEstimateThread(gen, script, helpers, parent=self)
        thread.done.connect(self._on_odds_estimated)
        # Keep a reference until it finishes (else a running QThread can be GC'd);
        # prune finished threads as we go.
        self._odds_threads = [t for t in self._odds_threads if t.isRunning()]
        self._odds_threads.append(thread)
        thread.finished.connect(lambda t=thread: self._odds_threads.remove(t)
                                if t in self._odds_threads else None)
        thread.start()

    def _on_odds_estimated(self, gen: int, result: object):
        """Apply a finished estimate, unless a newer one has superseded it."""
        if gen != self._odds_gen or not hasattr(self, "wizard_odds_label"):
            return
        from dollar_detective import rarity_estimate
        self.wizard_odds_label.setText(rarity_estimate.format_estimate(result))
        if not result.get("estimable", False) or result.get("error"):
            color = "#666"          # not auto-computable / failed
        elif result.get("hits", 0) == 0 or not result.get("reliable", True):
            color = "#c07a2b"       # too rare to sample reliably
        else:
            color = "#2e7d32"       # good estimate
        self.wizard_odds_label.setStyleSheet(f"color: {color}; font-weight: bold;")

    def done(self, r):
        """Finish any in-flight odds sample before teardown so a background
        QThread never outlives the dialog (which would warn/crash)."""
        try:
            self._odds_timer.stop()
            self._odds_gen += 1
            for t in list(self._odds_threads):
                if t.isRunning():
                    t.wait(2000)
        except Exception:
            pass
        super().done(r)

    def _create_ai_tab(self) -> QWidget:
        """Create the AI Generate tab for AI-assisted pattern creation."""
        widget = QWidget()
        outer = QVBoxLayout(widget)

        # Setup notice shown when no API key is configured; the real controls
        # stay hidden until the user adds an Anthropic or OpenAI key.
        self.ai_setup_notice = self._build_ai_setup_notice()
        outer.addWidget(self.ai_setup_notice)

        # All AI controls live in this container so they can be hidden as a unit.
        self.ai_content = QWidget()
        layout = QVBoxLayout(self.ai_content)
        layout.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.ai_content)

        # Description input
        desc_group = QGroupBox("Describe Your Pattern")
        desc_layout = QVBoxLayout(desc_group)

        desc_hint = QLabel("Describe the pattern you want to create in plain English:")
        desc_hint.setStyleSheet("color: gray;")
        desc_layout.addWidget(desc_hint)

        self.ai_description_edit = QTextEdit()
        self.ai_description_edit.setPlaceholderText(
            "Example: Find serials where there are exactly 3 pairs of consecutive identical digits "
            "(like 11, 22, 33) anywhere in the serial, but not 4 pairs."
        )
        self.ai_description_edit.setMaximumHeight(100)
        desc_layout.addWidget(self.ai_description_edit)

        layout.addWidget(desc_group)

        # Optional examples
        examples_group = QGroupBox("Optional: Provide Examples")
        examples_layout = QFormLayout(examples_group)

        self.ai_should_match_edit = QLineEdit()
        self.ai_should_match_edit.setPlaceholderText("11223456, 00112345, 12334455")
        examples_layout.addRow("Should match:", self.ai_should_match_edit)

        self.ai_should_not_match_edit = QLineEdit()
        self.ai_should_not_match_edit.setPlaceholderText("11223344, 12345678, 00000000")
        examples_layout.addRow("Should NOT match:", self.ai_should_not_match_edit)

        layout.addWidget(examples_group)

        # Generate button and provider selection
        generate_layout = QHBoxLayout()

        self.ai_generate_btn = QPushButton("Generate Pattern")
        self.ai_generate_btn.setMinimumHeight(35)
        self.ai_generate_btn.clicked.connect(self._on_ai_generate)
        generate_layout.addWidget(self.ai_generate_btn)

        generate_layout.addWidget(QLabel("using"))

        self.ai_provider_combo = QComboBox()
        self.ai_provider_combo.setMinimumWidth(150)
        self._populate_ai_provider_combo()
        generate_layout.addWidget(self.ai_provider_combo)

        generate_layout.addStretch()

        self.ai_status_label = QLabel("")
        self.ai_status_label.setStyleSheet("color: gray;")
        generate_layout.addWidget(self.ai_status_label)

        layout.addLayout(generate_layout)

        # Generated code preview
        code_group = QGroupBox("Generated Code")
        code_layout = QVBoxLayout(code_group)

        self.ai_code_preview = QPlainTextEdit()
        self.ai_code_preview.setReadOnly(True)
        font = QFont()
        font.setFamilies(["Consolas", "Menlo", "Monaco", "DejaVu Sans Mono", "Courier New"])
        font.setPointSize(10)
        self.ai_code_preview.setFont(font)
        self.ai_code_preview.setPlaceholderText("Generated Lua code will appear here...")
        code_layout.addWidget(self.ai_code_preview)

        # Action buttons
        action_layout = QHBoxLayout()

        self.ai_use_code_btn = QPushButton("Use This Code")
        self.ai_use_code_btn.setToolTip("Copy the generated code to the Lua Script tab")
        self.ai_use_code_btn.setEnabled(False)
        self.ai_use_code_btn.clicked.connect(self._on_ai_use_code)
        action_layout.addWidget(self.ai_use_code_btn)

        self.ai_test_code_btn = QPushButton("Test Code")
        self.ai_test_code_btn.setToolTip("Switch to the Test tab to test the generated code")
        self.ai_test_code_btn.setEnabled(False)
        self.ai_test_code_btn.clicked.connect(self._on_ai_test_code)
        action_layout.addWidget(self.ai_test_code_btn)

        action_layout.addStretch()

        code_layout.addLayout(action_layout)
        layout.addWidget(code_group)

        # Configuration hint
        config_hint = QLabel("Configure API keys in Settings → AI tab")
        config_hint.setStyleSheet("color: gray; font-size: 10px;")
        layout.addWidget(config_hint)

        # Show either the controls or the setup notice depending on keys.
        self._update_ai_tab_state()
        return widget

    def _build_ai_setup_notice(self) -> QWidget:
        """The 'add an API key first' panel for the AI Generate tab."""
        box = QWidget()
        v = QVBoxLayout(box)
        v.addStretch()
        title = QLabel("AI pattern generation needs an API key")
        title.setStyleSheet("font-size: 15px; font-weight: bold;")
        title.setAlignment(Qt.AlignCenter)
        v.addWidget(title)
        msg = QLabel(
            "Add an <b>Anthropic</b> or <b>OpenAI</b> API key to describe a "
            "pattern in plain English and have the Lua written for you.")
        msg.setWordWrap(True)
        msg.setAlignment(Qt.AlignCenter)
        msg.setStyleSheet("color: gray;")
        v.addWidget(msg)
        row = QHBoxLayout()
        row.addStretch()
        self.ai_open_settings_btn = QPushButton("Open AI Settings…")
        self.ai_open_settings_btn.clicked.connect(self._open_ai_settings)
        row.addWidget(self.ai_open_settings_btn)
        row.addStretch()
        v.addLayout(row)
        v.addStretch()
        return box

    def _update_ai_tab_state(self):
        """Show the AI controls only when at least one API key is configured;
        otherwise show the setup notice."""
        try:
            from dollar_detective.settings_manager import get_settings
            s = get_settings()
            has_key = bool(s.ai.anthropic_api_key) or bool(s.ai.openai_api_key)
        except Exception:
            has_key = False
        if hasattr(self, "ai_setup_notice"):
            self.ai_setup_notice.setVisible(not has_key)
        if hasattr(self, "ai_content"):
            self.ai_content.setVisible(has_key)
        if has_key and hasattr(self, "ai_provider_combo"):
            self._populate_ai_provider_combo()

    def _open_ai_settings(self):
        """Open the Settings dialog so the user can add an API key, then
        re-evaluate the AI tab."""
        try:
            from dollar_detective.settings_manager import get_settings
            from .settings_dialog import SettingsDialog
            dlg = SettingsDialog(get_settings(), self, initial_tab="AI")
            if dlg.exec():
                get_settings().save()
        except Exception:
            QMessageBox.information(
                self, "AI Settings",
                "Open Settings → AI and add your Anthropic or OpenAI API key, "
                "then return to this tab.")
        self._update_ai_tab_state()

    def _populate_ai_provider_combo(self):
        """Populate the AI provider combo with configured providers."""
        from dollar_detective.settings_manager import get_settings

        settings = get_settings()
        self.ai_provider_combo.clear()

        # Add providers that have API keys configured
        has_anthropic = bool(settings.ai.anthropic_api_key)
        has_openai = bool(settings.ai.openai_api_key)

        if has_anthropic:
            self.ai_provider_combo.addItem("Anthropic (Claude)", "anthropic")
        if has_openai:
            self.ai_provider_combo.addItem("OpenAI (GPT)", "openai")

        if not has_anthropic and not has_openai:
            self.ai_provider_combo.addItem("(No API keys configured)", "")
            self.ai_generate_btn.setEnabled(False)
        else:
            self.ai_generate_btn.setEnabled(True)
            # Select the default provider from settings if available
            if settings.ai.provider:
                idx = self.ai_provider_combo.findData(settings.ai.provider)
                if idx >= 0:
                    self.ai_provider_combo.setCurrentIndex(idx)

    def _on_ai_generate(self):
        """Handle AI generate button click."""
        from dollar_detective.settings_manager import get_settings

        settings = get_settings()

        # Get selected provider from combo
        provider = self.ai_provider_combo.currentData()

        # Check if AI is configured
        if not provider:
            QMessageBox.warning(
                self,
                "AI Not Configured",
                "Please configure at least one API key in Settings → AI tab first."
            )
            return

        # Get the API key for the selected provider
        if provider == "anthropic":
            api_key = settings.ai.anthropic_api_key
        elif provider == "openai":
            api_key = settings.ai.openai_api_key
        else:
            api_key = ""

        if not api_key:
            QMessageBox.warning(
                self,
                "API Key Missing",
                f"Please enter your {provider.title()} API key in Settings → AI tab."
            )
            return

        description = self.ai_description_edit.toPlainText().strip()
        if not description:
            QMessageBox.warning(
                self,
                "Description Required",
                "Please enter a description of the pattern you want to create."
            )
            return

        # Parse examples
        should_match = self._parse_example_serials(self.ai_should_match_edit.text())
        should_not_match = self._parse_example_serials(self.ai_should_not_match_edit.text())

        # Get suggested pattern name from header
        pattern_name = self.name_edit.text().strip().upper().replace(' ', '_')

        # Determine model
        if provider == "anthropic":
            model = settings.ai.anthropic_model
        else:
            model = settings.ai.openai_model

        # Create generator
        generator = AIPatternGenerator(
            provider=provider,
            api_key=api_key,
            model=model
        )

        # Update UI
        self.ai_generate_btn.setEnabled(False)
        self.ai_status_label.setText("Generating...")
        self.ai_status_label.setStyleSheet("color: blue;")
        self.ai_code_preview.setPlainText("")
        self.ai_use_code_btn.setEnabled(False)
        self.ai_test_code_btn.setEnabled(False)

        # Force UI update
        QApplication.processEvents()

        # Generate
        def progress_callback(msg):
            self.ai_status_label.setText(msg)
            QApplication.processEvents()

        # If the script editor already holds a pattern, pass it so a request like
        # "change this to X" edits the current script instead of starting over.
        current_script = ""
        try:
            current_script = self.script_edit.toPlainText().strip()
        except Exception:
            pass

        result = generator.generate(
            description=description,
            should_match=should_match,
            should_not_match=should_not_match,
            pattern_name=pattern_name,
            current_script=current_script,
            progress_callback=progress_callback
        )

        self.ai_generate_btn.setEnabled(True)

        if result.success:
            self.ai_code_preview.setPlainText(result.lua_code)
            self.ai_status_label.setText("✓ Generated successfully")
            self.ai_status_label.setStyleSheet("color: green;")
            self.ai_use_code_btn.setEnabled(True)
            self.ai_test_code_btn.setEnabled(True)

            # Store for later use
            self._ai_generated_code = result.lua_code
        else:
            self.ai_status_label.setText(f"✗ {result.error}")
            self.ai_status_label.setStyleSheet("color: red;")

            if result.raw_response:
                # Show raw response for debugging
                self.ai_code_preview.setPlainText(
                    f"-- Error: {result.error}\n"
                    f"-- Raw response:\n{result.raw_response}"
                )

    def _on_ai_use_code(self):
        """Copy generated code to Lua Script tab and prefill Pattern Info from header."""
        if hasattr(self, '_ai_generated_code') and self._ai_generated_code:
            code = self._ai_generated_code

            # Parse header and prefill Pattern Info fields
            self._prefill_from_header(code)

            # Copy code to script editor
            self.script_edit.setPlainText(code)

            # Switch to Lua Script tab (index 3, after AI Generate)
            self.tab_widget.setCurrentIndex(3)
            self.ai_status_label.setText("Code copied to Lua Script tab")

    def _prefill_from_header(self, code: str):
        """Parse Lua script header and prefill Pattern Info fields."""
        # Extract header block
        if '--[[' not in code or '--]]' not in code:
            return

        header_start = code.find('--[[')
        header_end = code.find('--]]')
        if header_start < 0 or header_end < 0:
            return

        header = code[header_start:header_end]

        # Parse Pattern name
        pattern_match = re.search(r'Pattern:\s*(.+)', header)
        if pattern_match:
            pattern_name = pattern_match.group(1).strip()
            # Only set if the field is empty or has placeholder
            if not self.name_edit.text().strip():
                self.name_edit.setText(pattern_name)

        # Parse DisplayName
        display_match = re.search(r'DisplayName:\s*(.+)', header)
        if display_match:
            display_name = display_match.group(1).strip()
            self.display_name_edit.setText(display_name)

        # Parse Description
        desc_match = re.search(r'Description:\s*(.+)', header)
        if desc_match:
            description = desc_match.group(1).strip()
            self.desc_edit.setText(description)

        # Parse Tier
        tier_match = re.search(r'Tier:\s*(\d+)', header)
        if tier_match:
            try:
                tier = int(tier_match.group(1))
                if 1 <= tier <= 10:
                    self.tier_spin.setValue(tier)
            except ValueError:
                pass

        # Parse AKA aliases (comma-separated)
        aka = self._extract_aka_from_header(header)
        if aka:
            self.aka_edit.setText(', '.join(aka))

    def _extract_examples_from_header(self, code: str) -> list:
        """Extract Examples list from Lua script header."""
        import json
        import re

        # Find header block
        header_start = code.find('--[[')
        header_end = code.find('--]]')
        if header_start < 0 or header_end < 0:
            return []

        header = code[header_start:header_end]

        # Look for Examples: line
        examples_match = re.search(r'Examples:\s*(\[.+?\])', header)
        if examples_match:
            try:
                return json.loads(examples_match.group(1))
            except json.JSONDecodeError:
                pass

        return []

    def _on_ai_test_code(self):
        """Copy code to Lua Script tab and switch to Test tab."""
        if hasattr(self, '_ai_generated_code') and self._ai_generated_code:
            # Prefill Pattern Info from header
            self._prefill_from_header(self._ai_generated_code)

            # Copy to script editor
            self.script_edit.setPlainText(self._ai_generated_code)

            # Switch to Test tab (index 4)
            self.tab_widget.setCurrentIndex(4)

    def _parse_example_serials(self, text: str) -> list[str]:
        """Parse comma-separated serial numbers."""
        serials = []
        for entry in text.strip().split(','):
            entry = entry.strip()
            if not entry:
                continue
            # Extract digits only
            digits = ''.join(c for c in entry if c.isdigit())
            if len(digits) == 8:
                serials.append(digits)
            elif len(digits) == 10 and len(entry) >= 10:
                # Full serial like A12345678B - extract middle 8
                serials.append(digits[:8] if entry[0].isalpha() else digits[-8:])
        return serials

    def _create_script_tab(self) -> QWidget:
        """Create the Lua script editor tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Toolbar
        toolbar = QHBoxLayout()

        format_btn = QPushButton("Format")
        format_btn.clicked.connect(self._format_script)
        toolbar.addWidget(format_btn)

        template_combo = QComboBox()
        template_combo.addItem("-- Select Template --")
        template_combo.addItem("Basic Match")
        template_combo.addItem("Palindrome Check")
        template_combo.addItem("Run Detection")
        template_combo.addItem("Digit Count")
        template_combo.currentTextChanged.connect(self._insert_template)
        toolbar.addWidget(template_combo)

        toolbar.addStretch()

        # External-AI route: copy a full prompt (API docs + helpers + this script)
        # into ChatGPT/Claude, get Lua back, paste it below. Also a docs viewer.
        copy_ai_btn = QPushButton("Copy for AI")
        copy_ai_btn.setToolTip(
            "Copy a complete prompt (API docs + this script) to paste into "
            "ChatGPT/Claude, then paste its Lua back here")
        copy_ai_btn.clicked.connect(self._copy_for_ai_prompt)
        toolbar.addWidget(copy_ai_btn)

        api_docs_btn = QPushButton("API Docs")
        api_docs_btn.setToolTip("View the Lua pattern scripting reference")
        api_docs_btn.clicked.connect(self._open_api_docs_popup)
        toolbar.addWidget(api_docs_btn)

        layout.addLayout(toolbar)

        # Code editor
        self.script_edit = QPlainTextEdit()
        font = QFont()
        font.setFamilies(["Consolas", "Menlo", "Monaco", "DejaVu Sans Mono", "Courier New"])
        font.setPointSize(11)
        self.script_edit.setFont(font)
        self.script_edit.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.script_edit.setTabStopDistance(QFontMetrics(font).horizontalAdvance(' ') * 4)

        # Add syntax highlighter
        self.highlighter = LuaSyntaxHighlighter(self.script_edit.document())

        # Default template
        default_script = '''function match(ctx)
    -- ctx.digits: "12345678" (8 numeric characters)
    -- ctx.full_serial: "A12345678B" (with prefix/suffix)
    -- ctx.digit_list: {1,2,3,4,5,6,7,8} as integers

    -- Your matching logic here
    if ctx.digits == "12345678" then
        return {
            matched = true,
            highlights = {
                {positions = {0, 1, 2, 3}, color = "orange"},
            },
            connectors = {},
            message = "Custom match!"
        }
    end

    return {matched = false}
end
'''
        self.script_edit.setPlainText(default_script)
        layout.addWidget(self.script_edit)

        # Status bar
        self.script_status = QLabel("Ready")
        self.script_status.setStyleSheet("color: gray;")
        layout.addWidget(self.script_status)

        return widget

    def _create_test_tab(self) -> QWidget:
        """Create the test/preview tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Quick Test group
        quick_group = QGroupBox("Quick Test")
        quick_layout = QVBoxLayout(quick_group)

        input_layout = QHBoxLayout()
        input_layout.addWidget(QLabel("Test Serial:"))

        self.test_serial_edit = QLineEdit()
        self.test_serial_edit.setPlaceholderText("e.g., A12344321B or just 12344321")
        self.test_serial_edit.setText("A12344321B")
        self.test_serial_edit.textChanged.connect(self._run_live_test)
        input_layout.addWidget(self.test_serial_edit)

        test_btn = QPushButton("Test")
        test_btn.clicked.connect(self._run_live_test)
        input_layout.addWidget(test_btn)

        quick_layout.addLayout(input_layout)
        layout.addWidget(quick_group)

        # Preview widget
        preview_group = QGroupBox("Visual Preview")
        preview_layout = QVBoxLayout(preview_group)

        self.digit_preview = DigitPreviewWidget()
        preview_layout.addWidget(self.digit_preview)

        layout.addWidget(preview_group)

        # Batch Test Cases group
        batch_group = QGroupBox("Batch Test Cases")
        batch_group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        batch_layout = QVBoxLayout(batch_group)

        # Stacked layout for should match / should not match (comma-delimited)
        # Labels above inputs for full width
        batch_layout.addWidget(QLabel("Should Match:"))
        self.should_match_edit = QLineEdit()
        self.should_match_edit.setPlaceholderText("12344321, 11111111, 45677654")
        self.should_match_edit.setMinimumHeight(25)
        batch_layout.addWidget(self.should_match_edit)

        batch_layout.addSpacing(8)

        batch_layout.addWidget(QLabel("Should NOT Match:"))
        self.should_not_match_edit = QLineEdit()
        self.should_not_match_edit.setPlaceholderText("12345678, 12344322, 98765432")
        self.should_not_match_edit.setMinimumHeight(25)
        batch_layout.addWidget(self.should_not_match_edit)

        batch_layout.addSpacing(8)

        # Batch buttons row
        batch_btn_layout = QHBoxLayout()
        run_batch_btn = QPushButton("Run All Tests")
        run_batch_btn.setMinimumHeight(28)
        run_batch_btn.clicked.connect(self._run_batch_tests)
        batch_btn_layout.addWidget(run_batch_btn)

        export_cases_btn = QPushButton("Export for AI")
        export_cases_btn.setMinimumHeight(28)
        export_cases_btn.setToolTip("Copy test cases formatted for AI prompts")
        export_cases_btn.clicked.connect(self._export_test_cases)
        batch_btn_layout.addWidget(export_cases_btn)

        batch_btn_layout.addStretch()
        batch_layout.addLayout(batch_btn_layout)

        layout.addWidget(batch_group)

        # Results
        results_group = QGroupBox("Test Results")
        results_layout = QVBoxLayout(results_group)

        self.test_results = QTextEdit()
        self.test_results.setReadOnly(True)
        self.test_results.setMaximumHeight(150)
        results_layout.addWidget(self.test_results)

        # Copy for AI Debug button
        debug_btn_layout = QHBoxLayout()
        self.copy_debug_btn = QPushButton("Copy for AI Debug")
        self.copy_debug_btn.setToolTip("Copy script + failing tests for AI assistance")
        self.copy_debug_btn.setEnabled(False)
        self.copy_debug_btn.clicked.connect(self._copy_debug_info)
        debug_btn_layout.addWidget(self.copy_debug_btn)
        debug_btn_layout.addStretch()
        results_layout.addLayout(debug_btn_layout)

        layout.addWidget(results_group)

        return widget

    def _create_docs_tab(self) -> QWidget:
        """Create the API documentation tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Button row with both copy buttons
        btn_layout = QHBoxLayout()

        copy_btn = QPushButton("Copy API Docs")
        copy_btn.clicked.connect(self._copy_api_docs)
        btn_layout.addWidget(copy_btn)

        copy_ai_btn = QPushButton("Copy for AI")
        copy_ai_btn.setToolTip("Copy comprehensive prompt for ChatGPT/Claude")
        copy_ai_btn.clicked.connect(self._copy_for_ai_prompt)
        btn_layout.addWidget(copy_ai_btn)

        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        # Documentation
        docs = QTextEdit()
        docs.setReadOnly(True)
        docs.setHtml(self._get_api_docs_html())
        layout.addWidget(docs)

        return widget

    def _get_api_docs_html(self) -> str:
        """Get API documentation as HTML."""
        return '''
<h2>Pattern Script API</h2>

<h3>Script Header</h3>
<pre>
--[[
Pattern: PATTERN_NAME
DisplayName: Friendly Name With Spaces
Description: What it matches
Tier: 1-10 (1=rarest, 10=common)
Examples: ["12345678", "87654321"]
DataFile: optional_data.csv
--]]
</pre>
<p><b>DisplayName</b> is optional - if provided, it's shown in the GUI instead of the pattern name.</p>
<p><b style="color: #c9622c;">Examples</b> is required for the random preview generator to work. Without it, clicking "Generate Random" won't produce matching serials.</p>

<h3>Input Context (ctx)</h3>
<pre>
ctx.digits      -- "12345678" (8 numeric characters)
ctx.full_serial -- "A12345678B" (with prefix/suffix letters)
ctx.digit_list  -- {1,2,3,4,5,6,7,8} as integer array
ctx.metadata    -- bill features beyond the serial (guard each; absent when quick-testing a bare serial):
                   .series_year      -- series string e.g. "2013" ("" if none); tonumber() to compare
                   .front_plate      -- front plate letter+number string e.g. "E 84" ("" if none)
                   .back_plate       -- back plate number string ("" if none); mules = 1988+ w/ small back plate
                   .seal_x / .seal_y -- treasury-seal offset vs "ONE" beneath, % (0 = aligned)
                   .seal_containment -- % of seal inside "ONE" bbox (100 = normal, < 97 = seal shift)
                   .baseline_variance-- largest vertical digit misalignment px (gas-pump signal)
                   .gas_pump_threshold -- current px threshold for gas-pump
                   .current_year / .current_month / .current_day -- today (date patterns)
ctx.data        -- External data (if DataFile specified)
ctx.data_by_key -- Key lookup dict (CSV only, keyed by first column)
</pre>

<h3>External Data Files (DataFile)</h3>
<p>Patterns can load CSV or JSON files for lookup tables:</p>
<pre>
-- CSV: loaded as list + key lookup
-- File: known_serials.csv
-- serial,description,value
-- 12345678,Ladder,$500

local entry = ctx.data_by_key[ctx.digits]
if entry then
    return {matched = true, message = entry.description}
end

-- JSON: loaded as-is (any structure)
-- File: dates.json
-- {"dates": {"07041776": {"name": "July 4th"}}}

local entry = ctx.data.dates[ctx.digits]
</pre>

<h3>Return Value</h3>
<pre>
return {
    matched = true,  -- or false
    highlights = {
        {positions = {0, 7}, color = "orange", label = "pair"},
    },
    connectors = {
        {from = 0, to = 7, color = "orange", style = "arc"},
    },
    group_boxes = {
        {from = 0, to = 2, color = "gold", thickness = 3},
    },
    message = "Optional description"
}
</pre>

<h3>Available Colors</h3>
<ul>
<li><b>purple</b> - Flipper-valid digits (0,1,6,8,9)</li>
<li><b>blue</b> - Binary patterns (0,1)</li>
<li><b>cyan</b> - Trinary/descending</li>
<li><b>orange</b> - Primary pairs (radar)</li>
<li><b>coral</b> - Secondary pairs</li>
<li><b>gold</b> - Quads/runs/known serials</li>
<li><b>salmon</b> - Tertiary pairs</li>
<li><b>magenta</b> - Repeater</li>
<li><b>yellow</b> - Solid/dominant/peaks</li>
<li><b>lime</b> - Ladder/ascending</li>
<li><b>teal</b> - Double pairs</li>
<li><b>red</b> - Errors/broken patterns</li>
<li><b>gray</b> - Neutral/other</li>
</ul>

<h3>Connector Styles</h3>
<ul>
<li><b>arc</b> - Curved line above digits</li>
<li><b>line</b> - Straight line</li>
<li><b>dashed</b> - Dashed line</li>
<li><b>bracket</b> - Bracket connector</li>
<li><b>arrow</b> - Arrow connector</li>
</ul>

<h3>Helper Functions</h3>
<pre>
-- Analysis
count_digits(s)           -- {["0"]=2, ["1"]=3, ...}
find_runs(s)              -- {{digit, start, length}, ...}
unique_count(s)           -- number of unique digits
digit_sum(s)              -- sum of all digits
most_common(s)            -- digit, count
get_unique_digits(s)      -- sorted unique digits as string

-- Pattern checks
is_ladder(s), is_ascending(s), is_descending(s)
is_palindrome(s)
is_repeater(s)            -- ABCDABCD
is_alternating(s)         -- XYXYXYXY
has_n_consecutive(s, n)   -- N identical in a row
all_flip_valid(s)         -- all digits are 0,1,6,8,9
flip_string(s)            -- 180-degree rotation

-- String utilities
only_digits(s, allowed)   -- s contains only allowed
starts_with(s, prefix), ends_with(s, suffix)
contains(s, substr)
is_bookended(s, n)        -- first N == last N

-- Visualization helpers
highlight(positions, color, label)
highlight_range(start, stop, color, label)
connector(from, to, color, style)
find_digit_positions(s, digit)
</pre>

<h3>Debug Logging</h3>
<pre>
log(value1, value2, ...)  -- Log values for debugging
</pre>
<p>Use <code>log()</code> to trace script execution during testing. Values are concatenated with spaces, tables are displayed as <code>{key=value, ...}</code>.</p>
<p>Logs appear in batch test results and are included in "Copy for AI Debug" output.</p>
<pre>
function match(ctx)
    log("digits:", ctx.digits)
    local count = unique_count(ctx.digits)
    log("unique count:", count)

    if count <= 2 then
        log("matched!")
        return {matched = true, message = "Binary"}
    end

    log("no match")
    return {matched = false}
end
</pre>

<h3>Example: Palindrome Pattern</h3>
<pre>
function match(ctx)
    if not is_palindrome(ctx.digits) then
        return {matched = false}
    end

    local colors = {"orange", "coral", "gold", "salmon"}
    local highlights = {}
    local connectors = {}

    for i = 0, 3 do
        local j = 7 - i
        table.insert(highlights, {positions = {i, j}, color = colors[i+1]})
        table.insert(connectors, {from = i, to = j, color = colors[i+1], style = "arc"})
    end

    return {matched = true, highlights = highlights, connectors = connectors}
end
</pre>
'''

    def _copy_api_docs(self):
        """Copy API docs to clipboard for pasting into AI chat."""
        docs = '''# Lua Pattern Script API for Dollar Bill Serial Numbers

## Script Header
```lua
--[[
Pattern: PATTERN_NAME
DisplayName: Friendly Name With Spaces
Description: What this pattern matches
Tier: 1-10 (1=rarest, 10=common)
Examples: ["12345678", "87654321"]
DataFile: optional_data.csv
--]]
```

**DisplayName** is optional - if provided, it's shown in the GUI instead of the pattern name (which must be uppercase with underscores for internal use).

**IMPORTANT: Examples is required** for the random preview generator to work. Without examples, clicking "Generate Random" won't produce matching serials.

## Input Context
The `ctx` table is available in every pattern script:
- ctx.digits: "12345678" (8 numeric characters)
- ctx.full_serial: "A12345678B" (with prefix/suffix letters)
- ctx.digit_list: {1,2,3,4,5,6,7,8} as integer array (1-indexed in Lua)
- ctx.metadata: {} additional detection metadata
- ctx.data: External data loaded from DataFile (if specified)
- ctx.data_by_key: Key lookup dict for CSV files (keyed by first column)

## External Data Files (DataFile header)
Patterns can declare a DataFile to load external CSV or JSON data:

**CSV files** - Loaded as list of row dicts + automatic key lookup:
```lua
-- DataFile: known_serials.csv
-- CSV format: serial,description,value
--             12345678,Perfect ladder,$500

local entry = ctx.data_by_key[ctx.digits]  -- O(1) lookup by first column
if entry then
    return {matched = true, message = entry.description .. " - " .. entry.value}
end

-- Or iterate all rows:
for _, row in ipairs(ctx.data) do
    if row.serial == ctx.digits then ...
end
```

**JSON files** - Loaded as-is (any structure):
```lua
-- DataFile: special_dates.json
-- JSON: {"dates": {"07041776": {"name": "July 4th", "significance": "Independence"}}}

if ctx.data and ctx.data.dates then
    local entry = ctx.data.dates[ctx.digits]
    if entry then
        return {matched = true, message = entry.name}
    end
end
```

**Path resolution:**
- Filename only (e.g., `data.csv`): same directory as .lua file
- `data/` prefix (e.g., `data/shared.csv`): patterns/data/ directory

## Return Value
The match function must return a table with:
- matched: boolean (required - true if pattern matches)
- highlights: list of {positions = {0, 7}, color = "orange", label = "optional"}
- connectors: list of {from = 0, to = 7, color = "orange", style = "arc"}
- group_boxes: list of {from = 0, to = 2, color = "gold", thickness = 3} (box around digit range)
- message: optional string describing the match

## Available Colors
purple, blue, cyan, orange, coral, gold, salmon, magenta, yellow, teal, red, gray

## Connector Styles
arc, line, dashed, bracket, arrow

## Helper Functions

### Analysis
- count_digits(s): returns table {["0"]=count, ["1"]=count, ...}
- find_runs(s): finds consecutive runs, returns {{digit, start, length}, ...}
- unique_count(s): number of unique digits in string
- digit_sum(s): sum of all digits
- most_common(s): returns most_digit, count
- get_unique_digits(s): returns sorted unique digits as string

### Pattern Checks
- is_ladder(s), is_ascending(s), is_descending(s): ladder pattern checks
- find_ladder_of_length(s, min_len): find ladder of given minimum length
- find_longest_ladder(s): find the longest ladder in string
- is_palindrome(s): true if string equals its reverse
- is_broken_palindrome(s, max_mismatches): near-palindrome check
- is_repeater(s): true if ABCDABCD pattern
- is_super_repeater(s): true if ABABABAB pattern
- is_alternating(s): true if XYXYXYXY pattern
- has_n_consecutive(s, n): true if N identical digits in a row
- all_flip_valid(s): true if all digits are 0,1,6,8,9
- flip_string(s): returns 180-degree rotated version

### String Utilities
- only_digits(s, allowed): true if s contains only digits in allowed string
- starts_with(s, prefix), ends_with(s, suffix): prefix/suffix checks
- contains(s, substr): substring check
- is_bookended(s, n): true if first N digits == last N digits

### Pair/Group Detection
- find_pairs(s): find consecutive identical pairs
- find_consecutive_pairs(s): find pairs with positions
- has_four_consecutive_pairs(s): true if AABBCCDD pattern
- count_pairs(s): total number of pairs
- find_triples(s): find triple runs
- find_quads(s): find quad+ runs

### Visualization Helpers
- highlight(positions, color, label): build highlight entry
- highlight_range(start, stop, color, label): highlight range of positions
- connector(from, to, color, style): build connector entry
- find_digit_positions(s, digit): get all positions of a specific digit

## Debug Logging
Use log() to trace script execution during testing:
```lua
log(value1, value2, ...)  -- values are space-separated, tables shown as {k=v, ...}
```

Example:
```lua
function match(ctx)
    log("digits:", ctx.digits)
    local count = unique_count(ctx.digits)
    log("unique count:", count)

    if count <= 2 then
        log("matched!")
        return {matched = true, message = "Binary"}
    end

    log("no match")
    return {matched = false}
end
```

Logs appear in batch test results and are included in "Copy for AI Debug" output.

## Example: Palindrome Pattern
```lua
--[[
Pattern: MY_RADAR
Description: Serial reads same forwards and backwards
Tier: 3
Examples: ["12344321", "45677654"]
--]]

function match(ctx)
    if not is_palindrome(ctx.digits) then
        return {matched = false}
    end

    local colors = {"orange", "coral", "gold", "salmon"}
    local highlights = {}
    local connectors = {}

    for i = 0, 3 do
        local j = 7 - i
        table.insert(highlights, {positions = {i, j}, color = colors[i+1]})
        table.insert(connectors, {from = i, to = j, color = colors[i+1], style = "arc"})
    end

    return {
        matched = true,
        highlights = highlights,
        connectors = connectors,
        message = "Palindrome serial number"
    }
end
```

## Example: Pattern with External Data
```lua
--[[
Pattern: KNOWN_SERIALS
Description: Match against database of known collectible serials
Tier: 1
DataFile: known_serials.csv
--]]

function match(ctx)
    if not ctx.data_by_key then
        return {matched = false}
    end

    local entry = ctx.data_by_key[ctx.digits]
    if entry then
        return {
            matched = true,
            highlights = {highlight_range(0, 7, "gold", "Known serial")},
            message = entry.description .. " - " .. entry.value
        }
    end

    return {matched = false}
end
```
'''
        clipboard = QApplication.clipboard()
        clipboard.setText(docs)
        QMessageBox.information(self, "Copied", "API documentation copied to clipboard!")

    def _copy_for_ai_prompt(self):
        """Copy comprehensive AI prompt with docs, helpers, and template."""
        # Load helper function reference
        helpers_content = self._load_helpers_reference()

        # Build the full AI prompt
        prompt = self._build_ai_prompt_template(helpers_content)

        clipboard = QApplication.clipboard()
        clipboard.setText(prompt)
        QMessageBox.information(self, "Copied", "AI prompt copied to clipboard!\n\nPaste into ChatGPT/Claude to get help writing your pattern.")

    def _open_api_docs_popup(self):
        """Show the Lua pattern API reference in a read-only popup."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Lua Pattern API Docs")
        dlg.resize(640, 640)
        lay = QVBoxLayout(dlg)
        view = QTextEdit()
        view.setReadOnly(True)
        view.setHtml(self._get_api_docs_html())
        lay.addWidget(view)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(dlg.reject)
        bb.accepted.connect(dlg.accept)
        lay.addWidget(bb)
        dlg.exec()

    def _load_helpers_reference(self) -> str:
        """Read helpers.lua and extract function signatures with docs."""
        helpers_path = Path(__file__).parent.parent / "patterns" / "lib" / "helpers.lua"
        if not helpers_path.exists():
            return "(helpers.lua not found)"

        try:
            content = helpers_path.read_text(encoding='utf-8')
        except Exception as e:
            return f"(Error reading helpers.lua: {e})"

        # Parse functions with their comments
        functions = []
        lines = content.split('\n')
        current_comment = []

        for line in lines:
            stripped = line.strip()

            # Collect comments
            if stripped.startswith('--') and not stripped.startswith('--[['):
                # Single-line comment
                comment_text = stripped[2:].strip()
                if comment_text:
                    current_comment.append(comment_text)
            elif stripped.startswith('function ') and '(' in stripped:
                # Function definition
                match = re.match(r'function\s+(\w+)\s*\(([^)]*)\)', stripped)
                if match:
                    func_name = match.group(1)
                    params = match.group(2)
                    doc = ' '.join(current_comment) if current_comment else ''
                    functions.append(f"- {func_name}({params}): {doc}" if doc else f"- {func_name}({params})")
                current_comment = []
            elif stripped and not stripped.startswith('--'):
                # Non-comment, non-function line - reset comment accumulator
                current_comment = []

        return '\n'.join(functions)

    def _build_ai_prompt_template(self, helpers_content: str) -> str:
        """Construct the full AI prompt for pattern creation."""
        # Get the plain text API docs
        api_docs = self._get_api_docs_plain_text()

        # Pre-fill name/description from the dialog, and -- if the editor already
        # holds a real script (e.g. after "Start from an existing pattern") --
        # include it so the external AI can MODIFY it rather than start over.
        name = (self.name_edit.text().strip().upper().replace(' ', '_')
                or "[PATTERN_NAME]")
        description = self.desc_edit.text().strip() or "[DESCRIPTION]"
        existing = ""
        try:
            script = self.script_edit.toPlainText().strip()
            if script.startswith('--[['):
                existing = (
                    "\n## Existing Pattern To Modify\n\n"
                    "Base your answer on this script and change it as described "
                    "above:\n\n```lua\n" + script + "\n```\n")
        except Exception:
            pass

        prompt = f'''You are helping write Lua patterns for dollar bill serial number classification. These patterns analyze 8-digit serial numbers and return match results with optional visual highlighting.

## API Documentation

{api_docs}

## Helper Functions Reference (from helpers.lua)

The following helper functions are automatically available in all pattern scripts:

{helpers_content}

## Your Task

Create a Lua pattern script for the following:

**Pattern Name:** {name}

**Description:** {description}
{existing}
**Should Match (examples):**
[SHOULD_MATCH_EXAMPLES - one per line]

**Should NOT Match (examples):**
[SHOULD_NOT_MATCH_EXAMPLES - one per line]

## Validation Rules & Common Pitfalls

1. **Return structure:** Always return a table with `matched = true/false`. Include `highlights`, `connectors`, and/or `message` when matched.

2. **Position indexing:** All positions are 0-indexed (0-7 for 8 digits), but Lua strings are 1-indexed. Use `ctx.digits:sub(i+1, i+1)` to get the character at position `i`.

3. **ctx.digit_list:** This is a 1-indexed Lua array of integers: `{{1,2,3,4,5,6,7,8}}`. Use `ctx.digit_list[1]` for the first digit.

4. **Use helper functions:** Don't reinvent - use `is_palindrome()`, `find_runs()`, `count_digits()`, etc.

5. **Highlights vs group_boxes:** Use `highlights` for individual digit positions, `group_boxes` for spanning a range of consecutive digits.

6. **Test edge cases:** Consider what happens with all-same digits (11111111), ascending (12345678), palindromes, etc.

7. **Debug with log():** Use `log("message", value)` to trace execution. Logs appear in batch test results and "Copy for AI Debug" output.

## Response Format

Provide the complete Lua script including the header comment block with Pattern, Description, Tier, and Examples fields.
'''
        return prompt

    def _get_api_docs_plain_text(self) -> str:
        """Get API documentation as plain text for AI prompts."""
        # Reuse the content from _copy_api_docs but return it instead of copying
        return '''# Lua Pattern Script API for Dollar Bill Serial Numbers

## Script Header
```lua
--[[
Pattern: PATTERN_NAME
DisplayName: Friendly Name With Spaces
Description: What this pattern matches
Tier: 1-10 (1=rarest, 10=common)
Examples: ["12345678", "87654321"]
DataFile: optional_data.csv
--]]
```

**DisplayName** is optional - if provided, it's shown in the GUI instead of the pattern name.

**IMPORTANT: Examples is required** for the random preview generator to work. Without examples, clicking "Generate Random" won't produce matching serials.

## Input Context
The `ctx` table is available in every pattern script:
- ctx.digits: "12345678" (8 numeric characters)
- ctx.full_serial: "A12345678B" (with prefix/suffix letters)
- ctx.digit_list: {1,2,3,4,5,6,7,8} as integer array (1-indexed in Lua)
- ctx.metadata: {} additional detection metadata
- ctx.data: External data loaded from DataFile (if specified)
- ctx.data_by_key: Key lookup dict for CSV files (keyed by first column)

## Return Value
The match function must return a table with:
- matched: boolean (required - true if pattern matches)
- highlights: list of {positions = {0, 7}, color = "orange", label = "optional"}
- connectors: list of {from = 0, to = 7, color = "orange", style = "arc"}
- group_boxes: list of {from = 0, to = 2, color = "gold", thickness = 3}
- message: optional string describing the match

## Available Colors
purple, blue, cyan, orange, coral, gold, salmon, magenta, yellow, teal, red, gray

## Connector Styles
arc, line, dashed, bracket, arrow'''

    def _parse_serials(self, text: str) -> list:
        """Parse comma-delimited text into list of 8-digit serials."""
        serials = []
        # Split by comma, then process each entry
        for entry in text.strip().split(','):
            entry = entry.strip()
            if not entry:
                continue
            # Extract digits only
            digits = ''.join(c for c in entry if c.isdigit())
            if len(digits) == 8:
                serials.append(digits)
            elif len(digits) == 10 and entry[0].isalpha() and entry[-1].isalpha():
                # Full serial like A12345678B
                serials.append(digits)
        return serials

    def _test_single_case(self, script: str, serial: str, expected: bool, debug: bool = False) -> dict:
        """Test one serial against the script, return result dict."""
        result = {
            'serial': serial,
            'expected': expected,
            'actual': False,
            'passed': False,
            'error': '',
            'message': '',
            'debug_log': []
        }

        if not self.engine:
            result['error'] = 'No pattern engine available'
            return result

        try:
            # Add prefix/suffix if just digits
            full_serial = f"A{serial}B" if len(serial) == 8 and serial.isdigit() else serial
            test_result = self.engine.test_script(script, full_serial, debug=debug)

            if test_result.success:
                result['actual'] = test_result.matched
                result['message'] = test_result.message or ''
                result['debug_log'] = test_result.debug_log or []
            else:
                result['error'] = test_result.error or 'Unknown error'
                result['actual'] = False
                result['debug_log'] = test_result.debug_log or []
        except Exception as e:
            result['error'] = str(e)
            result['actual'] = False

        result['passed'] = (result['actual'] == expected) and not result['error']
        return result

    def _run_batch_tests(self):
        """Execute all test cases and display results."""
        if not self.engine:
            self.test_results.setHtml("<span style='color: red;'>No pattern engine available</span>")
            return

        script = self.script_edit.toPlainText()
        self._last_script = script

        # Parse test cases
        should_match = self._parse_serials(self.should_match_edit.text())
        should_not_match = self._parse_serials(self.should_not_match_edit.text())

        if not should_match and not should_not_match:
            self.test_results.setHtml("<span style='color: gray;'>Enter test serials above (one per line)</span>")
            self.copy_debug_btn.setEnabled(False)
            return

        results = []
        passed = 0
        failed = 0

        # Test should-match cases (with debug enabled)
        for serial in should_match:
            result = self._test_single_case(script, serial, expected=True, debug=True)
            results.append(result)
            if result['passed']:
                passed += 1
            else:
                failed += 1

        # Test should-not-match cases (with debug enabled)
        for serial in should_not_match:
            result = self._test_single_case(script, serial, expected=False, debug=True)
            results.append(result)
            if result['passed']:
                passed += 1
            else:
                failed += 1

        self._last_batch_results = results
        self._display_batch_results(results, passed, failed)

        # Enable debug button if there are failures
        self.copy_debug_btn.setEnabled(failed > 0)

    def _display_batch_results(self, results: list, passed: int, failed: int):
        """Render HTML results for batch tests."""
        total = passed + failed

        if failed == 0:
            summary_color = "green"
            summary = f"All {total} tests passed!"
        else:
            summary_color = "red"
            summary = f"{passed}/{total} passed, {failed} failed"

        html = f"<b style='color: {summary_color};'>{summary}</b><br><br>"

        for result in results:
            if result['passed']:
                icon = "✓"
                color = "green"
            else:
                icon = "✗"
                color = "red"

            expected_str = "should match" if result['expected'] else "should NOT match"
            actual_str = "matched" if result['actual'] else "no match"

            html += f"<span style='color: {color};'>{icon}</span> "
            html += f"<code>{result['serial']}</code> - {expected_str}, {actual_str}"

            if result['error']:
                html += f" <span style='color: orange;'>(Error: {result['error']})</span>"
            elif result['message'] and result['actual']:
                html += f" <span style='color: gray;'>({result['message']})</span>"

            html += "<br>"

            # Show debug log entries if present
            debug_log = result.get('debug_log', [])
            if debug_log:
                html += "<div style='margin-left: 20px; margin-bottom: 8px;'>"
                for entry in debug_log:
                    # Escape HTML entities in log entry
                    safe_entry = str(entry).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                    html += f"<code style='color: #888; font-size: 0.9em;'>log: {safe_entry}</code><br>"
                html += "</div>"

        self.test_results.setHtml(html)

    def _export_test_cases(self):
        """Copy test cases formatted for AI prompts."""
        should_match = self._parse_serials(self.should_match_edit.text())
        should_not_match = self._parse_serials(self.should_not_match_edit.text())

        if not should_match and not should_not_match:
            QMessageBox.information(self, "No Test Cases", "Enter test serials first.")
            return

        export = "## Test Cases\n\n"

        if should_match:
            export += "**Should Match:**\n"
            for serial in should_match:
                export += f"- {serial}\n"
            export += "\n"

        if should_not_match:
            export += "**Should NOT Match:**\n"
            for serial in should_not_match:
                export += f"- {serial}\n"

        clipboard = QApplication.clipboard()
        clipboard.setText(export)
        QMessageBox.information(self, "Copied", "Test cases copied to clipboard!")

    def _copy_debug_info(self):
        """Copy failing test context for AI debugging assistance."""
        if not self._last_batch_results:
            return

        failures = [r for r in self._last_batch_results if not r['passed']]
        if not failures:
            QMessageBox.information(self, "No Failures", "All tests passed!")
            return

        prompt = self._build_debug_prompt(failures)

        clipboard = QApplication.clipboard()
        clipboard.setText(prompt)
        QMessageBox.information(self, "Copied", f"Debug info for {len(failures)} failing test(s) copied to clipboard!")

    def _build_debug_prompt(self, failures: list) -> str:
        """Construct debug prompt with script + failures + debug logs."""
        # Build context example using the first failing serial
        sample_serial = failures[0]['serial'] if failures else "12345678"
        digit_list_str = ', '.join(sample_serial)

        prompt = f'''I need help debugging a Lua pattern for dollar bill serial number classification.

## Context (ctx) Contents

For serial "{sample_serial}":
- `ctx.digits` = "{sample_serial}" (8-digit string)
- `ctx.full_serial` = "A{sample_serial}B" (with prefix/suffix)
- `ctx.digit_list` = {{{digit_list_str}}} (1-indexed array of integers)
- `ctx.metadata` = {{}} (may contain series_year, front_plate, back_plate)

## Current Script

```lua
{self._last_script}
```

## Failing Tests

'''
        has_debug_logs = False
        for f in failures:
            expected_str = "should match" if f['expected'] else "should NOT match"
            actual_str = "matched" if f['actual'] else "did not match"
            prompt += f"### Serial: {f['serial']}\n"
            prompt += f"- Expected: {expected_str}\n"
            prompt += f"- Actual: {actual_str}\n"
            if f['error']:
                prompt += f"- Error: {f['error']}\n"

            # Include debug log if present
            debug_log = f.get('debug_log', [])
            if debug_log:
                has_debug_logs = True
                prompt += "- Debug log:\n"
                for entry in debug_log:
                    prompt += f"  - `{entry}`\n"
            prompt += "\n"

        prompt += '''## Request

Please analyze why these tests are failing and provide a corrected version of the script. Explain what was wrong and how your fix addresses it.
'''

        # Add suggestion to use log() if no debug logs were found
        if not has_debug_logs:
            prompt += '''
**Tip:** The script has no `log()` calls. Consider adding debug logging to trace execution:
```lua
log("digits:", ctx.digits)
log("checking condition:", some_value)
```
'''
        return prompt

    def _update_hint(self):
        """Update the hint based on rule type."""
        rule = self.rule_type.currentText()
        hints = {
            "contains": "Matches if serial contains this exact value anywhere.\nSingle value only. Use 'regex' with | for multiple values.\nExamples: '0704' matches July 4, '1990' matches birth year",
            "starts_with": "Matches if serial starts with this exact value.\nSingle value only. Example: '000' matches low serial numbers",
            "ends_with": "Matches if serial ends with this exact value.\nSingle value only. Example: '0000' matches round numbers",
            "regex": "Regular expression pattern. Use | for OR logic.\nExamples: '0704|1225' matches July 4 or Christmas,\n'(\\d)\\1{3}' matches 4 repeated digits",
            "baseline_variance_min": "Matches if baseline variance >= this value.\nUsed for gas pump detection.",
            "baseline_variance_max": "Matches if baseline variance <= this value."
        }
        self.hint_label.setText(hints.get(rule, ""))

    def _validate_script(self):
        """Validate the Lua for whatever tab is in front, and ALWAYS show a
        visible result.

        The Validate button lives at the bottom of the dialog, shared by every
        tab, but historically it only ever checked the Lua Script tab's editor
        and wrote the outcome to that tab's inline status label. From the
        Pattern Wizard (or AI / Simple Rule) tab that looked like it did nothing
        -- the wrong script was checked and the result landed on a hidden tab.
        So pick the script that matches the active tab and report with a dialog
        the user can't miss."""
        if not self.engine:
            return

        tab_name = self.tab_widget.tabText(self.tab_widget.currentIndex())

        if tab_name == "Pattern Wizard":
            recipe = self._get_current_recipe()
            if not recipe:
                QMessageBox.information(
                    self, "Validate Script",
                    "Pick a recipe type in the Pattern Wizard first.")
                return
            try:
                params = self._get_wizard_params()
                color = self.wizard_color_combo.currentText()
                name = self.name_edit.text().strip().upper().replace(' ', '_') or "WIZARD_PATTERN"
                description = self.desc_edit.text().strip() or recipe.description
                tier = self.tier_spin.value()
                script = recipe.generate_lua(params, name, description, tier, color)
            except Exception as e:
                QMessageBox.warning(
                    self, "Validate Script",
                    f"Couldn't build Lua from the wizard settings:\n\n{e}")
                return
            # Refresh the wizard's own live preview so its match feedback is
            # current alongside the validation result.
            self._update_wizard_preview()
        elif tab_name == "AI Generate":
            script = getattr(self, "_ai_generated_code", "") or ""
            if not script.strip():
                QMessageBox.information(
                    self, "Validate Script",
                    "Generate a pattern with AI first, then validate it.")
                return
        elif tab_name == "Simple Rule":
            QMessageBox.information(
                self, "Validate Script",
                "The Simple Rule tab doesn't use a Lua script, so there's "
                "nothing to validate here. The rule is checked automatically "
                "when you click OK.")
            return
        else:
            # Lua Script tab (or any other) -> validate the editor contents.
            script = self.script_edit.toPlainText()

        valid, error = self.engine.validate_script(script)

        # Keep the Lua Script tab's inline status label in sync when it exists,
        # so that tab still shows its quiet green/red indicator too.
        if hasattr(self, "script_status"):
            if valid:
                self.script_status.setText("Syntax OK")
                self.script_status.setStyleSheet("color: green;")
            else:
                self.script_status.setText(f"Syntax Error: {error}")
                self.script_status.setStyleSheet("color: red;")

        # Always surface the outcome where the user is actually looking.
        if valid:
            QMessageBox.information(
                self, "Validate Script", "Syntax OK — the Lua script is valid.")
        else:
            QMessageBox.warning(
                self, "Validate Script", f"Syntax error:\n\n{error}")

    def _format_script(self):
        """Auto-format the Lua script (basic indentation)."""
        script = self.script_edit.toPlainText()
        lines = script.split('\n')
        formatted = []
        indent = 0

        for line in lines:
            stripped = line.strip()

            # Decrease indent for end, else, elseif, until
            if stripped.startswith(('end', 'else', 'elseif', 'until', '}')):
                indent = max(0, indent - 1)

            formatted.append('    ' * indent + stripped)

            # Increase indent for function, if, for, while, repeat, do
            if stripped.endswith(('then', 'do', 'function', 'repeat', '{')):
                indent += 1
            elif stripped.startswith('function') and not stripped.endswith('end'):
                indent += 1

        self.script_edit.setPlainText('\n'.join(formatted))

    def _insert_template(self, template_name: str):
        """Insert a code template."""
        templates = {
            "Basic Match": '''function match(ctx)
    -- Basic pattern matching template
    if ctx.digits == "12345678" then
        return {
            matched = true,
            highlights = {{positions = {0,1,2,3,4,5,6,7}, color = "orange"}},
            message = "Matched!"
        }
    end
    return {matched = false}
end
''',
            "Palindrome Check": '''function match(ctx)
    -- Check if serial is a palindrome
    local rev = string.reverse(ctx.digits)
    if ctx.digits ~= rev then
        return {matched = false}
    end

    local colors = {"orange", "coral", "gold", "salmon"}
    local highlights = {}
    local connectors = {}

    for i = 0, 3 do
        local j = 7 - i
        table.insert(highlights, {positions = {i, j}, color = colors[i+1]})
        table.insert(connectors, {from = i, to = j, color = colors[i+1], style = "arc"})
    end

    return {matched = true, highlights = highlights, connectors = connectors}
end
''',
            "Run Detection": '''function match(ctx)
    -- Find runs of consecutive same digits
    local digits = ctx.digits
    local highlights = {}
    local has_run = false

    local i = 1
    while i <= #digits do
        local d = digits:sub(i, i)
        local run_start = i - 1  -- 0-indexed
        local run_len = 1

        while i + run_len <= #digits and digits:sub(i + run_len, i + run_len) == d do
            run_len = run_len + 1
        end

        if run_len >= 3 then
            has_run = true
            local positions = {}
            for p = run_start, run_start + run_len - 1 do
                table.insert(positions, p)
            end
            table.insert(highlights, {positions = positions, color = "gold", label = "run"})
        end

        i = i + run_len
    end

    if has_run then
        return {matched = true, highlights = highlights}
    end
    return {matched = false}
end
''',
            "Digit Count": '''function match(ctx)
    -- Match based on digit frequency
    local counts = {}
    for i = 1, #ctx.digits do
        local d = ctx.digits:sub(i, i)
        counts[d] = (counts[d] or 0) + 1
    end

    -- Check for 6+ of same digit
    for d, c in pairs(counts) do
        if c >= 6 then
            local highlights = {}
            for i = 0, 7 do
                if ctx.digits:sub(i+1, i+1) == d then
                    table.insert(highlights, {positions = {i}, color = "gold"})
                end
            end
            return {
                matched = true,
                highlights = highlights,
                message = c .. " x " .. d
            }
        end
    end

    return {matched = false}
end
''',
        }

        if template_name in templates:
            self.script_edit.setPlainText(templates[template_name])

    def _run_live_test(self):
        """Run a live test of the pattern."""
        if not self.engine:
            return

        serial = self.test_serial_edit.text().strip()
        if not serial:
            return

        # Add prefix/suffix if missing
        digits = ''.join(c for c in serial if c.isdigit())
        if len(serial) == 8 and serial.isdigit():
            serial = f"A{serial}B"

        self.digit_preview.set_serial(serial)

        # Tabs: 0=Simple Rule, 1=Wizard, 2=AI, 3=Lua Script, 4=Test, 5=API Docs.
        # The Quick Test lives on the Test tab, so run the Lua script test when
        # we're on the Test or Lua Script tab, or the pattern is Lua-based / the
        # script has a real header block. (The old code assumed a stale tab
        # layout where Script=1/Test=2, so the Test tab matched nothing and the
        # preview showed the serial with no match feedback.)
        current_tab = self.tab_widget.currentIndex()
        script_text = self.script_edit.toPlainText() if HAS_V3_ENGINE else ""
        has_custom_script = script_text.strip().startswith('--[[')
        is_lua_mode = HAS_V3_ENGINE and (
            current_tab in (3, 4) or self.is_lua_pattern or has_custom_script)

        if is_lua_mode:
            # Lua script test
            script = self.script_edit.toPlainText()
            result = self.engine.test_script(script, serial)

            if result.success:
                self.digit_preview.set_highlights(result.highlights, result.connectors)
                # Also set group_boxes if available
                if hasattr(result, 'group_boxes') and result.group_boxes:
                    self.digit_preview.set_group_boxes(result.group_boxes)

                if result.matched:
                    self.test_results.setText(
                        f"MATCHED!\n\n"
                        f"Message: {result.message or '(none)'}\n"
                        f"Highlights: {len(result.highlights)}\n"
                        f"Connectors: {len(result.connectors)}\n"
                        f"Execution time: {result.execution_time_ms:.2f}ms"
                    )
                    self.test_results.setStyleSheet("color: green;")
                else:
                    self.test_results.setText("No match")
                    self.test_results.setStyleSheet("color: gray;")
                    self.digit_preview.set_highlights([], [])
            else:
                self.test_results.setText(f"Error: {result.error}")
                self.test_results.setStyleSheet("color: red;")
                self.digit_preview.set_highlights([], [])
        elif current_tab == 0:
            # Simple rule test (only on Simple Rule tab)
            self.digit_preview.set_highlights([], [])
            rule_type = self.rule_type.currentText()
            value = self.value_edit.text().strip()

            if not value:
                self.test_results.setText("Enter a value to test")
                return

            # Simple rule check
            matched = False
            if rule_type == "contains":
                matched = value in digits
            elif rule_type == "starts_with":
                matched = digits.startswith(value)
            elif rule_type == "ends_with":
                matched = digits.endswith(value)
            elif rule_type == "regex":
                import re
                matched = bool(re.search(value, digits))

            if matched:
                self.test_results.setText(f"MATCHED!\n\nRule: {rule_type}\nValue: {value}")
                self.test_results.setStyleSheet("color: green;")
            else:
                self.test_results.setText(f"No match\n\nRule: {rule_type}\nValue: {value}")
                self.test_results.setStyleSheet("color: gray;")

    def _auto_generate_display_name(self):
        """Auto-generate a friendly display name from the pattern name."""
        # Only auto-generate if display name is empty or was auto-generated
        current_display = self.display_name_edit.text()
        name = self.name_edit.text().strip()

        # Generate friendly name: LOW_RUN_6M -> Low Run 6M
        if name:
            words = name.replace('_', ' ').split()
            friendly_words = []
            for word in words:
                # Keep numbers/acronyms as-is but title-case regular words
                if word.isdigit() or (len(word) <= 3 and any(c.isdigit() for c in word)):
                    friendly_words.append(word.upper())
                else:
                    friendly_words.append(word.capitalize())
            generated = ' '.join(friendly_words)

            # Only update if display name is empty or matches previous auto-generation
            if not current_display or current_display == getattr(self, '_last_auto_display', ''):
                self.display_name_edit.setText(generated)
                self._last_auto_display = generated

    def _load_existing(self):
        """Load existing pattern data."""
        self.name_edit.setText(self.original_name)

        # Load display name - either from defn or auto-generate from name
        display_name = self.defn.get('display_name', '')
        if display_name:
            self.display_name_edit.setText(display_name)
        else:
            # Auto-generate from pattern name
            self._auto_generate_display_name()

        self.desc_edit.setText(self.defn.get('description', ''))
        self.tier_spin.setValue(self.defn.get('tier', 5))

        # Aliases: from defn, else parsed from the script header.
        aka = self.defn.get('aka') or self._extract_aka_from_header(self.original_script or "")
        if aka:
            self.aka_edit.setText(', '.join(aka))

        if self.original_script:
            # A list pattern (made via "From a list") reopens in the list editor
            # with its numbers reloaded, rather than dropping into raw Lua.
            list_mode = self._detect_list_mode(self.original_script)
            if list_mode and HAS_V3_ENGINE:
                self.list_mode_combo.setCurrentIndex(0 if list_mode == 'exact' else 1)
                info = (self.engine.lua_patterns.get(self.original_name)
                        if self.engine else None)
                nums = list(info.data_by_key.keys()) if info and info.data_by_key else []
                if len(nums) > self._LIST_SHOW_LIMIT:
                    # Too many to render: hold in the buffer, show a summary.
                    self._list_file_buffer = "\n".join(nums)
                    self.list_numbers_edit.setReadOnly(True)
                    self.list_numbers_edit.setPlainText(
                        f"[{len(nums):,} numbers in this pattern]\n"
                        "Too many to display here. Use Clear to replace them.")
                    self.list_count_label.setText(f"{len(nums):,} valid numbers")
                else:
                    self.list_numbers_edit.setPlainText("\n".join(nums))
                self.list_price_edit.setText(
                    self.defn.get('price', '') or (info.price if info else ''))
                self._goto_method('list')
                return
            # Plain Lua pattern -> the Lua editor (index 3, not the old buggy 1).
            if HAS_V3_ENGINE:
                self.script_edit.setPlainText(self.original_script)
                ex = self.defn.get('examples') or \
                    self._extract_examples_from_header(self.original_script)
                if ex:
                    self.examples_edit.setText(', '.join(ex))
                self._goto_method('lua')
                return

        # Simple rule pattern
        rules = self.defn.get('rules', {})
        for rule_type in ['contains', 'starts_with', 'ends_with', 'regex',
                          'baseline_variance_min', 'baseline_variance_max']:
            if rule_type in rules:
                self.rule_type.setCurrentText(rule_type)
                self.value_edit.setText(str(rules[rule_type]))
                break
        self._goto_method('simple')

    @staticmethod
    def _detect_list_mode(script: str) -> str:
        """Return 'exact'/'contains' if a script is a list pattern, else ''."""
        m = re.search(r'(?im)^\s*ListMode:\s*(\w+)', script or "")
        return m.group(1).strip().lower() if m else ""

    def _examples_from_field(self) -> list:
        """Parse the Examples header field into 8-digit serial strings."""
        text = self.examples_edit.text().strip()
        if not text:
            return []
        out = []
        for tok in re.split(r'[\s,;]+', text):
            digits = re.sub(r'\D', '', tok)
            if len(digits) == 8:
                out.append(digits)
        return out

    def _aka_from_field(self) -> list:
        """Parse the Aliases (AKA) field into a comma-separated list of names."""
        text = self.aka_edit.text().strip()
        if not text:
            return []
        return [a.strip() for a in text.split(',') if a.strip()]

    def _extract_aka_from_header(self, code: str) -> list:
        """Extract the AKA alias list from a Lua script header (comma-separated)."""
        m = re.search(r'(?im)^\s*AKA:\s*(.+)$', code or "")
        if not m:
            return []
        return [a.strip() for a in m.group(1).split(',') if a.strip()]

    def _validate_and_accept(self):
        """Validate input and accept."""
        name = self.name_edit.text().strip().upper().replace(' ', '_')
        if not name:
            QMessageBox.warning(self, "Validation Error", "Please enter a pattern name.")
            return

        # List editor: validate there are numbers, then let get_pattern() hand the
        # caller a 'list' definition (it saves via engine.save_list_pattern).
        if self._method == 'list':
            vals, _, _ = PatternEngine.normalize_serial_list(
                self._list_source_text(),
                pad=(self._list_current_mode() == "exact"))
            if not vals:
                QMessageBox.warning(self, "No Numbers",
                                    "Please paste or load at least one number (1-8 digits).")
                return
            if len(vals) >= self._LIST_WARN_LIMIT:
                reply = QMessageBox.warning(
                    self, "Very Large List",
                    f"This list has {len(vals):,} entries.\n\n"
                    "A list this large uses a lot of memory and adds a short "
                    "pause the first time it matches each session. It will also "
                    "match very commonly, so it won't behave like a rare/fancy "
                    "pattern.\n\nCreate it anyway?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if reply == QMessageBox.No:
                    return
            self.accept()
            return

        # Dates editor: need at least one format and one valid date.
        if self._method == 'dates':
            if not self._dates_formats():
                QMessageBox.warning(self, "No Format Selected",
                                    "Tick at least one serial format to match.")
                return
            serials, valid, _ = self._dates_computed_serials()
            if not serials:
                QMessageBox.warning(self, "No Valid Dates",
                                    "Enter at least one valid date (e.g. 11/22/1975).")
                return
            self.accept()
            return

        # Determine which editor's content to save. Prefer the chosen method (the
        # Test toggle can leave the hidden tab widget on the Test page), falling
        # back to the raw tab index for edit paths that set is_lua_pattern.
        script = self.script_edit.toPlainText().strip() if HAS_V3_ENGINE else ""
        if self._method in self._METHOD_TABS:
            current_tab = self._METHOD_TABS[self._method][0]
        else:
            current_tab = self.tab_widget.currentIndex() if HAS_V3_ENGINE else 0
        has_custom_script = script.startswith('--[[')  # Default template doesn't have header

        # Check for wizard mode (tab index 1)
        use_wizard_mode = HAS_V3_ENGINE and current_tab == 1

        # Check for AI mode (tab index 2)
        use_ai_mode = HAS_V3_ENGINE and current_tab == 2

        # Use Lua mode if: editing a Lua pattern, on Lua Script tab (index 3), or script has header
        use_lua_mode = self.is_lua_pattern or current_tab == 3 or has_custom_script

        if use_wizard_mode:
            # Wizard mode - validate that we have a valid recipe and parameters
            recipe = self._get_current_recipe()
            if not recipe:
                QMessageBox.warning(self, "Validation Error", "Please select a recipe type.")
                return

            params = self._get_wizard_params()

            # For digit set, ensure at least 1 digit is selected
            if recipe.name == "digit_set":
                digits = params.get("digits", [])
                if not digits:
                    QMessageBox.warning(self, "Validation Error", "Please select at least one digit.")
                    return

            # Generate and validate the script
            try:
                color = self.wizard_color_combo.currentText()
                description = self.desc_edit.text().strip() or recipe.description
                tier = self.tier_spin.value()
                lua_code = recipe.generate_lua(params, name, description, tier, color)

                valid, error = self.engine.validate_script(lua_code)
                if not valid:
                    QMessageBox.warning(self, "Script Error", f"Generated Lua has syntax error:\n{error}")
                    return

                # Store the generated script for get_pattern()
                self._wizard_generated_script = lua_code
                self._wizard_examples = recipe.generate_examples(params)
                self.is_lua_pattern = True
                self._is_wizard_pattern = True
            except Exception as e:
                QMessageBox.warning(self, "Generation Error", f"Failed to generate pattern:\n{str(e)}")
                return

        elif use_ai_mode:
            # AI mode - use the generated code if available
            if not hasattr(self, '_ai_generated_code') or not self._ai_generated_code:
                QMessageBox.warning(
                    self,
                    "No Generated Code",
                    "Please generate a pattern using the AI first, or switch to another tab."
                )
                return

            # Validate the generated script
            valid, error = self.engine.validate_script(self._ai_generated_code)
            if not valid:
                QMessageBox.warning(self, "Script Error", f"Generated Lua has syntax error:\n{error}")
                return

            # Store for get_pattern()
            self._wizard_generated_script = self._ai_generated_code
            # Extract Examples from AI-generated code header
            self._wizard_examples = self._extract_examples_from_header(self._ai_generated_code)
            self.is_lua_pattern = True
            self._is_wizard_pattern = True  # Reuse wizard pattern flow

        elif HAS_V3_ENGINE and use_lua_mode:
            # Script mode - validate syntax
            valid, error = self.engine.validate_script(script)
            if not valid:
                QMessageBox.warning(self, "Script Error", f"Lua syntax error:\n{error}")
                return
            self.is_lua_pattern = True
            self._is_wizard_pattern = False

            # Check for missing Examples (header OR the Examples field above).
            has_examples = ('Examples:' in script or 'Examples :' in script
                            or bool(self._examples_from_field()))
            if not has_examples:
                reply = QMessageBox.warning(
                    self,
                    "Missing Examples",
                    "This pattern has no example serials.\n\n"
                    "Without them, the random serial generator won't work in the "
                    "preview. Add a few matching serials in the Examples field "
                    "above (e.g. 12345678, 87654321).\n\n"
                    "Save anyway?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No
                )
                if reply == QMessageBox.No:
                    return
        else:
            # Simple rule mode
            value = self.value_edit.text().strip()
            if not value:
                QMessageBox.warning(self, "Validation Error", "Please enter a value to match.")
                return
            self.is_lua_pattern = False
            self._is_wizard_pattern = False

        self.accept()

    def _generate_examples_for_rule(self, rule_type: str, value: str) -> list:
        """Generate example serials that match the given simple rule."""
        examples = []

        if rule_type == "contains":
            # Place the value at different positions
            val_len = len(value)
            if val_len <= 8:
                # At start
                examples.append(value + "0" * (8 - val_len))
                # In middle (if room)
                if val_len <= 6:
                    pad = (8 - val_len) // 2
                    examples.append("0" * pad + value + "0" * (8 - val_len - pad))
                # At end
                examples.append("0" * (8 - val_len) + value)

        elif rule_type == "starts_with":
            val_len = len(value)
            if val_len <= 8:
                examples.append(value + "0" * (8 - val_len))
                examples.append(value + "1" * (8 - val_len))
                examples.append(value + "2" * (8 - val_len))

        elif rule_type == "ends_with":
            val_len = len(value)
            if val_len <= 8:
                examples.append("0" * (8 - val_len) + value)
                examples.append("1" * (8 - val_len) + value)
                examples.append("2" * (8 - val_len) + value)

        elif rule_type == "regex":
            # For regex, we can't easily generate examples
            # User will need to add them manually or test will show warning
            pass

        # Filter to valid 8-digit examples
        examples = [ex for ex in examples if len(ex) == 8 and ex.isdigit()]
        return examples[:3]  # Return up to 3 examples

    def _generate_lua_from_rule(self, rule_type: str, value: str, description: str) -> str:
        """Generate a Lua script from a simple rule."""

        if rule_type == "contains":
            # Find positions where value appears for highlighting
            highlight_code = f'''    local pos = ctx.digits:find("{value}", 1, true)
    if pos then
        local positions = {{}}
        for i = 0, {len(value) - 1} do
            table.insert(positions, pos - 1 + i)
        end
        return {{
            matched = true,
            highlights = {{{{positions = positions, color = "orange"}}}},
            message = "{description}"
        }}
    end'''
            match_logic = highlight_code

        elif rule_type == "starts_with":
            positions = list(range(len(value)))
            match_logic = f'''    if starts_with(ctx.digits, "{value}") then
        return {{
            matched = true,
            highlights = {{{{positions = {{{", ".join(map(str, positions))}}}, color = "orange"}}}},
            message = "{description}"
        }}
    end'''

        elif rule_type == "ends_with":
            positions = list(range(8 - len(value), 8))
            match_logic = f'''    if ends_with(ctx.digits, "{value}") then
        return {{
            matched = true,
            highlights = {{{{positions = {{{", ".join(map(str, positions))}}}, color = "orange"}}}},
            message = "{description}"
        }}
    end'''

        elif rule_type == "regex":
            # Lua patterns are different from regex, but we can try basic conversion
            # For simple patterns, just use Lua's string.match
            match_logic = f'''    if ctx.digits:match("{value}") then
        return {{
            matched = true,
            message = "{description}"
        }}
    end'''

        else:
            # Fallback for unknown rule types
            match_logic = f'''    -- Rule type: {rule_type}, value: {value}
    return {{matched = false}}'''

        script = f'''function match(ctx)
{match_logic}
    return {{matched = false}}
end
'''
        return script

    def get_pattern(self) -> tuple:
        """Return the pattern name and definition."""
        name = self.name_edit.text().strip().upper().replace(' ', '_')
        tier = self.tier_spin.value()
        description = self.desc_edit.text().strip() or f"Custom pattern: {name}"
        display_name = self.display_name_edit.text().strip()

        # List editor: caller saves via engine.save_list_pattern.
        if self._method == 'list':
            return name, {
                'source': 'list',
                'mode': self._list_current_mode(),
                'numbers': self._list_source_text(),
                'display_name': display_name,
                'description': self.desc_edit.text().strip(),
                'tier': tier,
                'price': self.list_price_edit.text().strip(),
                'aka': self._aka_from_field(),
            }

        # Dates editor: render dates to serials, then save as an exact list.
        if self._method == 'dates':
            serials, _, _ = self._dates_computed_serials()
            return name, {
                'source': 'list',
                'mode': 'exact',
                'numbers': "\n".join(serials),
                'display_name': display_name,
                'description': self.desc_edit.text().strip(),
                'tier': tier,
                'price': self.dates_price_edit.text().strip(),
                'aka': self._aka_from_field(),
            }

        # Check for wizard-generated pattern
        if getattr(self, '_is_wizard_pattern', False) and hasattr(self, '_wizard_generated_script'):
            script = self._wizard_generated_script
            examples = getattr(self, '_wizard_examples', [])
            return name, {
                'description': description,
                'display_name': display_name,
                'tier': tier,
                'script': script,
                'examples': examples,
                'aka': self._aka_from_field(),
                'source': 'lua'
            }
        elif self.is_lua_pattern and HAS_V3_ENGINE:
            # Return script from editor. Preserve examples/aka: prefer the header
            # fields, else what's already in the script header -- otherwise
            # save_user_pattern rebuilds the header and would drop them.
            script = self.script_edit.toPlainText()
            examples = self._examples_from_field()
            if not examples:
                examples = self._extract_examples_from_header(script)
            aka = self._aka_from_field()
            if not aka:
                aka = self._extract_aka_from_header(script)
            defn = {
                'description': description,
                'display_name': display_name,
                'tier': tier,
                'script': script,
                'source': 'lua'
            }
            if examples:
                defn['examples'] = examples
            if aka:
                defn['aka'] = aka
            return name, defn
        else:
            # Convert simple rule to Lua script
            rule_type = self.rule_type.currentText()
            value = self.value_edit.text().strip()

            # Generate examples and Lua script
            examples = self._generate_examples_for_rule(rule_type, value)
            lua_body = self._generate_lua_from_rule(rule_type, value, description)

            # Build full script with header
            import json
            header_lines = [
                '--[[',
                f'Pattern: {name}',
            ]
            if display_name:
                header_lines.append(f'DisplayName: {display_name}')
            header_lines.append(f'Description: {description}')
            header_lines.append(f'Tier: {tier}')
            if examples:
                header_lines.append(f'Examples: {json.dumps(examples)}')
            aka = self._aka_from_field()
            if aka:
                header_lines.append('AKA: ' + ', '.join(aka))
            header_lines.append('--]]')
            header_lines.append('')

            script = '\n'.join(header_lines) + lua_body

            return name, {
                'description': description,
                'display_name': display_name,
                'tier': tier,
                'script': script,
                'examples': examples,
                'aka': aka,
                'source': 'lua'
            }


# Test dialog standalone
if __name__ == "__main__":
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    dialog = PatternDialog()
    dialog.exec()
