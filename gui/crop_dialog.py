"""
eBay Crop Manager Dialog - Configure crop regions and output order.
"""

import sys
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QGroupBox, QPushButton, QDialogButtonBox, QLabel, QSpinBox,
    QHeaderView, QCheckBox, QAbstractItemView, QMessageBox, QWidget, QFrame,
    QComboBox, QInputDialog, QApplication
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor

# Add parent for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


class EbayCropDialog(QDialog):
    """Dialog for managing eBay crop settings and order."""

    # Default crops with their properties
    DEFAULT_CROPS = [
        {'side': 'front', 'region': 'seal', 'name': 'Front Seal', 'has_settings': True},
        {'side': 'front', 'region': 'full', 'name': 'Front Full', 'has_settings': False},
        {'side': 'front', 'region': 'left', 'name': 'Front Left', 'has_settings': False},
        {'side': 'front', 'region': 'center', 'name': 'Front Center', 'has_settings': False},
        {'side': 'front', 'region': 'right', 'name': 'Front Right', 'has_settings': False},
        {'side': 'back', 'region': 'seal', 'name': 'Back Seal', 'has_settings': True},
        {'side': 'back', 'region': 'full', 'name': 'Back Full', 'has_settings': False},
        {'side': 'back', 'region': 'left', 'name': 'Back Left', 'has_settings': False},
        {'side': 'back', 'region': 'center', 'name': 'Back Center', 'has_settings': False},
        {'side': 'back', 'region': 'right', 'name': 'Back Right', 'has_settings': False},
        {'side': 'front', 'region': 'serial_left', 'name': 'Left Serial', 'has_settings': True},
        {'side': 'front', 'region': 'serial_right', 'name': 'Right Serial', 'has_settings': True},
    ]

    # Keys that belong to a crop profile (per-denomination settings). Everything
    # else in config.yaml (crops %, options, ...) stays global.
    PROFILE_KEYS = ('crop_order', 'yolo_crops', 'include_serial_overlay', 'denomination',
                    'min_dimension', 'border_px', 'border_color')
    # Denominations offered in the profile's denomination selector. $5+ use the
    # two-letter serial prefix (series + district); $1/$2 use one letter.
    DENOMINATIONS = (1, 2, 5, 10, 20, 50, 100)

    def __init__(self, config, parent=None, preview_ctx=None, standalone=False,
                 wizard_ctx_factory=None, preview_is_sample=False,
                 sample_ctx_for_denom=None):
        super().__init__(parent)
        self.full_config = config if isinstance(config, dict) else {}
        self.preview_ctx = preview_ctx
        # When the preview is a built-in SAMPLE (not the user's real bill), swap it
        # to the chosen profile's denomination as they switch profiles/denomination.
        # sample_ctx_for_denom(denom) -> a new CropPreviewContext (or None).
        self._preview_is_sample = bool(preview_is_sample)
        self._sample_ctx_for_denom = sample_ctx_for_denom
        # When provided, a "Setup Wizard…" button launches the guided per-
        # denomination profile builder. The callable takes a sample folder and
        # returns a CropPreviewContext (the caller supplies the processor).
        self._wizard_ctx_factory = wizard_ctx_factory
        # Preview/canvas attrs default off; _build_preview_panel turns them on when
        # a preview context exists (it isn't built when no bill is available).
        self._interactive = False
        self._canvas = None
        self._canvas_side = None
        # standalone = opened from the Crop Detective tool, which doesn't
        # classify patterns, so the per-serial overlay can't draw one -- there the
        # toggle is relabeled to describe what it actually does: a 2x close-up crop.
        self.standalone = standalone
        self._preview_cache = None   # (bill_bgr, rect, crop_bgr) for re-render on resize
        self._preview_initialized = False  # first render is deferred to showEvent
        self._init_profiles()        # sets self.profiles, self.active_name, self.config
        self.setWindowTitle("Crop Manager")
        self.setMinimumSize(1000 if preview_ctx else 640, 560)
        # Give the dialog a full window frame with min/maximize buttons (a modal
        # child dialog otherwise shows only a close button on some window managers).
        self.setWindowFlags(Qt.Window | Qt.WindowMinMaxButtonsHint
                            | Qt.WindowSystemMenuHint | Qt.WindowCloseButtonHint)
        self._setup_ui()
        self._load_settings()
        self._refresh_profile_combo()
        self._open_large(preview_ctx)

    def _open_large(self, preview_ctx):
        """Open big: a larger bill/crop preview and room for all 12 crop rows,
        clamped to the screen so it still fits small laptops (e.g. 1366x768)."""
        try:
            screen = self.screen() or QApplication.primaryScreen()
            avail = screen.availableGeometry()
            want_w = 1500 if preview_ctx else 900
            want_h = 960
            w = min(want_w, max(self.minimumWidth(), avail.width() - 60))
            h = min(want_h, max(self.minimumHeight(), avail.height() - 60))
            self.resize(w, h)
        except Exception:
            pass

    def _init_profiles(self):
        """Load named crop profiles, migrating a legacy flat config into 'Default'."""
        profiles = self.full_config.get('crop_profiles')
        if profiles:
            self.profiles = {name: dict(p) for name, p in profiles.items()}
            self.active_name = self.full_config.get('active_crop_profile')
            if self.active_name not in self.profiles:
                self.active_name = next(iter(self.profiles))
        else:
            flat = {k: self.full_config[k] for k in self.PROFILE_KEYS if k in self.full_config}
            self.profiles = {'Default': flat}
            self.active_name = 'Default'
        # The dialog edits the active profile's flat dict in place.
        self.config = self.profiles[self.active_name]

    def _refresh_profile_combo(self):
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        self.profile_combo.addItems(list(self.profiles.keys()))
        self.profile_combo.setCurrentText(self.active_name)
        self.profile_combo.blockSignals(False)

    def _on_profile_combo(self, name):
        if name and name in self.profiles and name != self.active_name:
            self._switch_profile(name)

    def _switch_profile(self, name):
        self._sync_to_config()                          # capture table/seal edits first
        self.profiles[self.active_name] = self.config
        self.active_name = name
        self.config = self.profiles[name]
        self._load_settings()                           # rebuild table + panels
        self._maybe_reload_sample_preview()

    def _maybe_reload_sample_preview(self):
        """If the preview is a built-in sample (not the user's bill), swap it to the
        current profile's denomination sample so the shown bill matches."""
        if not (self._preview_is_sample and self._sample_ctx_for_denom):
            return
        try:
            ctx = self._sample_ctx_for_denom(self.config.get('denomination'))
        except Exception:
            ctx = None
        if ctx is not None:
            self.preview_ctx = ctx
            self._canvas_side = None   # force set_bill with the new bill
            self._refresh_preview()

    def _on_denomination_changed(self):
        if getattr(self, '_loading_denom', False):
            return
        self.config['denomination'] = self.denom_combo.currentData()
        self._maybe_reload_sample_preview()

    def _on_min_dim_changed(self):
        if getattr(self, '_loading_denom', False):
            return
        self.config['min_dimension'] = self.min_dim_spin.value()

    def _on_border_changed(self):
        if getattr(self, '_loading_denom', False):
            return
        self.config['border_px'] = self.border_px_spin.value()
        self._refresh_preview()

    def _border_color_hex(self) -> str:
        return str(self.config.get('border_color', '#000000') or '#000000')

    def _update_border_swatch(self):
        hexc = self._border_color_hex()
        self.border_color_btn.setStyleSheet(
            f"background-color: {hexc}; border: 1px solid #888;")
        self.border_color_btn.setText("")

    def _pick_border_color(self):
        from PySide6.QtWidgets import QColorDialog
        from PySide6.QtGui import QColor
        cur = QColor(self._border_color_hex())
        col = QColorDialog.getColor(cur, self, "Border / padding color")
        if col.isValid():
            self.config['border_color'] = col.name()   # '#rrggbb'
            self._update_border_swatch()
            self._refresh_preview()

    def _save_as_profile(self):
        import copy
        name, ok = QInputDialog.getText(self, "New Profile", "Profile name (e.g. $5 bills):")
        name = (name or "").strip()
        if not ok or not name:
            return
        if name in self.profiles:
            QMessageBox.warning(self, "Name in use", f"A profile named “{name}” already exists.")
            return
        # Every profile is tied to a denomination (it drives the serial format),
        # so require the choice up front.
        labels = [f"${d}" for d in self.DENOMINATIONS]
        label, ok2 = QInputDialog.getItem(
            self, "Denomination", f"Denomination for “{name}”:", labels, 0, False)
        if not ok2:
            return
        denom = self.DENOMINATIONS[labels.index(label)]

        self._sync_to_config()                          # capture current edits first
        self.profiles[self.active_name] = self.config
        self.profiles[name] = copy.deepcopy(self.config)
        self.profiles[name]['denomination'] = denom
        self.active_name = name
        self.config = self.profiles[name]
        self._refresh_profile_combo()
        self._load_settings()                           # reflect the new denom + settings

    def _rename_profile(self):
        name, ok = QInputDialog.getText(self, "Rename Profile", "New name:", text=self.active_name)
        name = (name or "").strip()
        if not ok or not name or name == self.active_name:
            return
        if name in self.profiles:
            QMessageBox.warning(self, "Name in use", f"A profile named “{name}” already exists.")
            return
        self.profiles[name] = self.profiles.pop(self.active_name)
        self.active_name = name
        self.config = self.profiles[name]
        self._refresh_profile_combo()

    def _delete_profile(self):
        if len(self.profiles) <= 1:
            QMessageBox.information(self, "Can't delete", "There must be at least one profile.")
            return
        if QMessageBox.question(self, "Delete Profile",
                                f"Delete the “{self.active_name}” profile?") != QMessageBox.Yes:
            return
        del self.profiles[self.active_name]
        self.active_name = next(iter(self.profiles))
        self.config = self.profiles[self.active_name]
        self._refresh_profile_combo()
        self._load_settings()

    def _open_wizard(self):
        """Launch the guided per-denomination profile builder. It writes finished
        profiles into this dialog's in-memory set (persisted when the dialog is
        OK'd via get_config). folder_setup=False: profile-building only, no crop-
        folder step (that's the standalone tool's job)."""
        from gui.crop_profile_wizard import CropProfileWizard
        wiz = CropProfileWizard(
            self._wizard_ctx_factory, self._wizard_save,
            existing_profiles=self.profiles, parent=self, folder_setup=False)
        wiz.exec()

    def _wizard_save(self, profiles, active):
        """Merge wizard-built profiles into this dialog (not config.yaml directly)."""
        self._sync_to_config()
        self.profiles[self.active_name] = self.config
        self.profiles.update(profiles)
        if active and active in self.profiles:
            self.active_name = active
            self.config = self.profiles[active]
        self._refresh_profile_combo()
        self._load_settings()

    def _setup_ui(self):
        """Setup the dialog UI."""
        outer = QHBoxLayout(self)
        layout = QVBoxLayout()
        outer.addLayout(layout, 1)

        # Profile bar: switch between named crop setups (e.g. $1 vs $5).
        prof = QHBoxLayout()
        prof.addWidget(QLabel("Profile:"))
        self.profile_combo = QComboBox()
        self.profile_combo.setToolTip("Switch between saved crop setups (e.g. $1, $5).")
        self.profile_combo.currentTextChanged.connect(self._on_profile_combo)
        prof.addWidget(self.profile_combo, 1)
        new_profile_btn = QPushButton("New Profile…"); new_profile_btn.clicked.connect(self._save_as_profile)
        new_profile_btn.setToolTip("Create a new profile, seeded from the current settings.\n"
                                   "(Your edits to the current profile are saved automatically — "
                                   "you don't need this to keep changes.)")
        rename_btn = QPushButton("Rename"); rename_btn.clicked.connect(self._rename_profile)
        del_btn = QPushButton("Delete"); del_btn.clicked.connect(self._delete_profile)
        prof.addWidget(new_profile_btn); prof.addWidget(rename_btn); prof.addWidget(del_btn)
        if self._wizard_ctx_factory is not None:
            prof.addSpacing(12)
            wiz_btn = QPushButton("Setup Wizard…")
            wiz_btn.setToolTip("Guided, crop-by-crop setup of a profile for a "
                               "denomination, on a built-in sample bill.")
            wiz_btn.clicked.connect(self._open_wizard)
            prof.addWidget(wiz_btn)
        prof.addStretch()
        layout.addLayout(prof)

        # Second row: the per-profile OUTPUT settings. Kept off the profile row so
        # the left column doesn't need to be wide enough for everything at once.
        prof2 = QHBoxLayout()

        # Denomination for this profile -> drives the serial-number format
        # ($5+ have a two-letter prefix). Stored per profile.
        prof2.addWidget(QLabel("Denomination:"))
        self.denom_combo = QComboBox()
        self.denom_combo.setToolTip("Bill denomination for this profile. $5 and up have a\n"
                                    "two-letter serial prefix (series + district); $1/$2 have one.\n"
                                    "Reading serials with the wrong setting drops or misreads a letter.")
        for d in self.DENOMINATIONS:
            self.denom_combo.addItem(f"${d}", d)
        self.denom_combo.currentIndexChanged.connect(self._on_denomination_changed)
        prof2.addWidget(self.denom_combo)

        # Global minimum crop dimension: ANY crop whose shorter side is under this
        # gets black-bar padding so it clears eBay's 500px floor (not just overlay
        # serial crops). 0 disables padding.
        prof2.addSpacing(16)
        prof2.addWidget(QLabel("Min crop size:"))
        self.min_dim_spin = QSpinBox()
        self.min_dim_spin.setRange(0, 4000)
        self.min_dim_spin.setSingleStep(50)
        self.min_dim_spin.setSuffix(" px")
        self.min_dim_spin.setToolTip(
            "Minimum size (px) for every saved crop. Any crop whose shorter side is\n"
            "under this is centered on a black canvas to reach it -- so eBay won't\n"
            "reject it for being under 500px. Applies to ALL crops. 0 = no padding.")
        self.min_dim_spin.valueChanged.connect(self._on_min_dim_changed)
        prof2.addWidget(self.min_dim_spin)

        # Always-on border (px) around EVERY crop + the pad/border color.
        prof2.addSpacing(16)
        prof2.addWidget(QLabel("Border:"))
        self.border_px_spin = QSpinBox()
        self.border_px_spin.setRange(0, 400)
        self.border_px_spin.setSingleStep(5)
        self.border_px_spin.setSuffix(" px")
        self.border_px_spin.setToolTip(
            "Draw a solid border this many pixels wide around EVERY saved crop,\n"
            "in the color at right. 0 = no border. (The min-size padding uses the\n"
            "same color.)")
        self.border_px_spin.valueChanged.connect(self._on_border_changed)
        prof2.addWidget(self.border_px_spin)
        self.border_color_btn = QPushButton()
        self.border_color_btn.setFixedWidth(44)
        self.border_color_btn.setToolTip("Border / padding color. Click to change.")
        self.border_color_btn.clicked.connect(self._pick_border_color)
        prof2.addWidget(self.border_color_btn)
        prof2.addStretch()
        layout.addLayout(prof2)

        # Instructions
        instructions = QLabel(
            "Configure which crops are generated and their output order.\n"
            "The order number determines the filename suffix (e.g., _01.jpg, _02.jpg).\n"
            + ("Select a crop to preview it on a sample bill; seal crops have size "
               "and offset settings." if self.preview_ctx else
               "Seal crops have additional size and offset settings.")
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)

        # Crop order table
        order_group = QGroupBox("Crop Order")
        order_layout = QVBoxLayout(order_group)

        self.crop_table = QTableWidget()
        # No "Settings" column: almost every crop now has settings (seal/serial
        # offsets or fixed box, thirds overlap), so the checkmark no longer tells
        # you anything — select a row to see its settings below.
        self.crop_table.setColumnCount(3)
        self.crop_table.setHorizontalHeaderLabels(["Enabled", "Crop", "Order"])
        self.crop_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.crop_table.setSelectionMode(QAbstractItemView.SingleSelection)

        header = self.crop_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)

        order_layout.addWidget(self.crop_table)

        # Move up/down buttons
        btn_layout = QHBoxLayout()
        move_up_btn = QPushButton("Move Up")
        move_up_btn.clicked.connect(self._move_up)
        btn_layout.addWidget(move_up_btn)

        move_down_btn = QPushButton("Move Down")
        move_down_btn.clicked.connect(self._move_down)
        btn_layout.addWidget(move_down_btn)

        btn_layout.addStretch()

        reset_order_btn = QPushButton("Reset to Default Order")
        reset_order_btn.clicked.connect(self._reset_order)
        btn_layout.addWidget(reset_order_btn)

        order_layout.addLayout(btn_layout)
        # Let the crop table take the spare vertical space so a tall window shows
        # all 12 crop rows without scrolling.
        self.crop_table.setMinimumHeight(150)  # scrolls; keeps the dialog fitting 150% / 1366x768
        layout.addWidget(order_group, 1)

        # Front Seal Settings
        front_seal_group = QGroupBox("Front Seal Settings")
        self.front_seal_group = front_seal_group
        front_seal_layout = QHBoxLayout(front_seal_group)

        front_seal_layout.addWidget(QLabel("Width:"))
        self.front_seal_width = QSpinBox()
        self.front_seal_width.setRange(100, 2000)
        self.front_seal_width.setSuffix(" px")
        front_seal_layout.addWidget(self.front_seal_width)

        front_seal_layout.addWidget(QLabel("Height:"))
        self.front_seal_height = QSpinBox()
        self.front_seal_height.setRange(100, 2000)
        self.front_seal_height.setSuffix(" px")
        front_seal_layout.addWidget(self.front_seal_height)

        front_seal_layout.addWidget(QLabel("Offset X:"))
        self.front_seal_offset_x = QSpinBox()
        self.front_seal_offset_x.setRange(-500, 500)
        self.front_seal_offset_x.setSuffix(" px")
        self.front_seal_offset_x.setToolTip("Positive = shift right, Negative = shift left")
        front_seal_layout.addWidget(self.front_seal_offset_x)

        front_seal_layout.addWidget(QLabel("Offset Y:"))
        self.front_seal_offset_y = QSpinBox()
        self.front_seal_offset_y.setRange(-500, 500)
        self.front_seal_offset_y.setSuffix(" px")
        self.front_seal_offset_y.setToolTip("Positive = shift up, Negative = shift down")
        front_seal_layout.addWidget(self.front_seal_offset_y)

        front_seal_layout.addSpacing(12)
        self._add_fixed_cb(front_seal_layout, 'front_seal')
        front_seal_layout.addStretch()
        layout.addWidget(front_seal_group)

        # Back Seal Settings
        back_seal_group = QGroupBox("Back Seal Settings")
        self.back_seal_group = back_seal_group
        back_seal_layout = QHBoxLayout(back_seal_group)

        back_seal_layout.addWidget(QLabel("Width:"))
        self.back_seal_width = QSpinBox()
        self.back_seal_width.setRange(100, 2000)
        self.back_seal_width.setSuffix(" px")
        back_seal_layout.addWidget(self.back_seal_width)

        back_seal_layout.addWidget(QLabel("Height:"))
        self.back_seal_height = QSpinBox()
        self.back_seal_height.setRange(100, 2000)
        self.back_seal_height.setSuffix(" px")
        back_seal_layout.addWidget(self.back_seal_height)

        back_seal_layout.addWidget(QLabel("Offset X:"))
        self.back_seal_offset_x = QSpinBox()
        self.back_seal_offset_x.setRange(-500, 500)
        self.back_seal_offset_x.setSuffix(" px")
        self.back_seal_offset_x.setToolTip("Positive = shift right, Negative = shift left")
        back_seal_layout.addWidget(self.back_seal_offset_x)

        back_seal_layout.addWidget(QLabel("Offset Y:"))
        self.back_seal_offset_y = QSpinBox()
        self.back_seal_offset_y.setRange(-500, 500)
        self.back_seal_offset_y.setSuffix(" px")
        self.back_seal_offset_y.setToolTip("Positive = shift up, Negative = shift down")
        back_seal_layout.addWidget(self.back_seal_offset_y)

        back_seal_layout.addSpacing(12)
        self._add_fixed_cb(back_seal_layout, 'back_seal')
        back_seal_layout.addStretch()
        layout.addWidget(back_seal_group)

        # Third-crop overlap adjustments (contextual: shown for the selected
        # left/center/right crop). Lets a boundary-straddling defect be pulled
        # fully into one third by overlapping into the center.
        self.thirds_group = QGroupBox("Third-Crop Overlap")
        tg = QHBoxLayout(self.thirds_group)
        self.lbl_left_inner = QLabel("Extend inner edge right:")
        tg.addWidget(self.lbl_left_inner)
        self.left_inner = QSpinBox()
        self.left_inner.setRange(-1000, 1000)
        self.left_inner.setSuffix(" px")
        self.left_inner.setToolTip("Grow the Left crop's inner (right) edge toward "
                                   "center. Positive = more overlap with the center crop.")
        tg.addWidget(self.left_inner)
        self.lbl_right_inner = QLabel("Extend inner edge left:")
        tg.addWidget(self.lbl_right_inner)
        self.right_inner = QSpinBox()
        self.right_inner.setRange(-1000, 1000)
        self.right_inner.setSuffix(" px")
        self.right_inner.setToolTip("Grow the Right crop's inner (left) edge toward "
                                    "center. Positive = more overlap with the center crop.")
        tg.addWidget(self.right_inner)
        self.lbl_center_left = QLabel("Expand left:")
        tg.addWidget(self.lbl_center_left)
        self.center_left = QSpinBox()
        self.center_left.setRange(-1000, 1000)
        self.center_left.setSuffix(" px")
        self.center_left.setToolTip("Expand the Center crop's left edge outward.")
        tg.addWidget(self.center_left)
        self.lbl_center_right = QLabel("Expand right:")
        tg.addWidget(self.lbl_center_right)
        self.center_right = QSpinBox()
        self.center_right.setRange(-1000, 1000)
        self.center_right.setSuffix(" px")
        self.center_right.setToolTip("Expand the Center crop's right edge outward.")
        tg.addWidget(self.center_right)
        tg.addStretch()
        for sp in (self.left_inner, self.right_inner, self.center_left, self.center_right):
            sp.valueChanged.connect(self._on_thirds_changed)
        self.thirds_group.setVisible(False)
        layout.addWidget(self.thirds_group)

        # Per-serial settings (contextual, like the seal settings): size + offset
        # for the left and right serial crops.
        self.serial_left_group = self._build_serial_settings_group("Left Serial Settings", "left")
        layout.addWidget(self.serial_left_group)
        self.serial_right_group = self._build_serial_settings_group("Right Serial Settings", "right")
        layout.addWidget(self.serial_right_group)

        # Short explainer: anchored (seal/serial) vs thirds crops.
        note = QLabel(
            "Seal and serial crops anchor to features the detection model finds, so "
            "they stay aligned even when a scan shifts — but they only work on "
            "denominations in the model ($1). Left / Center / Right are plain thirds "
            "of the bill and work on any note.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#888; font-size:11px")
        layout.addWidget(note)

        # Prominent batch-run action on its own row (an ActionRole button in the
        # button box below was too easy to miss next to OK/Cancel). Runs the crop
        # batch on a folder using this profile's current (even unsaved) settings,
        # so there's no need to open the standalone crop tool.
        run_row = QHBoxLayout()
        run_batch_btn = QPushButton("▶  Run on Folder…")
        run_batch_btn.setToolTip("Crop a whole folder of bill scans now, using this "
                                 "profile's settings.")
        run_batch_btn.clicked.connect(self._run_on_folder)
        run_row.addWidget(run_batch_btn)
        run_row.addStretch()
        layout.addLayout(run_row)

        # Dialog buttons
        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(self._save_and_close)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

        # Row selection drives the contextual editors (thirds group, seal
        # emphasis) and, when available, the live preview.
        self.crop_table.itemSelectionChanged.connect(self._on_row_selected)

        # Live preview panel (only when a sample bill was supplied). Give it stretch
        # so it (and the bill image) grows as the window is enlarged/maximized.
        if self.preview_ctx:
            outer.addWidget(self._build_preview_panel(), 1)
            for spin in (self.front_seal_width, self.front_seal_height,
                         self.front_seal_offset_x, self.front_seal_offset_y,
                         self.back_seal_width, self.back_seal_height,
                         self.back_seal_offset_x, self.back_seal_offset_y):
                spin.valueChanged.connect(self._refresh_preview)

    def _build_preview_panel(self) -> QWidget:
        from PySide6.QtWidgets import QSizePolicy
        panel = QWidget()
        panel.setMinimumWidth(360)
        v = QVBoxLayout(panel)
        title = QLabel("Preview")
        title.setStyleSheet("font-weight:bold")
        v.addWidget(title)
        self.preview_hint = QLabel("Select a crop to preview it on a sample bill.")
        self.preview_hint.setWordWrap(True)
        self.preview_hint.setStyleSheet("color:#888")
        v.addWidget(self.preview_hint)

        # The bill preview is INTERACTIVE wherever there's a sample to show: the
        # selected seal/serial box drags/resizes directly on the bill (writing back
        # to the same spinboxes) and thirds edges drag. Enabled for both the
        # standalone crop tool AND the main app (this panel is only built when a
        # preview context exists). Both share _refresh_preview.
        self._interactive = True
        self._canvas = None
        self._canvas_side = None
        if self._interactive:
            from gui.crop_canvas import CropCanvas
            v.addWidget(QLabel("Region on the bill  (drag the blue box to adjust):"))
            self._canvas = CropCanvas()
            self._canvas.setMinimumHeight(200)
            self._canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            self._canvas.geometryChanged.connect(self._on_canvas_drag)
            v.addWidget(self._canvas, 3)
        else:
            v.addWidget(QLabel("Region on the bill:"))
        self.preview_bill = QLabel()
        self.preview_bill.setMinimumHeight(180)
        self.preview_bill.setAlignment(Qt.AlignCenter)
        self.preview_bill.setFrameShape(QFrame.Box)
        self.preview_bill.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        if not self._interactive:
            # Bill preview gets the extra vertical space when the window grows.
            v.addWidget(self.preview_bill, 3)

        v.addWidget(QLabel("Resulting crop:"))
        self.preview_crop = QLabel()
        self.preview_crop.setMinimumHeight(150)
        self.preview_crop.setAlignment(Qt.AlignCenter)
        self.preview_crop.setFrameShape(QFrame.Box)
        self.preview_crop.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        v.addWidget(self.preview_crop, 2)

        self.preview_info = QLabel("")
        self.preview_info.setStyleSheet("color:#888")
        v.addWidget(self.preview_info)
        return panel

    def showEvent(self, event):
        super().showEvent(event)
        # The first preview render happens during __init__, before the dialog has
        # its final laid-out geometry, so the labels report oversized sizeHint
        # widths; the pixmap is scaled too large and then clipped to the real
        # (smaller) label -- which looks like a zoomed-in crop of the bill's
        # middle. Re-render once the layout has settled so the full bill fits
        # from the first open (previously only a manual resize/maximize fixed it).
        if not self._preview_initialized:
            self._preview_initialized = True
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, self._refresh_preview)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Re-render the preview to fill the (possibly larger) labels. The
        # interactive canvas refits itself, so only the resulting-crop label needs
        # redrawing there; the static path redraws both.
        if getattr(self, '_preview_cache', None):
            bill, rect, crop = self._preview_cache
            if not getattr(self, '_interactive', False):
                self._show_bill_with_rect(bill, rect)
            self._show_crop(crop)

    def _build_serial_settings_group(self, title, which) -> QWidget:
        """Width/height/offset settings for one serial crop (mirrors the seals)."""
        if not hasattr(self, 'serial_spins'):
            self.serial_spins = {}
        if not hasattr(self, 'serial_overlay_cbs'):
            self.serial_overlay_cbs = {}
        if not hasattr(self, 'serial_zoom_cbs'):
            self.serial_zoom_cbs = {}
        if not hasattr(self, 'serial_border_cbs'):
            self.serial_border_cbs = {}
        box = QGroupBox(title)
        outer = QVBoxLayout(box)
        # Spins on one row...
        lay = QHBoxLayout()
        outer.addLayout(lay)
        spins = {}

        def add(label, key, lo, hi, tip):
            lay.addWidget(QLabel(label))
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setSuffix(" px")
            sp.setToolTip(tip)
            sp.valueChanged.connect(lambda _=0, w=which: self._on_serial_setting_changed(w))
            lay.addWidget(sp)
            spins[key] = sp

        add("Width:", 'min_width', 0, 2000, "Minimum crop width (0 = natural size).")
        add("Height:", 'min_height', 0, 2000, "Minimum crop height (0 = natural size).")
        add("Offset X:", 'offset_x', -500, 500, "Positive = shift right.")
        add("Offset Y:", 'offset_y', -500, 500, "Positive = shift up.")
        lay.addStretch()

        # Three independent per-serial toggles, each on its own line (long labels
        # otherwise ran off the row): 2× zoom, draw pattern overlay, black border.
        zoom_cb = QCheckBox("2× zoom (close-up crop)")
        zoom_cb.setToolTip(
            "On = a tight, 2× magnified close-up of the serial (the serial is the\n"
            "focus). Off = a plain crop at the bill's native scale (wider, less\n"
            "zoomed). Independent of the overlay and border options.")
        zoom_cb.toggled.connect(lambda _=False, w=which: self._on_serial_setting_changed(w))
        outer.addWidget(zoom_cb)
        self.serial_zoom_cbs[which] = zoom_cb

        # Draw-pattern-overlay (boxes / arcs / X) -- MAIN APP only; the standalone
        # tool doesn't classify, so it has no set pattern to draw.
        if not self.standalone:
            overlay_cb = QCheckBox("Draw pattern overlay")
            overlay_cb.setToolTip(
                "During processing, draw the set-pattern overlay (boxes, arcs, X\n"
                "marks) on this serial crop — one crop per pattern chosen via\n"
                "right-click \"Set Pattern(s)…\" in the results list. Zoom is a\n"
                "separate toggle above.\n\n"
                "(No effect on batch/standalone crops, which have no set pattern.)")
            overlay_cb.toggled.connect(lambda _=False, w=which: self._on_serial_setting_changed(w))
            outer.addWidget(overlay_cb)
            self.serial_overlay_cbs[which] = overlay_cb

        # Black-border toggle for THIS serial crop.
        # On: save this serial twice -- the un-bordered close-up plus a black-
        # bordered (padded-to-min) copy. Off: just the close-up.
        border_cb = QCheckBox("Also save with black border")
        border_cb.setToolTip(
            "On: save this serial crop twice — the un-bordered close-up AND a\n"
            "black-bordered copy padded to Min crop size (eBay-ready).\n"
            "Off: just the un-bordered close-up.\n"
            "(The bordered copy needs Min crop size > 0 to show a border.)")
        border_cb.toggled.connect(lambda _=False, w=which: self._on_serial_setting_changed(w))
        outer.addWidget(border_cb)
        self.serial_border_cbs[which] = border_cb

        self._add_fixed_cb(outer, 'serial_' + which)

        self.serial_spins[which] = spins
        box.setVisible(False)
        return box

    def _on_serial_setting_changed(self, which):
        if getattr(self, '_loading_serial', False):
            return
        node = self.config.setdefault('yolo_crops', {}).setdefault('serial_' + which, {})
        for key, sp in self.serial_spins[which].items():
            node[key] = sp.value()
        node['zoom'] = self.serial_zoom_cbs[which].isChecked()
        if which in self.serial_overlay_cbs:   # main app only (no boxes standalone)
            node['overlay'] = self.serial_overlay_cbs[which].isChecked()
        node['border'] = self.serial_border_cbs[which].isChecked()
        self._refresh_preview()

    def _load_settings(self):
        """Load current settings from config."""
        # Denomination selector (per profile)
        if hasattr(self, 'denom_combo'):
            self._loading_denom = True
            idx = self.denom_combo.findData(self.config.get('denomination', 1))
            self.denom_combo.setCurrentIndex(idx if idx >= 0 else 0)
            if hasattr(self, 'min_dim_spin'):
                self.min_dim_spin.setValue(int(self.config.get('min_dimension', 500) or 0))
            if hasattr(self, 'border_px_spin'):
                self.border_px_spin.setValue(int(self.config.get('border_px', 0) or 0))
                self._update_border_swatch()
            self._loading_denom = False

        # Get current crop order from config
        crop_order = self.config.get('crop_order', [])

        # Build ordered list based on config, then add any missing crops
        ordered_crops = []
        seen = set()

        for side, region in crop_order:
            for crop in self.DEFAULT_CROPS:
                if crop['side'] == side and crop['region'] == region:
                    ordered_crops.append(crop.copy())
                    seen.add((side, region))
                    break

        # Add any crops not in the config order
        for crop in self.DEFAULT_CROPS:
            key = (crop['side'], crop['region'])
            if key not in seen:
                ordered_crops.append(crop.copy())

        # Populate table
        self.crop_table.setRowCount(len(ordered_crops))
        for i, crop in enumerate(ordered_crops):
            # Enabled checkbox - enabled if in the current crop_order
            enabled_check = QCheckBox()
            key = (crop['side'], crop['region'])
            is_in_order = key in seen
            enabled_check.setChecked(is_in_order)
            enabled_check.stateChanged.connect(self._update_order_numbers)
            self.crop_table.setCellWidget(i, 0, enabled_check)

            # Crop name
            name_item = QTableWidgetItem(crop['name'])
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            name_item.setData(Qt.UserRole, crop)
            self.crop_table.setItem(i, 1, name_item)

            # Order number (1-based)
            order_item = QTableWidgetItem(f"{i + 1:02d}")
            order_item.setFlags(order_item.flags() & ~Qt.ItemIsEditable)
            order_item.setTextAlignment(Qt.AlignCenter)
            self.crop_table.setItem(i, 2, order_item)

        # Load seal settings
        yolo_crops = self.config.get('yolo_crops', {})

        # Front seal
        front_seal = yolo_crops.get('front_seal', {})
        self.front_seal_width.setValue(front_seal.get('min_width', 0))
        self.front_seal_height.setValue(front_seal.get('min_height', 0))
        self.front_seal_offset_x.setValue(front_seal.get('offset_x', 0))
        self.front_seal_offset_y.setValue(front_seal.get('offset_y', 0))

        # Back seal
        back_seal = yolo_crops.get('back_seal', {})
        self.back_seal_width.setValue(back_seal.get('width', 500))
        self.back_seal_height.setValue(back_seal.get('height', 500))
        self.back_seal_offset_x.setValue(back_seal.get('offset_x', 0))
        self.back_seal_offset_y.setValue(back_seal.get('offset_y', 0))

        # Serial crops: enabled if in crop_order; legacy configs (old single
        # serial overlay via include_serial_overlay, no serial rows) migrate to
        # BOTH serial crops enabled.
        crop_keys = [tuple(c) for c in self.config.get('crop_order', [])]
        has_serial_rows = any(k in crop_keys for k in (('front', 'serial_left'), ('front', 'serial_right')))
        legacy_on = self.config.get('include_serial_overlay', True)
        for i in range(self.crop_table.rowCount()):
            crop = self.crop_table.item(i, 1).data(Qt.UserRole)
            if crop['region'] in ('serial_left', 'serial_right'):
                cb = self.crop_table.cellWidget(i, 0)
                if cb:
                    if has_serial_rows:
                        cb.setChecked((crop['side'], crop['region']) in crop_keys)
                    else:
                        cb.setChecked(bool(legacy_on))   # migrate: enable both

        # Load per-serial size/offset settings
        self._loading_serial = True
        for which in ('left', 'right'):
            sc = yolo_crops.get('serial_' + which, {})
            spins = self.serial_spins[which]
            spins['min_width'].setValue(sc.get('min_width', 500))
            spins['min_height'].setValue(sc.get('min_height', 0))
            spins['offset_x'].setValue(sc.get('offset_x', 0))
            spins['offset_y'].setValue(sc.get('offset_y', 0))
            self.serial_zoom_cbs[which].setChecked(bool(sc.get('zoom', True)))
            if which in self.serial_overlay_cbs:
                self.serial_overlay_cbs[which].setChecked(bool(sc.get('overlay', False)))
            self.serial_border_cbs[which].setChecked(bool(sc.get('border', True)))
        self._loading_serial = False

        # Update order numbers based on enabled state
        self._update_order_numbers()

        # Select the first crop so the contextual editors populate immediately.
        if self.crop_table.rowCount():
            self.crop_table.selectRow(0)
            self._on_row_selected()

    # ------------------------------------------------------------------
    # Contextual editors + live preview
    # ------------------------------------------------------------------
    def _on_row_selected(self):
        self._update_seal_groups()
        self._update_thirds_group()
        self._update_serial_group()
        self._refresh_preview()

    def _update_serial_group(self):
        crop = self._selected_crop()
        region = crop['region'] if crop else None
        self.serial_left_group.setVisible(region == 'serial_left')
        self.serial_right_group.setVisible(region == 'serial_right')
        if region in ('serial_left', 'serial_right'):
            self._load_fixed_cb(region)

    def _load_fixed_cb(self, key):
        """Reflect the config's fixed/anchored mode in the key's checkbox + spins."""
        from dollar_detective import crop_geometry as cg
        cb = self.fixed_cbs.get(key)
        if cb is None:
            return
        self._loading_fixed = True
        cb.setChecked(cg.is_fixed(self.config, key))
        self._loading_fixed = False
        self._sync_fixed_enabled(key)

    def _update_thirds_group(self):
        """Show the overlap knobs relevant to the selected left/center/right crop."""
        crop = self._selected_crop()
        region = crop['region'] if crop else None
        is_third = region in ('left', 'center', 'right')
        self.thirds_group.setVisible(is_third)
        if not is_third:
            self._active_thirds = None
            return
        side = crop['side']
        self._active_thirds = (side, region)
        self.thirds_group.setTitle(f"Third-Crop Overlap — {crop['name']}")
        stored = (((self.config.get('yolo_crops') or {}).get('thirds') or {}).get(side) or {})
        # Toggle which knobs are visible for this region
        show_left = region == 'left'
        show_right = region == 'right'
        show_center = region == 'center'
        self.lbl_left_inner.setVisible(show_left); self.left_inner.setVisible(show_left)
        self.lbl_right_inner.setVisible(show_right); self.right_inner.setVisible(show_right)
        self.lbl_center_left.setVisible(show_center); self.center_left.setVisible(show_center)
        self.lbl_center_right.setVisible(show_center); self.center_right.setVisible(show_center)
        # Load stored values without triggering write-back
        for sp, key in ((self.left_inner, 'left_inner'), (self.right_inner, 'right_inner'),
                        (self.center_left, 'center_left'), (self.center_right, 'center_right')):
            sp.blockSignals(True)
            sp.setValue(int(stored.get(key, 0)))
            sp.blockSignals(False)

    def _on_thirds_changed(self):
        if not getattr(self, '_active_thirds', None):
            return
        side, region = self._active_thirds
        node = self.config.setdefault('yolo_crops', {}).setdefault('thirds', {}).setdefault(side, {})
        if region == 'left':
            node['left_inner'] = self.left_inner.value()
        elif region == 'right':
            node['right_inner'] = self.right_inner.value()
        elif region == 'center':
            node['center_left'] = self.center_left.value()
            node['center_right'] = self.center_right.value()
        self._refresh_preview()

    def _selected_crop(self):
        row = self.crop_table.currentRow()
        if row < 0:
            return None
        item = self.crop_table.item(row, 1)
        return item.data(Qt.UserRole) if item else None

    def _update_seal_groups(self):
        """Show a seal's settings only when that seal crop is selected, matching
        the contextual thirds group (avoids implying the seal knobs belong to
        whatever crop is selected)."""
        crop = self._selected_crop()
        side = crop['side'] if crop else None
        is_seal = bool(crop and crop['region'] == 'seal')
        self.front_seal_group.setVisible(is_seal and side == 'front')
        self.back_seal_group.setVisible(is_seal and side == 'back')
        if is_seal:
            self._load_fixed_cb('front_seal' if side == 'front' else 'back_seal')

    def _border_bgr(self):
        h = self._border_color_hex().lstrip('#')
        try:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        except (ValueError, IndexError):
            r, g, b = 0, 0, 0
        return (b, g, r)

    def _crop_with_border(self, cropimg):
        """Mirror generate_crops' _write: apply the always-on border + min-size pad
        (in the border color) so the preview shows what actually gets saved."""
        if cropimg is None or getattr(cropimg, 'size', 0) == 0:
            return cropimg
        import cv2
        bgr = self._border_bgr()
        out = cropimg
        bpx = int(self.config.get('border_px', 0) or 0)
        if bpx > 0:
            out = cv2.copyMakeBorder(out, bpx, bpx, bpx, bpx,
                                     cv2.BORDER_CONSTANT, value=bgr)
        min_dim = int(self.config.get('min_dimension', 500) or 0)
        if min_dim > 0:
            from dollar_detective.serial_overlay import pad_to_min
            out = pad_to_min(out, min_size=min_dim, color=bgr)
        return out

    def _current_config_overrides(self):
        import copy
        cfg = copy.deepcopy(self.config) if isinstance(self.config, dict) else {}
        yc = cfg.get('yolo_crops') or {}
        yc.setdefault('front_seal', {})
        yc.setdefault('back_seal', {})
        yc['front_seal']['min_width'] = self.front_seal_width.value()
        yc['front_seal']['min_height'] = self.front_seal_height.value()
        yc['front_seal']['offset_x'] = self.front_seal_offset_x.value()
        yc['front_seal']['offset_y'] = self.front_seal_offset_y.value()
        yc['back_seal']['width'] = self.back_seal_width.value()
        yc['back_seal']['height'] = self.back_seal_height.value()
        yc['back_seal']['offset_x'] = self.back_seal_offset_x.value()
        yc['back_seal']['offset_y'] = self.back_seal_offset_y.value()
        cfg['yolo_crops'] = yc
        return cfg

    def _refresh_preview(self):
        if not self.preview_ctx:
            return
        crop = self._selected_crop()
        if not crop:
            return
        side, region = crop['side'], crop['region']
        if not self.preview_ctx.has_side(side):
            self.preview_hint.setText(f"No {side} sample bill available for preview.")
            self.preview_bill.clear()
            self.preview_crop.clear()
            self.preview_info.clear()
            self._preview_cache = None
            return
        self.preview_hint.setText(f"{crop['name']}  ({side} / {region})")
        overrides = self._current_config_overrides()
        bill, rect, cropimg = self.preview_ctx.render(side, region, overrides)
        if bill is None:
            return
        disp = self._crop_with_border(cropimg)   # show border/min-pad as it'll save
        self._preview_cache = (bill, rect, disp)   # for resize re-render
        if self._interactive and self._canvas is not None:
            self._draw_canvas(side, region, bill, rect, overrides)
        else:
            self._show_bill_with_rect(bill, rect)
        self._show_crop(disp)
        if rect:
            x1, y1, x2, y2 = rect
            self.preview_info.setText(f"crop region: {x2 - x1}×{y2 - y1}px  @ ({x1}, {y1})")
        else:
            self.preview_info.setText("(no region for this crop on the sample)")

    # ------------------------------------------------------------------
    # Interactive canvas (standalone crop tool): drag the box on the bill
    # ------------------------------------------------------------------
    _DRAGGABLE_BY_SIDE = {
        'front': ['seal', 'serial_left', 'serial_right'],
        'back': ['seal'],
    }

    def _draw_canvas(self, side, region, bill, rect, overrides):
        """Show the sample bill in the canvas with the selected region editable:
        seal/serial as a movable/resizable box, thirds as constrained boundary
        edges, full as a static outline. (No faint 'other region' outlines -- they
        read as stray ghost boxes when switching crops.)"""
        from dollar_detective import crop_geometry as cg
        if self._canvas_side != side:
            self._canvas.set_bill(bill)
            self._canvas_side = side
        if region in cg.THIRDS_REGIONS:
            self._canvas.show_region(rect, others=[], editable=True,
                                     mode="edges", edges=cg.thirds_edges(region))
            which = ("its right edge" if region == 'left'
                     else "its left edge" if region == 'right' else "either side")
            self.preview_hint.setText(
                f"{self._selected_crop()['name']} — drag {which} to overlap into the "
                "neighbouring crop.")
        elif cg.is_draggable(side, region):
            self._canvas.show_region(rect, others=[], editable=True, mode="box")
        else:
            self._canvas.show_region(rect, others=[], editable=False)
            self.preview_hint.setText(
                f"{self._selected_crop()['name']}  ({side} / {region}) — "
                "this crop follows the bill automatically and isn't dragged.")

    # --- fixed (hand-placed) box toggle ----------------------------------
    def _add_fixed_cb(self, layout, key):
        """Add a 'Fixed box' checkbox for a seal/serial settings group."""
        if not hasattr(self, 'fixed_cbs'):
            self.fixed_cbs = {}
        cb = QCheckBox("Fixed box")
        cb.setToolTip(
            "Place this crop by hand — drag it on the bill — instead of anchoring\n"
            "to the detected seal/serial. Use for denominations the ($1-trained)\n"
            "model can't find. The size/offset boxes don't apply to a fixed crop.")
        cb.toggled.connect(lambda _on, k=key: self._on_fixed_toggled(k))
        layout.addWidget(cb)
        self.fixed_cbs[key] = cb

    def _spins_for_key(self, key):
        if key == 'front_seal':
            return [self.front_seal_width, self.front_seal_height,
                    self.front_seal_offset_x, self.front_seal_offset_y]
        if key == 'back_seal':
            return [self.back_seal_width, self.back_seal_height,
                    self.back_seal_offset_x, self.back_seal_offset_y]
        which = 'left' if key == 'serial_left' else 'right'
        return list(self.serial_spins.get(which, {}).values())

    def _sync_fixed_enabled(self, key):
        """Grey out the size/offset spins when the crop is a fixed box."""
        from dollar_detective import crop_geometry as cg
        fixed = cg.is_fixed(self.config, key)
        for sp in self._spins_for_key(key):
            sp.setEnabled(not fixed)

    def _region_side_for_key(self, key):
        if key == 'back_seal':
            return 'back', 'seal'
        if key == 'front_seal':
            return 'front', 'seal'
        return 'front', key   # serial_left / serial_right

    def _on_fixed_toggled(self, key):
        if getattr(self, '_loading_fixed', False):
            return
        from dollar_detective import crop_geometry as cg
        side, region = self._region_side_for_key(key)
        if self.fixed_cbs[key].isChecked():
            rect = None
            if self.preview_ctx and self.preview_ctx.has_side(side):
                rect = self.preview_ctx.render(side, region,
                                               self._current_config_overrides())[1]
            if rect is not None:
                h, w = self.preview_ctx.imgs[side].shape[:2]
                cg.set_fixed(self.config, key, tuple(rect), w, h)
            else:
                # No preview to seed from -> a sensible centred default box.
                cg.apply_updates(self.config, key,
                                 {'mode': 'fixed',
                                  'fixed': {'x': 0.35, 'y': 0.3, 'w': 0.3, 'h': 0.4}})
        else:
            cg.clear_fixed(self.config, key)
            if key in ('serial_left', 'serial_right'):
                self._on_serial_setting_changed(key.split('_')[1])  # re-write spins
        self._sync_fixed_enabled(key)
        self._refresh_preview()

    def _on_canvas_drag(self, dragged_rect):
        """A box drag/resize finished: invert it to config and push the values
        into the matching spinboxes (which re-renders the preview)."""
        from dollar_detective import crop_geometry as cg
        crop = self._selected_crop()
        if not crop:
            return
        side, region = crop['side'], crop['region']
        overrides = self._current_config_overrides()
        # A fixed (hand-placed) box: store the dragged rect as fractions directly.
        key0 = cg.region_config_key(side, region)
        if key0 is not None and cg.is_fixed(self.config, key0):
            if self.preview_ctx and self.preview_ctx.has_side(side):
                h, w = self.preview_ctx.imgs[side].shape[:2]
                cg.set_fixed(self.config, key0, tuple(dragged_rect), w, h)
                self._refresh_preview()
            return
        # Thirds: dragging a boundary edge maps to the overlap spinboxes.
        if region in cg.THIRDS_REGIONS:
            render = lambda c: self.preview_ctx.render(side, region, c)[1]
            base = cg.base_thirds_rect(render, overrides, side)
            if base is None:
                return
            self._apply_thirds_drag(side, region,
                                    cg.invert_thirds(base, tuple(dragged_rect), region))
            return
        key = cg.region_config_key(side, region)
        if key is None:
            return
        render = lambda c: self.preview_ctx.render(side, region, c)[1]
        base = cg.base_rect(render, overrides, key)
        if base is None:
            return
        updates = cg.invert_drag(base, tuple(dragged_rect), key)
        self._apply_drag_to_spins(side, region, key, updates)

    def _apply_thirds_drag(self, side, region, updates):
        """Write a thirds edge-drag into the overlap spinboxes, then refresh via
        the existing thirds handler."""
        spins = {'left_inner': self.left_inner, 'right_inner': self.right_inner,
                 'center_left': self.center_left, 'center_right': self.center_right}
        for ukey, val in updates.items():
            sp = spins.get(ukey)
            if sp is not None:
                sp.blockSignals(True)
                sp.setValue(int(val))
                sp.blockSignals(False)
        self._on_thirds_changed()

    def _apply_drag_to_spins(self, side, region, key, updates):
        """Write inverted drag values into the region's spinboxes, then refresh."""
        if key == 'front_seal':
            targets = [(self.front_seal_width, 'min_width'),
                       (self.front_seal_height, 'min_height'),
                       (self.front_seal_offset_x, 'offset_x'),
                       (self.front_seal_offset_y, 'offset_y')]
        elif key == 'back_seal':
            targets = [(self.back_seal_width, 'width'),
                       (self.back_seal_height, 'height'),
                       (self.back_seal_offset_x, 'offset_x'),
                       (self.back_seal_offset_y, 'offset_y')]
        elif key in ('serial_left', 'serial_right'):
            which = 'left' if key == 'serial_left' else 'right'
            spins = self.serial_spins[which]
            targets = [(spins['min_width'], 'min_width'),
                       (spins['min_height'], 'min_height'),
                       (spins['offset_x'], 'offset_x'),
                       (spins['offset_y'], 'offset_y')]
        else:
            return
        for sp, ukey in targets:
            if ukey in updates:
                sp.blockSignals(True)
                sp.setValue(int(updates[ukey]))
                sp.blockSignals(False)
        # Sync config + one preview refresh. Serial values live directly in config
        # (via _on_serial_setting_changed); seal values are read from the spins by
        # _current_config_overrides, so a plain refresh suffices there.
        if key in ('serial_left', 'serial_right'):
            self._on_serial_setting_changed('left' if key == 'serial_left' else 'right')
        else:
            self._refresh_preview()

    def _bgr_to_pixmap(self, bgr, max_w, max_h):
        import cv2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        return QPixmap.fromImage(qimg).scaled(max_w, max_h, Qt.KeepAspectRatio,
                                              Qt.SmoothTransformation)

    def _show_bill_with_rect(self, bill, rect):
        avail_w = max(120, self.preview_bill.width() - 6)
        avail_h = max(120, self.preview_bill.height() - 6)
        pm = self._bgr_to_pixmap(bill, avail_w, avail_h)
        if rect and pm.width() and pm.height():
            bh, bw = bill.shape[:2]
            sx = pm.width() / bw
            sy = pm.height() / bh
            x1, y1, x2, y2 = rect
            painter = QPainter(pm)
            painter.setPen(QPen(QColor('#00d000'), 3))
            painter.drawRect(int(x1 * sx), int(y1 * sy),
                             int((x2 - x1) * sx), int((y2 - y1) * sy))
            painter.end()
        self.preview_bill.setPixmap(pm)

    def _show_crop(self, cropimg):
        if cropimg is None or cropimg.size == 0:
            self.preview_crop.setText("(empty)")
            return
        avail_w = max(120, self.preview_crop.width() - 6)
        avail_h = max(100, self.preview_crop.height() - 6)
        self.preview_crop.setPixmap(self._bgr_to_pixmap(cropimg, avail_w, avail_h))

    def _update_order_numbers(self):
        """Update the order column to reflect current row positions."""
        order_num = 1
        for i in range(self.crop_table.rowCount()):
            enabled_check = self.crop_table.cellWidget(i, 0)
            if enabled_check and enabled_check.isChecked():
                self.crop_table.item(i, 2).setText(f"{order_num:02d}")
                order_num += 1
            else:
                self.crop_table.item(i, 2).setText("--")

    def _move_up(self):
        """Move selected row up."""
        row = self.crop_table.currentRow()
        if row <= 0:
            return

        self._swap_rows(row, row - 1)
        self.crop_table.selectRow(row - 1)
        self._update_order_numbers()

    def _move_down(self):
        """Move selected row down."""
        row = self.crop_table.currentRow()
        if row < 0 or row >= self.crop_table.rowCount() - 1:
            return

        self._swap_rows(row, row + 1)
        self.crop_table.selectRow(row + 1)
        self._update_order_numbers()

    def _swap_rows(self, row1, row2):
        """Swap two rows in the table."""
        # Swap checkboxes
        check1 = self.crop_table.cellWidget(row1, 0)
        check2 = self.crop_table.cellWidget(row2, 0)
        state1 = check1.isChecked()
        state2 = check2.isChecked()

        # Swap items
        for col in range(1, self.crop_table.columnCount()):
            item1 = self.crop_table.takeItem(row1, col)
            item2 = self.crop_table.takeItem(row2, col)
            self.crop_table.setItem(row1, col, item2)
            self.crop_table.setItem(row2, col, item1)

        # Restore checkbox states (swapped)
        check1.setChecked(state2)
        check2.setChecked(state1)

    def _reset_order(self):
        """Reset to default crop order."""
        reply = QMessageBox.question(
            self, "Reset Order",
            "Reset crop order to defaults?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self._load_settings()

    def _sync_to_config(self):
        """Write the table (crop order) + seal spinboxes into the active profile.
        (Serial and thirds settings write live via their own handlers.) Called
        before switching profiles and on OK so nothing is lost."""
        crop_order = []
        for i in range(self.crop_table.rowCount()):
            enabled_check = self.crop_table.cellWidget(i, 0)
            if enabled_check and enabled_check.isChecked():
                crop = self.crop_table.item(i, 1).data(Qt.UserRole)
                crop_order.append([crop['side'], crop['region']])
        self.config['crop_order'] = crop_order
        # Serial crops live in crop_order now; keep the legacy overlay flag off.
        self.config['include_serial_overlay'] = False

        yc = self.config.setdefault('yolo_crops', {})
        fs = yc.setdefault('front_seal', {})
        fs['min_width'] = self.front_seal_width.value()
        fs['min_height'] = self.front_seal_height.value()
        fs['offset_x'] = self.front_seal_offset_x.value()
        fs['offset_y'] = self.front_seal_offset_y.value()
        bs = yc.setdefault('back_seal', {})
        bs['width'] = self.back_seal_width.value()
        bs['height'] = self.back_seal_height.value()
        bs['offset_x'] = self.back_seal_offset_x.value()
        bs['offset_y'] = self.back_seal_offset_y.value()

    def _save_and_close(self):
        """Save settings to config and close."""
        self._sync_to_config()
        self.accept()

    def _run_on_folder(self):
        """Crop a whole folder now, using this profile's current (unsaved) edits.

        Reuses the shared lean crop-only batch worker so the results match the
        standalone crop tool -- the point is not having to launch that app.
        """
        import os
        import tempfile
        import yaml
        from PySide6.QtWidgets import QFileDialog, QProgressDialog, QMessageBox
        from PySide6.QtCore import QEventLoop

        in_dir = QFileDialog.getExistingDirectory(self, "Select the folder of bill scans to crop")
        if not in_dir:
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Select the output folder for the crops")
        if not out_dir:
            return

        # Dump the dialog's current config to a temp file so the batch honors
        # edits made since the dialog opened (you don't have to hit OK first).
        try:
            tmp = tempfile.NamedTemporaryFile(
                "w", suffix=".yaml", delete=False, encoding="utf-8")
            yaml.safe_dump(self.get_config(), tmp, default_flow_style=False, sort_keys=False)
            tmp.close()
        except Exception as e:
            QMessageBox.critical(self, "Crop run failed", f"Could not prepare settings:\n{e}")
            return

        # Honor the app's GPU setting (default on) for the batch.
        use_gpu = True
        try:
            from dollar_detective.settings_manager import SettingsManager
            use_gpu = bool(SettingsManager().processing.gpu_acceleration)
        except Exception:
            pass

        from dollar_detective.crop_batch import CropWorker
        worker = CropWorker(Path(in_dir), Path(out_dir), use_gpu=use_gpu,
                            read_serial=True, config_path=Path(tmp.name))

        progress = QProgressDialog("Loading model + settings…", "Cancel", 0, 0, self)
        progress.setWindowTitle("Cropping folder")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)

        result = {}
        loop = QEventLoop()
        worker.progress.connect(lambda i, total, label: (
            progress.setMaximum(total), progress.setValue(i),
            progress.setLabelText(f"Cropping {i}/{total}: {label}")))
        worker.done.connect(lambda d: (result.update(d), loop.quit()))
        worker.failed.connect(lambda m: (result.__setitem__("error", m), loop.quit()))
        progress.canceled.connect(worker.requestInterruption)   # cooperative

        progress.show()
        worker.start()
        loop.exec()
        worker.wait()
        progress.reset()
        try:
            os.unlink(tmp.name)
        except Exception:
            pass

        if "error" in result:
            QMessageBox.critical(self, "Crop run failed", result["error"])
        else:
            QMessageBox.information(
                self, "Crop run complete",
                f"Cropped {result.get('cropped', 0)} of {result.get('total', 0)} bills.\n\n"
                f"Output folder:\n{out_dir}")

    def get_config(self):
        """Return the full config with the edited crop profiles folded in."""
        self._sync_to_config()
        self.profiles[self.active_name] = self.config
        out = dict(self.full_config)
        for k in self.PROFILE_KEYS:
            out.pop(k, None)   # these live inside the profiles now
        out['crop_profiles'] = self.profiles
        out['active_crop_profile'] = self.active_name
        return out


# Test dialog standalone
if __name__ == "__main__":
    import yaml
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv)

    # Load config for testing
    config_path = Path(__file__).parent.parent / "config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    dialog = EbayCropDialog(config)
    if dialog.exec() == QDialog.Accepted:
        print("Updated config:")
        print(yaml.dump(dialog.get_config(), default_flow_style=False))
