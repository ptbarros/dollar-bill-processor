"""Tools -> Star Note Runs: the star-note reference chart.

Every run for one denomination / series / district, the way the lookup counts
them (3.2M-serial blocks, reprints as their own runs), with print month,
facility (DC / FW), Sheets vs Regular and where each figure came from. Type a
star serial to jump to its district and highlight its run(s).

Made for checking the data by eye (Ed), so it shows sources and duplicate
printings rather than hiding them.
"""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import (
    QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from dollar_detective import star_notes as sn

DENOMINATIONS = ["1", "2", "5", "10", "20", "50", "100"]
COLUMNS = ["Run", "Serials", "Notes", "Usage", "Printed", "Facility", "Source"]


def _usage(u: str) -> str:
    return {"SHEET": "Sheets", "PACK": "Regular"}.get(u, "")


def _source(run) -> str:
    if run.kind == "est":
        return "Added by hand (est)"
    if run.kind:
        return "Added by hand"
    return "BEP report" if run.source else "uspapermoney chart"


class StarRunsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Star Note Runs (preview)")
        self._highlight_numbers = set()
        layout = QVBoxLayout(self)

        intro = QLabel(
            "Star-note runs as the label counts them: each printing split into "
            "3.2M-serial runs, numbered by serial block then print date; a reprint "
            "of the same serials is its own run. Figures come from the BEP's monthly "
            "production reports (2002 on) and, for earlier printings, the star-note "
            "charts at uspapermoney.io.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        find = QHBoxLayout()
        find.addWidget(QLabel("Find a star serial:"))
        self.serial_edit = QLineEdit()
        self.serial_edit.setPlaceholderText("e.g. B10194066*")
        self.serial_edit.returnPressed.connect(self._find_serial)
        find.addWidget(self.serial_edit, 1)
        find.addWidget(QLabel("Series:"))
        self.find_series = QLineEdit()
        self.find_series.setPlaceholderText("2013")
        self.find_series.setMaximumWidth(80)
        self.find_series.returnPressed.connect(self._find_serial)
        find.addWidget(self.find_series)
        go = QPushButton("Find")
        go.clicked.connect(self._find_serial)
        find.addWidget(go)
        layout.addLayout(find)

        pick = QHBoxLayout()
        pick.addWidget(QLabel("Denomination:"))
        self.denom_combo = QComboBox()
        for d in DENOMINATIONS:
            self.denom_combo.addItem(f"${d}", d)
        pick.addWidget(self.denom_combo)
        pick.addWidget(QLabel("Series:"))
        self.series_combo = QComboBox()
        pick.addWidget(self.series_combo)
        pick.addWidget(QLabel("District:"))
        self.district_combo = QComboBox()
        pick.addWidget(self.district_combo)
        pick.addStretch()
        layout.addLayout(pick)

        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(len(COLUMNS) - 1, QHeaderView.Stretch)
        layout.addWidget(self.table, 1)

        buttons = QHBoxLayout()
        extra_btn = QPushButton("Edit Extra Printings…")
        extra_btn.setToolTip(
            "Add printings the BEP reports leave out, or estimated (est) runs, in a "
            "spreadsheet. Columns: denomination, series, district, prefix (series letter "
            "for $5–$100), month (e.g. Nov 14), facility (DC/FW), start, end, quantity, "
            "usage (Sheets/Regular), kind (missing/est), note (where it came from). "
            "Save it, then press Reload.")
        extra_btn.clicked.connect(self._edit_extra)
        buttons.addWidget(extra_btn)
        reload_btn = QPushButton("Reload")
        reload_btn.setToolTip("Re-read the extra printings after editing them")
        reload_btn.clicked.connect(self._reload)
        buttons.addWidget(reload_btn)
        copy_btn = QPushButton("Copy Table")
        copy_btn.setToolTip("Copy this district's runs as tab-separated text (paste into a spreadsheet)")
        copy_btn.clicked.connect(self._copy)
        buttons.addWidget(copy_btn)
        buttons.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

        self.denom_combo.currentIndexChanged.connect(self._fill_series)
        self.series_combo.currentIndexChanged.connect(self._fill_districts)
        self.district_combo.currentIndexChanged.connect(self._on_district_picked)
        self._fill_series()
        self.resize(760, 560)

    # ---- pickers ---------------------------------------------------------------

    def _denom(self) -> str:
        return self.denom_combo.currentData() or "1"

    def _fill_series(self):
        self.series_combo.blockSignals(True)
        self.series_combo.clear()
        for s in sn.available_series(self._denom()):
            self.series_combo.addItem(s)
        self.series_combo.blockSignals(False)
        if self.series_combo.count():
            self.series_combo.setCurrentIndex(self.series_combo.count() - 1)
        self._fill_districts()

    def _fill_districts(self):
        self.district_combo.blockSignals(True)
        self.district_combo.clear()
        series = self.series_combo.currentText()
        for prefix, district in sn.districts(series, self._denom()) if series else []:
            self.district_combo.addItem(f"{prefix}{district}", (prefix, district))
        self.district_combo.blockSignals(False)
        self._fill_table()

    def _on_district_picked(self):
        self._highlight_numbers = set()     # a hand-picked district: no serial to mark
        self._fill_table()

    # ---- table -----------------------------------------------------------------

    def _runs(self):
        data = self.district_combo.currentData()
        series = self.series_combo.currentText()
        if not data or not series:
            return []
        prefix, district = data
        return sn.district_runs(series, district, self._denom(), prefix)

    def _fill_table(self):
        runs = self._runs()
        self.table.setRowCount(len(runs))
        ranges = {}
        for r in runs:
            ranges.setdefault((r.lo, r.hi), []).append(r.number)
        dup_numbers = {n for nums in ranges.values() if len(nums) > 1 for n in nums}
        for i, r in enumerate(runs):
            size = sn.fmt_count(r.quantity) + (" est" if r.kind == "est" else "")
            cells = [str(r.number), f"{r.lo:,} – {r.hi:,}", size,
                     _usage(r.usage), r.month, r.facility, _source(r)]
            if r.number in dup_numbers:
                cells[1] += "  (reprint)"
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if r.kind:
                    item.setToolTip("Added by hand" + (f": {r.note}" if r.note else ""))
                    item.setForeground(QColor("#8a5a00"))
                elif r.source:
                    item.setToolTip(f"From {r.source}")
                if r.number in self._highlight_numbers:
                    item.setBackground(QColor("#fff3b0"))
                    item.setForeground(QColor("#000"))
                self.table.setItem(i, c, item)
        total = sum(r.quantity for r in runs)
        label = self.district_combo.currentText()
        if runs:
            extra = f" · {len(dup_numbers)} reprinted" if dup_numbers else ""
            local = sum(1 for r in runs if not r.source and not r.kind)
            extra += f" · {local} from the uspapermoney chart" if local else ""
            hand = sum(1 for r in runs if r.kind)
            extra += f" · {hand} added by hand" if hand else ""
            self.summary.setText(
                f"<b>${self._denom()} {self.series_combo.currentText()} {label}★</b>: "
                f"{sn.fmt_count(total)} star notes in {len(runs)} runs{extra}")
        else:
            self.summary.setText("No printings recorded for this selection.")

    # ---- find a serial -----------------------------------------------------------

    def _find_serial(self):
        serial = self.serial_edit.text().strip().upper().replace("★", "*")
        if serial and not serial.endswith("*"):
            serial += "*"
        series = self.find_series.text().strip().upper()
        denom = self._denom()
        if not series:
            self.summary.setText("Type the note's series (e.g. 2013) to find its run.")
            return
        info = None
        for d in [denom] + [x for x in DENOMINATIONS if x != denom]:
            info = sn.lookup(serial, series, d)
            if info and info.runs:
                denom = d
                break
        if not info or not info.runs:
            self.summary.setText(f"No star-run data for {serial} in series {series}.")
            return
        self.denom_combo.setCurrentIndex(DENOMINATIONS.index(denom))
        idx = self.series_combo.findText(series)
        if idx >= 0:
            self.series_combo.setCurrentIndex(idx)
        prefix = serial[0] if len(serial) == 11 else ""
        di = self.district_combo.findData((prefix, info.district))
        if di < 0:
            di = self.district_combo.findText(f"{prefix}{info.district}")
        if di >= 0:
            self.district_combo.setCurrentIndex(di)
        self._highlight_numbers = {r.number for r in info.matches}
        self._fill_table()
        self.summary.setText(self.summary.text() + f"<br>{serial}: {info.summary()}")
        if info.matches:
            self.table.scrollToItem(self.table.item(info.matches[0].number - 1, 0))

    def _edit_extra(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        path = sn.ensure_user_extra_file()
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        self.summary.setText(
            f"Opened {path}<br>One row per printing; kind = <i>missing</i> (left out of "
            "the BEP reports) or <i>est</i> (estimated run). Save, then press Reload.")

    def _reload(self):
        sn.reload_data()
        keep = (self.series_combo.currentText(), self.district_combo.currentData())
        self._fill_series()
        i = self.series_combo.findText(keep[0])
        if i >= 0:
            self.series_combo.setCurrentIndex(i)
        j = self.district_combo.findData(keep[1])
        if j >= 0:
            self.district_combo.setCurrentIndex(j)
        sn.extra_printings()
        bad = sn.extra_problems()
        if bad:
            self.summary.setText(self.summary.text() + "<br><span style='color:#c62828'>"
                                 "Couldn't read: " + ", ".join(bad) + "</span>")

    def _copy(self):
        rows = ["\t".join(COLUMNS)]
        for i in range(self.table.rowCount()):
            rows.append("\t".join(self.table.item(i, c).text()
                                  for c in range(self.table.columnCount())))
        QGuiApplication.clipboard().setText("\n".join(rows))
