"""Keep windows on screen on small or scaled displays (1366x768, 125-150%).

Two helpers:

* ``scrollable(widget)`` wraps a page in a frameless, vertically-scrolling
  QScrollArea, so a tall form can shrink instead of pushing the window's button
  row under the taskbar.
* ``fit_to_screen(win, want_w, want_h)`` sizes a window to the wanted size but
  never larger than the work area, then moves it so its whole FRAME (title bar
  included) lies inside the work area -- centred over its parent when that is
  visible.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFrame, QScrollArea, QWidget

# Room left around a window inside the work area, and an estimate of the window
# frame (title bar + borders) before the window has been shown once.
_MARGIN = 16
_FRAME_GUESS_W = 16
_FRAME_GUESS_H = 40


def scrollable(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    area.setWidget(widget)
    return area


def _frame_extra(win: QWidget):
    fg, g = win.frameGeometry(), win.geometry()
    dw, dh = fg.width() - g.width(), fg.height() - g.height()
    if dw <= 0 and dh <= 0:          # not shown yet: no frame known
        return _FRAME_GUESS_W, _FRAME_GUESS_H
    return max(dw, 0), max(dh, 0)


def fit_to_screen(win: QWidget, want_w: int = None, want_h: int = None,
                  center: bool = True) -> None:
    """Resize to (want_w, want_h) -- default: the current size -- clamped to the
    work area, and move the frame fully on-screen. Never raises."""
    try:
        par = win.parentWidget()
        scr = (win.screen() if win.isVisible() else None) \
            or (par.screen() if par is not None else None) \
            or QApplication.primaryScreen()
        ag = scr.availableGeometry()
        fw, fh = _frame_extra(win)
        max_w = ag.width() - fw - 2 * _MARGIN
        max_h = ag.height() - fh - 2 * _MARGIN
        w = min(want_w or win.width(), max_w)
        h = min(want_h or win.height(), max_h)
        win.resize(max(w, win.minimumWidth()), max(h, win.minimumHeight()))

        full_w, full_h = win.width() + fw, win.height() + fh
        if center:
            c = (par.frameGeometry().center()
                 if par is not None and par.isVisible() else ag.center())
            x, y = c.x() - full_w // 2, c.y() - full_h // 2
        else:
            x, y = win.frameGeometry().x(), win.frameGeometry().y()
        x = min(max(x, ag.x()), ag.x() + ag.width() - full_w)
        y = min(max(y, ag.y()), ag.y() + ag.height() - full_h)
        win.move(max(x, ag.x()), max(y, ag.y()))
    except Exception:
        pass
