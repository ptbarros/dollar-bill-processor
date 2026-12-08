# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the standalone Crop Tool (onedir, torch-free).

Produces dist\\CropDetective\\ (a onedir bundle) that Inno Setup wraps into
a Windows installer — the cropping feature on its own, without the full app.

Model obscurity (Tier 0+1):
  - Ships ONLY an ONNX model, renamed to ``detector.bin`` (this spec copies it
    from best.onnx at build time). No ``best.pt`` -> the weights can't be
    retrained/fine-tuned, and there's no obvious "best.pt"/"best.onnx" to grab.
  - Onefile: assets are packed into the exe, not loose on disk.
  - Excludes torch/ultralytics/easyocr so the AGPL ultralytics library is NOT
    shipped and the build stays small (~150-250 MB vs ~500 MB).
None of this is unbreakable — a determined person can still unpack a PyInstaller
exe — but it stops casual copying, which is the intent.

Build (from the repo root, in the torch-free build venv):
    pyinstaller crop_tool.spec            # -> dist/CropDetective(.exe)
Set DBP_BUILD_CONSOLE=1 to keep a console window for debugging.
"""
import os
import sys
import shutil
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

# --- Prepare the obscured model: best.onnx -> detector.bin (inference-only) ---
_src_onnx = Path('best.onnx')
_obf = Path('detector.bin')
if not _src_onnx.exists():
    raise SystemExit("crop_tool.spec: best.onnx not found — export it before building.")
if not _obf.exists() or _obf.stat().st_mtime < _src_onnx.stat().st_mtime:
    shutil.copyfile(_src_onnx, _obf)

# --- app data files (NO best.pt / best.onnx — only the obscured model) ---
datas = [
    ('detector.bin', '.'),
    ('config.yaml', '.'),
    ('assets/DD-Crop.png', 'assets'),   # window / taskbar icon
]
# Built-in sample bills for the Setup Wizard's "try a sample" mode
# (assets/samples/<denom>/<denom>.jpg + _b.jpg).
for p in Path('assets/samples').rglob('*'):
    if p.is_file():
        datas.append((str(p), str(p.parent)))
# patterns/ tree (needed by the pattern engine for serial-based crop naming),
# skipping caches and the writable user dir.
for p in Path('patterns').rglob('*'):
    # (local-only uspapermoney star data, printings_*.csv, must never ship)
    if p.is_file() and '__pycache__' not in p.parts and 'user' not in p.parts \
            and not (p.parent.name == 'star_notes' and p.name.startswith('printings_')):
        datas.append((str(p), str(p.parent)))

binaries = []
hiddenimports = [
    'yaml', 'pandas', 'openpyxl', 'PIL',
    # lazily imported inside crop_tool / main paths:
    'gui.crop_dialog', 'dollar_detective.crop_preview', 'dollar_detective.process_production', 'dollar_detective.resource_path',
    'gui.crop_canvas', 'gui.crop_profile_wizard', 'dollar_detective.crop_geometry', 'dollar_detective.crop_samples',
]

# Packages that ship data and/or dynamically load native libs / submodules.
for pkg in ('rapidocr_onnxruntime', 'onnxruntime', 'lupa'):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# Keep the heavy / AGPL stack OUT (crop tool runs on onnxruntime + rapidocr).
excludes = [
    'torch', 'torchvision', 'ultralytics', 'easyocr',
    'scipy', 'matplotlib', 'nvidia',
    'PyQt5', 'PyQt6',
]

_console = os.environ.get('DBP_BUILD_CONSOLE') == '1'
_icon = 'assets/DD-Crop.ico' if Path('assets/DD-Crop.ico').exists() else None

# macOS: load cv2's native extension directly (runtime hook) to avoid the opencv
# bootstrap recursion in the split Frameworks/Resources .app layout. Same fix as
# the main app's DollarDetective.spec.
_runtime_hooks = ['pyi_rth_cv2.py'] if sys.platform == 'darwin' else []

a = Analysis(
    ['crop_tool.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=_runtime_hooks,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

# Onedir: EXE + a folder of binaries/datas (COLLECT), wrapped by Inno Setup into
# a single installer. Faster startup than onefile (no per-launch unpack).
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='CropDetective',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=_console,
    icon=_icon,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name='CropDetective',
)

# macOS: wrap the onedir into a proper .app bundle (Windows/Linux ignore this).
if sys.platform == 'darwin':
    app = BUNDLE(
        coll,
        name='Crop Detective.app',
        icon='assets/DD-Crop.icns' if Path('assets/DD-Crop.icns').exists() else None,
        bundle_identifier='com.paulbarros.cropdetective',
    )
