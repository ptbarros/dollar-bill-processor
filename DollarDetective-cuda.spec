# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the CUDA edition (NVIDIA GPU, torch + EasyOCR).

Unlike the default torch-free build (DollarDetective.spec), this bundles the
full torch/ultralytics/easyocr stack so YOLO detection and OCR both run on the
CUDA GPU -- the fast path proven on the RTX box (~33s/100 bills). A runtime hook
forces DBP_FORCE_TORCH=1 + DBP_OCR=easy. Large bundle (CUDA libs come with torch).
Windows-only (that's where the CUDA wheels + the RTX box are).
"""
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

# --- app data files ---
datas = [
    ('best.pt', '.'),        # torch YOLO model drives inference in this edition
    ('config.yaml', '.'),
    ('assets/icon.png', 'assets'),   # window / taskbar icon
    ('gui/insights_template.html', 'gui'),  # Tools -> Insights report template
    ('docs/USER_GUIDE.md', 'docs'),  # Help -> User Guide (rendered to HTML at runtime)
    ('essentials_default.json', '.'),  # bundled "Essentials" lean pattern preset
]
# NOTE: best.onnx is deliberately NOT bundled so load_detector uses the torch
# path even if the runtime hook were bypassed.
# EasyOCR weights (CRAFT detector + english_g2 recognizer). CI populates
# easyocr_models/ before this runs (see .github/workflows/build.yml) so they ship
# inside the bundle and EasyOCR never has to download them on first run -- that
# download was failing SSL on fresh Windows installs. If the dir is absent (a
# local build without the fetch step), nothing is bundled and ocr_backend falls
# back to EasyOCR's normal auto-download.
for p in Path('easyocr_models').rglob('*'):
    if p.is_file():
        datas.append((str(p), 'easyocr_models'))
for p in Path('patterns').rglob('*'):
    # (local-only uspapermoney star data, printings_*.csv, must never ship)
    if p.is_file() and '__pycache__' not in p.parts and 'user' not in p.parts \
            and not (p.parent.name == 'star_notes' and p.name.startswith('printings_')):
        datas.append((str(p), str(p.parent)))
# Built-in sample bills for the Crop Manager's Setup Wizard.
for p in Path('assets/samples').rglob('*'):
    if p.is_file():
        datas.append((str(p), str(p.parent)))

# TWAIN helper (Windows): built by CI from tools/twain_helper/TwainHelper.cs
# into scanner_helpers/ just before PyInstaller runs.
if Path('scanner_helpers/dd_twain_helper.exe').is_file():
    datas.append(('scanner_helpers/dd_twain_helper.exe', 'scanner_helpers'))

binaries = []
hiddenimports = ['yaml', 'pandas', 'openpyxl', 'docx', 'PIL', 'dollar_detective.updater', 'gui.updater_ui',
                 'scipy', 'skimage', 'torchvision']

# Collect packages that ship data and/or dynamically load native libs:
#   - torch / torchvision: CUDA runtime DLLs live in torch/lib
#   - ultralytics: YOLO model plumbing + assets
#   - easyocr: recognition/detection code modules (the weights themselves ship
#     via the easyocr_models/ datas above, not through collect_all)
#   - lupa: versioned native lua lib
#   - anthropic / openai: AI pattern generation (lazily imported in the AI tab);
#     collect_all pulls their compiled deps (pydantic_core, jiter) + metadata
# winrt: Windows feed-scanner control (WinRT ImageScanner), imported lazily.
_cuda_pkgs = ['torch', 'torchvision', 'ultralytics', 'easyocr', 'lupa', 'anthropic', 'openai', 'cv2']
if sys.platform == 'win32':
    _cuda_pkgs.append('winrt')
for pkg in _cuda_pkgs:
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# Keep only the conflicting Qt bindings out; torch/easyocr deps must stay in.
excludes = ['PyQt5', 'PyQt6']

_console = os.environ.get('DBP_BUILD_CONSOLE') == '1'

a = Analysis(
    ['run_gui.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['rthook_force_cuda.py'],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='DollarDetective',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=_console,
    icon='assets/icon.ico',
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name='DollarDetective',
)
