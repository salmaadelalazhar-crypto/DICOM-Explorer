# -*- coding: utf-8 -*-
"""Build DICOMExplorer.exe on Windows."""
import sys
from pathlib import Path
import PyInstaller.__main__

if sys.platform != "win32":
    raise SystemExit("Windows EXE must be built on Windows (use GitHub Actions).")

root = Path(__file__).resolve().parent
args = [
    "--noconfirm",
    "--clean",
    "--onedir",
    "--windowed",
    "--name=DICOMExplorer",
    "--paths=" + str(root),
    "--add-data=" + str(root / "desktop" / "translations.json") + ";desktop",
    "--copy-metadata=pydicom",
    "--hidden-import=pydicom.pixels.decoders.pylibjpeg",
    "--hidden-import=scipy.ndimage",
    "--hidden-import=pyttsx3.drivers",
    "--hidden-import=pyttsx3.drivers.sapi5",
    "--hidden-import=pythoncom",
    "--hidden-import=pywintypes",
    "--collect-submodules=comtypes",
    "--exclude-module=PySide6.QtWebEngineCore",
    "--exclude-module=PySide6.QtWebEngineWidgets",
    "--exclude-module=PySide6.QtMultimedia",
    "--exclude-module=tkinter",
]

for pkg in ("pydicom", "pylibjpeg", "libjpeg", "openjpeg"):
    args += ["--collect-all=" + pkg]

args += [str(root / "main.py")]
PyInstaller.__main__.run(args)
