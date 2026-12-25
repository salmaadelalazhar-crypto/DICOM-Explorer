"""Launch DICOM Explorer (PySide6, 100% offline spatial region explorer)."""
import multiprocessing
import os
import sys
import traceback
from pathlib import Path


def _state_dir() -> Path:
    path = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "DICOMExplorer"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _show_fatal(message: str) -> None:
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
        QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(None, "DICOM Explorer", message)
    except Exception:
        print(message, file=sys.stderr)


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    multiprocessing.freeze_support()
    try:
        from desktop.i18n import device_locale, is_arabic, select_language
        os.environ.setdefault("DICOM_EXPLORER_LANG", select_language(device_locale()))

        from PySide6.QtCore import Qt
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication
        from gui.main_window import MainWindow
        from gui.style import stylesheet

        app = QApplication.instance() or QApplication(argv)
        app.setApplicationName("DICOMExplorer")
        app.setLayoutDirection(Qt.LayoutDirection.RightToLeft if is_arabic() else Qt.LayoutDirection.LeftToRight)
        app.setFont(QFont("Segoe UI", 11))
        app.setStyleSheet(stylesheet(is_arabic()))

        window = MainWindow()
        window.show()
        paths = [a for a in argv[1:] if not a.startswith("--") and os.path.isfile(a)]
        if paths:
            window.open_path(paths[0])
        return app.exec()
    except BaseException as error:
        if isinstance(error, SystemExit):
            raise
        details = traceback.format_exc()
        try:
            (_state_dir() / "startup.log").write_text(details, encoding="utf-8")
        except OSError:
            pass
        _show_fatal(f"Startup error (see %LOCALAPPDATA%\\DICOMExplorer\\startup.log):\n\n{details.splitlines()[-1]}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
