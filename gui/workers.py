"""Background QThread helper for non-blocking DICOM loading."""
from PySide6.QtCore import QObject, QThread, Signal


class _Worker(QObject):
    finished = Signal(object)
    failed = Signal(object)

    def __init__(self, fn, *args):
        super().__init__()
        self._fn = fn
        self._args = args

    def run(self):
        try:
            self.finished.emit(self._fn(*self._args))
        except Exception as exc:
            self.failed.emit(exc)


def run_task(fn, *args, on_done=None, on_error=None):
    thread = QThread()
    worker = _Worker(fn, *args)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)

    def _cleanup():
        thread.quit()
        worker.deleteLater()
        thread.deleteLater()

    if on_done is not None:
        worker.finished.connect(on_done)
    if on_error is not None:
        worker.failed.connect(on_error)
    worker.finished.connect(_cleanup)
    worker.failed.connect(_cleanup)
    thread.start()
    return thread, worker
