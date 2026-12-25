"""Lightweight offline spoken announcements via pyttsx3 (Windows SAPI5)."""
from __future__ import annotations

import queue
import threading


class LocalSpeaker:
    def __init__(self, lang: str = "ar", rate: int = 165, on_error=None):
        self.lang = "ar" if (lang or "").startswith("ar") else "en"
        self.rate = int(rate)
        self.on_error = on_error
        self._queue: queue.Queue = queue.Queue()
        self._voice_id = None
        self._voice_checked = False
        self._paused = False
        self._last_text = ""
        threading.Thread(target=self._worker, daemon=True).start()

    def set_rate(self, delta: int) -> int:
        self.rate = max(110, min(260, self.rate + int(delta)))
        return self.rate

    def stop(self) -> None:
        self._paused = False
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def say(self, text: str) -> None:
        clean = " ".join((text or "").split())
        if not clean:
            return
        self._last_text = clean
        self._paused = False
        self._queue.put(clean)

    def replay_or_toggle(self) -> None:
        if self._paused and self._last_text:
            self._paused = False
            self._queue.put(self._last_text)
        elif self._last_text:
            self._paused = True
            self.stop()

    def _prepare_com(self) -> None:
        try:
            import comtypes
            comtypes.CoInitialize()
        except Exception:
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass

    def _pick_voice(self, engine):
        if self._voice_checked:
            return self._voice_id
        self._voice_checked = True
        try:
            voices = engine.getProperty("voices") or []
        except Exception:
            voices = []
        tokens = ("arabic", "arab", "hoda", "naayf", "salma", "shakir") if self.lang == "ar" else ("english", "david", "zira", "mark")
        fallback = None
        for v in voices:
            hay = f"{getattr(v, 'name', '')} {getattr(v, 'id', '')} {getattr(v, 'languages', '')}".lower()
            if any(tok in hay for tok in tokens):
                self._voice_id = v.id
                return self._voice_id
            if fallback is None and getattr(v, "id", None):
                fallback = v.id
        self._voice_id = fallback
        return self._voice_id

    def _worker(self) -> None:
        self._prepare_com()
        while True:
            text = self._queue.get()
            # Keep only the newest queued announcement for fast arrow navigation
            while True:
                try:
                    text = self._queue.get_nowait()
                except queue.Empty:
                    break
            try:
                import pyttsx3
                engine = pyttsx3.init()
                vid = self._pick_voice(engine)
                if vid:
                    engine.setProperty("voice", vid)
                engine.setProperty("rate", self.rate)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception as exc:
                if self.on_error:
                    self.on_error(str(exc))
