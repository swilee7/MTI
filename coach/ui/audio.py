"""Alerte sonore ou vocale optionnelle (EF-15).

Voix via ``pyttsx3`` si installé (hors ligne), sinon simple bip.
Les alertes sont jouées dans un fil séparé pour ne pas ralentir l'analyse.
"""
from __future__ import annotations

import queue
import sys
import threading
import time


class AudioAlert:
    def __init__(self, voice: bool = True, min_interval: float = 2.0):
        self.min_interval = min_interval
        self._last: dict[str, float] = {}
        self._queue: queue.Queue[str] = queue.Queue(maxsize=2)
        self._engine_ok = voice
        threading.Thread(target=self._worker, daemon=True).start()

    def say(self, message: str) -> None:
        now = time.monotonic()
        if now - self._last.get(message, -1e9) < self.min_interval:
            return
        self._last[message] = now
        try:
            self._queue.put_nowait(message)
        except queue.Full:
            pass

    def _worker(self) -> None:
        engine = None
        if self._engine_ok:
            try:
                import pyttsx3

                engine = pyttsx3.init()
                engine.setProperty("rate", 175)
            except Exception:
                engine = None
        while True:
            msg = self._queue.get()
            try:
                if engine is not None:
                    engine.say(msg)
                    engine.runAndWait()
                else:
                    _beep()
            except Exception:
                _beep()


def _beep() -> None:
    if sys.platform.startswith("win"):
        import winsound

        winsound.Beep(880, 150)
    else:
        sys.stdout.write("\a")
        sys.stdout.flush()
