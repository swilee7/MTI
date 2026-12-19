"""Stockage des séances (direct et vidéo) dans ``outputs/<id>/``.

Chaque séance a un fichier ``meta.json`` ; les fichiers du bilan sont écrits
par ``coach.report.write_report``. L'état des analyses vidéo en cours est
gardé en mémoire (progression) et recopié dans ``meta.json``.
"""
from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

OUTPUTS_DIR = Path(__file__).resolve().parents[2] / "outputs"
SESSION_ID_RE = re.compile(r"^[a-f0-9]{12}$")
REPORT_FILES = {
    "annotated.mp4": "video/mp4",
    "reps.csv": "text/csv",
    "frames.csv": "text/csv",
    "summary.json": "application/json",
    "report.md": "text/markdown",
    "angles.png": "image/png",
}


class SessionStore:
    def __init__(self, root: Path = OUTPUTS_DIR):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._progress: dict[str, float] = {}

    def new(self, kind: str, exercise: str, **extra) -> str:
        sid = uuid.uuid4().hex[:12]
        self.dir(sid).mkdir(parents=True)
        self.write_meta(sid, {
            "id": sid, "kind": kind, "exercise": exercise, "status": "running",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), **extra,
        })
        return sid

    def dir(self, sid: str) -> Path:
        if not SESSION_ID_RE.match(sid):
            raise KeyError(sid)
        return self.root / sid

    def exists(self, sid: str) -> bool:
        try:
            return (self.dir(sid) / "meta.json").exists()
        except KeyError:
            return False

    def meta(self, sid: str) -> dict:
        with open(self.dir(sid) / "meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        if sid in self._progress:
            meta["progress"] = round(self._progress[sid], 3)
        summary = self.dir(sid) / "summary.json"
        if summary.exists():
            with open(summary, encoding="utf-8") as f:
                meta["summary"] = json.load(f)
        meta["files"] = sorted(n for n in REPORT_FILES if (self.dir(sid) / n).exists())
        return meta

    def write_meta(self, sid: str, meta: dict) -> None:
        with self._lock:
            path = self.dir(sid) / "meta.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(path)

    def update(self, sid: str, **fields) -> None:
        with open(self.dir(sid) / "meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        meta.update(fields)
        self.write_meta(sid, meta)

    def set_progress(self, sid: str, value: float | None) -> None:
        if value is None:
            self._progress.pop(sid, None)
        else:
            self._progress[sid] = value

    def list(self, kind: str | None = None) -> list[dict]:
        out = []
        for d in self.root.iterdir():
            if d.is_dir() and SESSION_ID_RE.match(d.name) and (d / "meta.json").exists():
                m = self.meta(d.name)
                if kind is None or m.get("kind") == kind:
                    out.append(m)
        return sorted(out, key=lambda m: m.get("created", ""), reverse=True)
