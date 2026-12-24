"""Chargement et validation des fichiers de configuration d'exercice (EF-19).

Ajouter un exercice = déposer un fichier YAML dans ``config/exercises/``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from coach.angles.metrics import METRIC_NAMES

ROOT_DIR = Path(__file__).resolve().parents[1]
EXERCISES_DIR = ROOT_DIR / "config" / "exercises"

STATES = ("HAUT", "DESCENTE", "BAS", "REMONTEE")
OPERATORS = ("<", "<=", ">", ">=")
AGGREGATES = ("min", "max", "mean", "median")
VIEWS = ("any", "front", "side")
DIRECTIONS = ("decrease", "increase")


@dataclass(frozen=True)
class StateMachineConfig:
    up: float
    down: float
    rise: float
    hysteresis: float = 5.0
    min_rep_duration: float = 0.5
    min_partial_drop: float = 25.0
    partial_label: str = "Amplitude insuffisante"
    partial_message: str = "Augmente l'amplitude"
    # Sens de l'angle pendant l'effort : "decrease" (squat, pompe, fente) ou
    # "increase" (élévations). Les seuils sont toujours écrits en degrés réels.
    direction: str = "decrease"

    @property
    def sign(self) -> float:
        return 1.0 if self.direction == "decrease" else -1.0


@dataclass(frozen=True)
class Condition:
    metric: str
    op: str
    value: float
    agg: str | None = None  # uniquement pour les règles de portée "rep"


@dataclass(frozen=True)
class RuleConfig:
    id: str
    label: str
    message: str
    scope: str  # "frame" (immédiate) ou "rep" (sur la répétition entière)
    conditions: tuple[Condition, ...]
    states: tuple[str, ...] = STATES
    view: str = "any"
    min_frames: int = 3
    critical: bool = True


@dataclass(frozen=True)
class ExerciseConfig:
    name: str
    display_name: str
    primary_metric: str
    state_machine: StateMachineConfig
    rules: tuple[RuleConfig, ...] = ()
    required_landmarks: tuple[int, ...] = ()
    display_angles: tuple[str, ...] = ()
    ml_features: tuple[str, ...] = ()
    ml_keypoints: bool = True  # False : exercice à un seul bras / jambe, classifieur indépendant du côté
    camera_view: str = ""
    category: str = ""
    description: str = ""
    phase_labels: dict[str, str] = field(default_factory=dict, compare=False)
    source: Path | None = field(default=None, compare=False)


def _require(data: dict, key: str, where: str):
    if key not in data:
        raise ValueError(f"{where} : clé obligatoire manquante « {key} »")
    return data[key]


def _check_metric(metric: str, where: str) -> None:
    if metric not in METRIC_NAMES:
        raise ValueError(
            f"{where} : métrique inconnue « {metric} ». "
            f"Métriques disponibles : {', '.join(sorted(METRIC_NAMES))}"
        )


def _parse_rule(raw: dict, where: str) -> RuleConfig:
    rid = _require(raw, "id", where)
    where = f"{where} > règle {rid}"
    scope = raw.get("scope", "frame")
    if scope not in ("frame", "rep"):
        raise ValueError(f"{where} : scope doit valoir 'frame' ou 'rep'")
    view = raw.get("view", "any")
    if view not in VIEWS:
        raise ValueError(f"{where} : view doit être parmi {VIEWS}")
    states = tuple(raw.get("states", STATES))
    for s in states:
        if s not in STATES:
            raise ValueError(f"{where} : état inconnu « {s} » (attendu {STATES})")
    conds = []
    for c in _require(raw, "when", where):
        metric = _require(c, "metric", where)
        _check_metric(metric, where)
        op = _require(c, "op", where)
        if op not in OPERATORS:
            raise ValueError(f"{where} : opérateur « {op} » invalide")
        agg = c.get("agg")
        if scope == "rep":
            agg = agg or "mean"
            if agg not in AGGREGATES:
                raise ValueError(f"{where} : agrégat « {agg} » invalide")
        elif agg is not None:
            raise ValueError(f"{where} : 'agg' n'est permis que pour scope: rep")
        conds.append(Condition(metric, op, float(_require(c, "value", where)), agg))
    if not conds:
        raise ValueError(f"{where} : au moins une condition est requise")
    return RuleConfig(
        id=rid,
        label=raw.get("label", rid),
        message=_require(raw, "message", where),
        scope=scope,
        conditions=tuple(conds),
        states=states,
        view=view,
        min_frames=int(raw.get("min_frames", 3)),
        critical=bool(raw.get("critical", True)),
    )


def parse_exercise(data: dict, source: Path | None = None) -> ExerciseConfig:
    where = str(source) if source else "configuration"
    name = _require(data, "name", where)
    primary = _require(data, "primary_metric", where)
    _check_metric(primary, where)

    sm_raw = _require(data, "state_machine", where)
    sm = StateMachineConfig(
        up=float(_require(sm_raw, "up", where)),
        down=float(_require(sm_raw, "down", where)),
        rise=float(_require(sm_raw, "rise", where)),
        hysteresis=float(sm_raw.get("hysteresis", 5)),
        min_rep_duration=float(sm_raw.get("min_rep_duration", 0.5)),
        min_partial_drop=float(sm_raw.get("min_partial_drop", 25)),
        partial_label=sm_raw.get("partial_label", "Amplitude insuffisante"),
        partial_message=sm_raw.get("partial_message", "Augmente l'amplitude"),
        direction=sm_raw.get("direction", "decrease"),
    )
    if sm.direction not in DIRECTIONS:
        raise ValueError(f"{where} : direction doit être parmi {DIRECTIONS}")
    if sm.direction == "increase":
        if not (sm.up < sm.rise < sm.down):
            raise ValueError(f"{where} : il faut up < rise < down dans state_machine (direction: increase)")
    elif not (sm.down < sm.rise < sm.up):
        raise ValueError(f"{where} : il faut down < rise < up dans state_machine")

    rules = tuple(_parse_rule(r, where) for r in data.get("rules", []) or [])
    ids = [r.id for r in rules]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{where} : identifiants de règles en double")

    display = tuple(data.get("display_angles", [primary]))
    features = tuple(data.get("ml_features", [primary]))
    for m in display + features:
        _check_metric(m, where)

    phases = dict(data.get("phase_labels", {}) or {})
    unknown = set(phases) - set(STATES)
    if unknown:
        raise ValueError(f"{where} : états inconnus dans phase_labels : {sorted(unknown)}")

    return ExerciseConfig(
        name=name,
        display_name=data.get("display_name", name),
        primary_metric=primary,
        state_machine=sm,
        rules=rules,
        required_landmarks=tuple(int(i) for i in data.get("required_landmarks", [])),
        display_angles=display,
        ml_features=features,
        ml_keypoints=bool(data.get("ml_keypoints", True)),
        camera_view=data.get("camera_view", ""),
        category=data.get("category", ""),
        description=data.get("description", ""),
        phase_labels=phases,
        source=source,
    )


def load_exercise(name_or_path: str | Path, directory: Path = EXERCISES_DIR) -> ExerciseConfig:
    """Charge un exercice par nom (``squat``) ou par chemin de fichier YAML."""
    path = Path(name_or_path)
    if path.suffix.lower() not in (".yaml", ".yml"):
        path = directory / f"{name_or_path}.yaml"
    if not path.exists():
        available = ", ".join(list_exercises(directory)) or "aucun"
        raise FileNotFoundError(f"Exercice introuvable : {path} (disponibles : {available})")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return parse_exercise(data, source=path)


def list_exercises(directory: Path = EXERCISES_DIR) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.yaml"))
