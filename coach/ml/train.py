"""Entraînement et comparaison des classifieurs bonne / mauvaise exécution (section 9.5).

* Modèles : régression logistique (référence), Random Forest, SVM, XGBoost.
* Répartition par personne : 70 % entraînement, 15 % validation, 15 % test.
* Comparaison par validation croisée à 5 plis séparée par personne
  (StratifiedGroupKFold) sur entraînement + validation.
* Seuil de décision réglé sur la validation (F1 maximal avec rappel
  « mauvaise » ≥ 0,85 si possible), puis évaluation finale sur le test.
* Graine fixée (ENF-10).

Usage :
    python -m coach.ml.train --data data/processed/squat_reps.csv --exercise squat
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from coach.config import ROOT_DIR, load_exercise
from coach.ml.classifier import MODELS_DIR
from coach.ml.features import feature_names

SEED = 42
TARGET_RECALL = 0.85


def _prep(model) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", model),
    ])


def candidate_models(pos_weight: float = 1.0) -> dict[str, Pipeline]:
    models = {
        "logreg": _prep(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
        "random_forest": _prep(RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
        "svm": _prep(CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=SEED), ensemble=False)),
    }
    try:
        from xgboost import XGBClassifier

        models["xgboost"] = _prep(XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.8,
            scale_pos_weight=pos_weight, eval_metric="logloss", random_state=SEED, n_jobs=-1,
        ))
    except ImportError:
        pass
    return models


def _metrics(y_true, prob, thr) -> dict:
    pred = (prob >= thr).astype(int)
    return {
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall_bad": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def tune_threshold(y_true, prob) -> float:
    best_thr, best_key = 0.5, (-1, -1.0)
    for thr in np.linspace(0.2, 0.8, 25):
        pred = (prob >= thr).astype(int)
        rec = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        key = (int(rec >= TARGET_RECALL), f1)
        if key > best_key:
            best_key, best_thr = key, float(thr)
    return round(best_thr, 3)


def split_by_person(groups: np.ndarray, y: np.ndarray):
    """Indices (train, val, test) ≈ 70/15/15, sans personne commune."""
    idx = np.arange(len(groups))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    dev, test = next(gss.split(idx, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=SEED)
    tr, va = next(gss2.split(dev, y[dev], groups[dev]))
    return dev[tr], dev[va], test


def train(data: pd.DataFrame, exercise_name: str, out_dir: Path = MODELS_DIR, report_dir: Path | None = None, error_type: bool = False) -> dict:
    np.random.seed(SEED)
    exercise = load_exercise(exercise_name)
    data = data[data["exercise"] == exercise.name].reset_index(drop=True)
    cols = [c for c in feature_names(exercise) if c in data.columns]
    if not cols:
        raise ValueError("Aucune colonne de caractéristiques trouvée dans les données")
    X = data[cols].astype(float)
    y = (data["label"] == "bad").astype(int).to_numpy()
    groups = data["person_id"].astype(str).to_numpy()
    n_persons = len(np.unique(groups))
    if n_persons < 4:
        raise ValueError(f"Au moins 4 personnes sont nécessaires pour une séparation par personne ({n_persons} trouvée(s))")
    if len(np.unique(y)) < 2:
        raise ValueError("Les données doivent contenir des répétitions « good » et « bad »")

    tr, va, te = split_by_person(groups, y)
    dev = np.concatenate([tr, va])
    pos_weight = float((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum()))
    n_splits = min(5, len(np.unique(groups[dev])))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    cv_results = {}
    for name, model in candidate_models(pos_weight).items():
        f1s, recs = [], []
        for a, b in cv.split(X.iloc[dev], y[dev], groups[dev]):
            m = clone(model).fit(X.iloc[dev[a]], y[dev[a]])
            pred = m.predict(X.iloc[dev[b]])
            f1s.append(f1_score(y[dev[b]], pred, zero_division=0))
            recs.append(recall_score(y[dev[b]], pred, zero_division=0))
        cv_results[name] = {"f1_mean": round(float(np.mean(f1s)), 4), "f1_std": round(float(np.std(f1s)), 4), "recall_bad_mean": round(float(np.mean(recs)), 4)}
        print(f"{name:14s} F1 = {np.mean(f1s):.3f} ± {np.std(f1s):.3f}   rappel « mauvaise » = {np.mean(recs):.3f}")

    best = max(cv_results, key=lambda k: cv_results[k]["f1_mean"])
    models = candidate_models(pos_weight)
    m_tr = clone(models[best]).fit(X.iloc[tr], y[tr])
    thr = tune_threshold(y[va], m_tr.predict_proba(X.iloc[va])[:, 1]) if len(np.unique(y[va])) == 2 else 0.5
    final = clone(models[best]).fit(X.iloc[dev], y[dev])
    test_metrics = _metrics(y[te], final.predict_proba(X.iloc[te])[:, 1], thr)
    print(f"\nModèle retenu : {best} (seuil {thr})  —  test : F1 = {test_metrics['f1']}, rappel « mauvaise » = {test_metrics['recall_bad']}")

    error_model = None
    if error_type and "error_type" in data.columns:
        bad = data[(data["label"] == "bad") & data["error_type"].notna() & (data["error_type"] != "")]
        if bad["error_type"].nunique() >= 2:
            error_model = _prep(RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1))
            error_model.fit(bad[cols].astype(float), bad["error_type"].astype(str))

    info = {
        "exercise": exercise.name,
        "model_name": best,
        "threshold": thr,
        "seed": SEED,
        "n_samples": int(len(y)),
        "n_bad": int(y.sum()),
        "n_persons": int(n_persons),
        "split_persons": {k: sorted(map(str, np.unique(groups[i]))) for k, i in (("train", tr), ("val", va), ("test", te))},
        "cv": cv_results,
        "test": test_metrics,
        "objective_met": test_metrics["f1"] >= 0.85 and test_metrics["recall_bad"] >= 0.85,
        "error_type_model": error_model is not None,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "feature_names": cols, "threshold": thr, "error_model": error_model, "info": info}, out_dir / f"{exercise.name}.pkl")
    report_dir = report_dir or (ROOT_DIR / "reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    with open(report_dir / f"train_{exercise.name}.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"Modèle : {out_dir / (exercise.name + '.pkl')}   Rapport : {report_dir / ('train_' + exercise.name + '.json')}")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, nargs="+", required=True, help="fichier(s) *_reps.csv")
    ap.add_argument("--exercise", required=True)
    ap.add_argument("--out", type=Path, default=MODELS_DIR)
    ap.add_argument("--error-type", action="store_true", help="entraîner aussi le modèle multi-classes du type d'erreur (EF-12)")
    args = ap.parse_args(argv)
    data = pd.concat([pd.read_csv(p) for p in args.data], ignore_index=True)
    train(data, args.exercise, args.out, error_type=args.error_type)
    return 0


if __name__ == "__main__":
    sys.exit(main())
