"""Bilan de séance et exports (EF-17, EF-18)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from coach.session import SessionManager, fmt_score

DISCLAIMER = (
    "Cette application donne des conseils d'exécution et ne constitue pas un avis médical. "
    "En cas de douleur, arrêtez l'exercice et consultez un professionnel de santé."
)


def summary_markdown(summary: dict, display_name: str) -> str:
    lines = [
        f"# Bilan de séance – {display_name}",
        "",
        f"*{datetime.now():%d/%m/%Y %H:%M}*",
        "",
        "| Indicateur | Valeur |",
        "|---|---|",
    ]
    if summary.get("target"):
        lines.append(f"| Objectif | {summary['target']} |")
    lines += [
        f"| Répétitions comptées | {summary['total_reps']} |",
        f"| Répétitions correctes | {summary['good_reps']} |",
        f"| Répétitions incorrectes | {summary['bad_reps']} |",
        f"| Tentatives incomplètes (non comptées) | {summary['partial_reps']} |",
        f"| Taux de bonne exécution | {summary['good_rate'] * 100:.0f} % |",
        f"| Score global | {fmt_score(summary)} |",
        f"| Durée | {summary['duration_s']} s |",
    ]
    if summary.get("mean_rep_duration_s"):
        lines.append(f"| Durée moyenne d'une répétition | {summary['mean_rep_duration_s']} s |")
    lines += ["", "## Erreurs fréquentes", ""]
    if summary["frequent_errors"]:
        lines += [f"- {label} : {n}" for label, n in summary["frequent_errors"]]
    else:
        lines.append("Aucune erreur détectée.")
    if summary.get("warnings"):
        lines += ["", "## Points d'attention (non bloquants)", ""]
        lines += [f"- {label} : {n}" for label, n in summary["warnings"]]
    lines += ["", "---", "", f"*{DISCLAIMER}*", ""]
    return "\n".join(lines)


def save_angle_plot(session: SessionManager, primary: str, path: Path) -> Path | None:
    df = session.frames_dataframe()
    if df.empty or primary not in df.columns:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(df["t"], df[primary], lw=1.4, label=primary)
    for r in session.reps:
        ax.axvspan(r.t_start, r.t_end, color="tab:green" if r.is_good else "tab:red", alpha=0.15)
    for p in session.partials:
        ax.axvspan(p.t_start, p.t_end, color="tab:orange", alpha=0.15)
    ax.set_xlabel("temps (s)")
    ax.set_ylabel("angle (°)")
    ax.set_title("Angle principal – vert : correcte, rouge : incorrecte, orange : incomplète")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def write_report(session: SessionManager, out_dir: str | Path, display_name: str, primary: str, use_target: bool = True) -> dict:
    """Écrit reps.csv, frames.csv, summary.json, report.md et angles.png."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = session.summary(use_target)
    session.reps_dataframe().to_csv(out / "reps.csv", index=False, encoding="utf-8")
    session.frames_dataframe().to_csv(out / "frames.csv", index=False, encoding="utf-8")
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    (out / "report.md").write_text(summary_markdown(summary, display_name), encoding="utf-8")
    save_angle_plot(session, primary, out / "angles.png")
    return summary
