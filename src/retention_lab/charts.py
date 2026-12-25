"""Generación de gráfico comparativo de 4 paneles legible en móvil y desktop."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .schemas import BenchmarkReport, PolicyOutcome

PALETTE = {
    "reactive": "#94A3B8",
    "naive": "#DC2626",
    "ml_risk": "#2563EB",
    "uplift": "#059669",
    "slate": "#1E293B",
    "muted": "#64748B",
    "amber": "#D97706",
    "bg": "#F8FAFC",
}


def _slot_counts(policy: PolicyOutcome) -> tuple[int, int]:
    """Cada plaza se asigna a una persona. El efecto esperado se calcula aparte."""
    tp, fp = policy.tp_dropouts_flagged, policy.fp_engaged_flagged
    if min(tp, fp) < 0 or tp + fp != policy.slots_used:
        raise ValueError(f"{policy.policy}: el reparto no coincide con las plazas asignadas")
    return tp, fp


def render_overview_chart(report: BenchmarkReport, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=150)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"¿A quién ofrecer una tutoría en la semana 3? · {report.n_holdout} casos sintéticos de evaluación",
        fontsize=17,
        fontweight="bold",
        color=PALETTE["slate"],
        y=0.97,
    )
    fig.text(
        0.5,
        0.935,
        f"Datos hasta la semana 3 · Calibración de Platt · Presupuesto de {report.budget_slots} tutorías ({report.budget_slots * report.faculty_minutes_per_slot / 60:.0f} h)",
        ha="center",
        fontsize=10.5,
        color=PALETTE["muted"],
    )

    # Panel A: Señal Semana 3 (ROC-AUC, PR-AUC, Captura Top-25 %, 1 - ECE)
    ax = axes[0, 0]
    ax.set_facecolor(PALETTE["bg"])
    metric_names = ["ROC-AUC", "PR-AUC", f"Captura S3\n(Top {report.budget_slots})"]
    x = np.arange(len(metric_names))
    w = 0.25
    colors_m = [PALETTE["naive"], "#6366F1", PALETTE["uplift"]]
    short_labels = ["Asistencia <65 %", "ML sin calibrar", "ML + Platt (S3)"]
    for i, (m, col, lbl) in enumerate(zip(report.model_metrics, colors_m, short_labels)):
        vals = [m.roc_auc, m.pr_auc, m.w3_capture_top25]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.7)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.02,
                f"{v:.3f}".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=PALETTE["slate"],
            )
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=10, fontweight="bold", color=PALETTE["slate"])
    ax.set_ylabel("Puntuación (0–1)", fontsize=10, color=PALETTE["slate"])
    ax.set_title("A. Calidad de señal temprana en Semana 3", fontsize=12.5, fontweight="bold", color=PALETTE["slate"], pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", fontsize=8.5, bbox_to_anchor=(0.5, 1.0))

    # Panel B: Auditoría de sesgo Anexo III — FPR por modalidad
    ax = axes[0, 1]
    ax.set_facecolor(PALETTE["bg"])
    modalities = ["presencial", "hibrido", "online_vespertino"]
    mod_labels = ["Presencial", "Híbrido", "Online\nVespertino"]
    mx = np.arange(len(modalities))
    pol_by_name = {p.policy: p for p in report.policies}
    compare_pols = [
        ("naive_attendance_rule", "Regla asistencia <65 %", PALETTE["naive"]),
        ("highest_risk_ml", "ML mayor riesgo", PALETTE["ml_risk"]),
        ("uplift_aware_hitl_triage", "Triaje recuperable + HITL", PALETTE["uplift"]),
    ]
    for i, (pname, lbl, col) in enumerate(compare_pols):
        pol = pol_by_name[pname]
        row_map = {r.group: r.fpr for r in pol.subgroup_rows if r.group_by == "modality"}
        vals = [row_map[m] * 100.0 for m in modalities]
        bars = ax.bar(mx + (i - 1) * w, vals, width=w, color=col, label=f"{lbl} (ΔFPR {pol.modality_fpr_gap*100:.1f} pp)".replace(".", ","), edgecolor="white", linewidth=0.7)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.9,
                f"{v:.1f} %".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color=PALETTE["slate"],
            )
    ax.text(
        0.98,
        0.95,
        "Criterio del ejercicio\nRevisión humana y brecha de\nfalsos positivos ≤ 10 puntos\n"
        f"Triaje con revisión: {pol_by_name['uplift_aware_hitl_triage'].modality_fpr_gap * 100:.1f} pp".replace(".", ","),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        color=PALETTE["slate"],
        bbox={"boxstyle": "round,pad=0.45", "fc": "#FFFBEB", "ec": PALETTE["amber"], "lw": 1.1},
    )
    ax.set_ylim(0, 44.0)
    ax.set_xticks(mx)
    ax.set_xticklabels(mod_labels, fontsize=10, fontweight="bold", color=PALETTE["slate"])
    ax.set_ylabel("Falsos positivos en alumnado activo (%)", fontsize=9.8, color=PALETTE["slate"])
    ax.set_title("B. Falsos positivos por modalidad de estudio", fontsize=12.5, fontweight="bold", color=PALETTE["slate"], pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.0)

    # Panel C: Curva de presupuesto (0–60 plazas)
    ax = axes[1, 0]
    ax.set_facecolor(PALETTE["bg"])
    budgets = [pt.budget_slots for pt in report.budget_curve]
    ax.plot(budgets, [pt.reactive_w6_exam for pt in report.budget_curve], marker="s", markersize=4.5, lw=2.1, color=PALETTE["reactive"], label="Reactivo (S6 < 5,0)")
    ax.plot(budgets, [pt.naive_attendance_rule for pt in report.budget_curve], marker="^", markersize=4.5, lw=2.1, color=PALETTE["naive"], label="Regla asistencia <65 %")
    ax.plot(budgets, [pt.highest_risk_ml for pt in report.budget_curve], marker="o", markersize=4.5, lw=2.2, color=PALETTE["ml_risk"], label="ML mayor riesgo")
    ax.plot(budgets, [pt.uplift_aware_hitl_triage for pt in report.budget_curve], marker="D", markersize=5.2, lw=2.8, color=PALETTE["uplift"], label="Triaje recuperable + HITL")
    ax.axvline(report.budget_slots, color=PALETTE["slate"], linestyle=":", linewidth=1.4)
    pol_up = pol_by_name["uplift_aware_hitl_triage"]
    ax.annotate(
        f"{report.budget_slots} plazas\n{pol_up.rescued_expected_students:.2f} evitados".replace(".", ","),
        xy=(report.budget_slots, pol_up.rescued_expected_students),
        xytext=(report.budget_slots + 3.5, pol_up.rescued_expected_students + 0.9),
        arrowprops={"arrowstyle": "->", "color": PALETTE["uplift"], "lw": 1.3},
        fontsize=9,
        fontweight="bold",
        color=PALETTE["uplift"],
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": PALETTE["uplift"], "alpha": 0.95},
    )
    ax.set_xlabel("Plazas de tutoría docente (25 min / plaza)", fontsize=10, color=PALETTE["slate"])
    ax.set_ylabel("Abandonos evitados en la simulación", fontsize=10, color=PALETTE["slate"])
    ax.set_title("C. Abandonos que se espera evitar con las tutorías", fontsize=12.5, fontweight="bold", color=PALETTE["slate"], pad=10)
    ax.set_xlim(-1, 52)
    ax.set_ylim(0, max(pt.uplift_aware_hitl_triage for pt in report.budget_curve) + 3.2)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.4)

    # Panel D: las plazas son recuentos y los efectos esperados son estimaciones.
    ax = axes[1, 1]
    ax.set_facecolor(PALETTE["bg"])
    order = ["reactive_w6_exam", "naive_attendance_rule", "highest_risk_ml", "uplift_aware_hitl_triage"]
    plabels = ["Reactivo\nS6 < 5,0", "Asistencia\n< 65 %", "ML mayor\nriesgo", "Triaje\nrecuperable\n+ HITL"]
    px = np.arange(len(order))

    tp, fp = np.array([_slot_counts(pol_by_name[k]) for k in order]).T
    used = tp + fp
    ax.set_axisbelow(True)
    for counts, base, color, label in (
        (tp, np.zeros_like(tp), PALETTE["ml_risk"], "Abandono en el escenario sin intervención"),
        (fp, tp, PALETTE["naive"], "Continuidad (falso positivo)"),
    ):
        bars = ax.bar(px, counts, bottom=base, color=color, width=0.56, label=label)
        for bar, count in zip(bars, counts):
            if count:
                ax.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_y() + count / 2, str(count),
                    ha="center", va="center", fontsize=8.2, fontweight="bold", color="white",
                )

    for i, key in enumerate(order):
        expected = pol_by_name[key].rescued_expected_students
        ax.text(
            i, used[i] + 0.6, f"{expected:.2f} evitados".replace(".", ","),
            ha="center", va="bottom", fontsize=9, fontweight="bold", color=PALETTE["slate"],
        )

    ax.set_ylim(0, max(used) * 1.24 + 1)
    ax.set_xticks(px)
    ax.set_xticklabels(plabels, fontsize=9.5, fontweight="bold", color=PALETTE["slate"])
    ax.set_ylabel("Plazas asignadas", fontsize=10, color=PALETTE["slate"])
    ax.set_title(
        "D. Reparto de plazas y estimación de abandonos evitados",
        fontsize=12.5, fontweight="bold", color=PALETTE["slate"], pad=10,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", fontsize=7.9)

    fig.text(
        0.5,
        0.015,
        "Datos y efectos simulados. Las barras del panel D cuentan plazas. Las cifras superiores estiman el efecto de la tutoría. MIT · Alejandro Montejo de Luna.",
        ha="center",
        fontsize=8.8,
        color=PALETTE["muted"],
    )
    fig.tight_layout(rect=[0.01, 0.035, 0.99, 0.92])
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
