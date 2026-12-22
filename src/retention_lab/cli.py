"""CLI principal: `retention-lab run` y `retention-lab audit --csv <archivo>`."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .charts import render_overview_chart
from .features_sql import build_sqlite_db, extract_causal_features
from .model import audit_csv_rows, train_and_score
from .schemas import BenchmarkReport
from .simulator import generate_cohorts


def run_pipeline(
    out_dir: Path = Path("results"),
    chart_path: Path = Path("assets/cohort_retention_overview.png"),
    seed: int = 2026,
    budget_slots: int = 24,
) -> BenchmarkReport:
    out_dir.mkdir(parents=True, exist_ok=True)
    students, events = generate_cohorts(seed=seed)
    conn = build_sqlite_db(students, events, db_path=":memory:")
    try:
        features = extract_causal_features(conn, cutoff_week=3)
    finally:
        conn.close()

    scored, model_metrics, policies, budget_curve, platt_a, platt_b = train_and_score(
        features, students, budget_slots=budget_slots
    )

    n_train = sum(1 for s in students if s.split == "train")
    n_cal = sum(1 for s in students if s.split == "calibration")
    holdout_stu = [s for s in students if s.split == "holdout"]

    report = BenchmarkReport(
        seed=seed,
        n_train=n_train,
        n_calibration=n_cal,
        n_holdout=len(holdout_stu),
        holdout_dropouts=sum(s.dropped_out for s in holdout_stu),
        budget_slots=budget_slots,
        faculty_minutes_per_slot=25,
        illustrative_tuition_eur=1800.0,
        illustrative_slot_cost_eur=35.0,
        cutoff_week=3,
        platt_slope=platt_a,
        platt_intercept=platt_b,
        model_metrics=model_metrics,
        policies=policies,
        budget_curve=budget_curve,
        caveat_es=(
            "Datos 100 % sintéticos (seed=2026) generados para docencia y validación de protocolos "
            "de coordinación académica. Los efectos contrafactuales de tutoría e importes económicos "
            "(1.800 EUR matrícula retenida / 35 EUR por tutoría de 25 min) son ilustrativos y "
            "deben recalibrarse con registros históricos reales anonimizados antes de producción."
        ),
    )

    (out_dir / "metrics.json").write_text(
        json.dumps(report.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_path = out_dir / "triage_queue_cohort.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "student_id",
                "modality",
                "prior_coding",
                "live_attendance_rate",
                "async_engagement_rate",
                "lab_completion_rate",
                "avg_lab_delay_days",
                "quiz_avg_w1_w3",
                "zero_activity_w2_w3_flag",
                "w6_exam_score",
                "p_drop_cal",
                "tau_hat_w3",
                "recommended_action",
                "predicted_flag",
                "actual_dropout",
            ],
        )
        writer.writeheader()
        for s in sorted(scored, key=lambda item: item.tau_hat_w3, reverse=True):
            writer.writerow(
                {
                    "student_id": s.student_id,
                    "modality": s.modality,
                    "prior_coding": int(s.prior_coding),
                    "live_attendance_rate": s.live_attendance_rate,
                    "async_engagement_rate": s.async_engagement_rate,
                    "lab_completion_rate": s.lab_completion_rate,
                    "avg_lab_delay_days": s.avg_lab_delay_days,
                    "quiz_avg_w1_w3": s.quiz_avg_w1_w3,
                    "zero_activity_w2_w3_flag": s.zero_activity_w2_w3_flag,
                    "w6_exam_score": s.w6_exam_score,
                    "p_drop_cal": s.p_drop_cal,
                    "tau_hat_w3": s.tau_hat_w3,
                    "recommended_action": s.recommended_action,
                    "predicted_flag": 1 if s.recommended_action == "tutoria_w3_hitl" else 0,
                    "actual_dropout": s.dropped_out,
                }
            )

    demo_payload = {
        "summary": {
            "seed": seed,
            "n_holdout": len(holdout_stu),
            "holdout_dropouts": sum(s.dropped_out for s in holdout_stu),
            "default_budget": budget_slots,
            "tuition_eur": 1800,
            "slot_cost_eur": 35,
            "max_fpr_gap": 0.10,
        },
        "students": [
            {
                "id": s.student_id,
                "mod": s.modality,
                "code": int(s.prior_coding),
                "arch": s.archetype,
                "live": s.live_attendance_rate,
                "async": s.async_engagement_rate,
                "comb": s.combined_engagement_rate,
                "labs": s.lab_completion_rate,
                "delay": s.avg_lab_delay_days,
                "ltrend": s.login_trend_w3_vs_w1,
                "quiz": s.quiz_avg_w1_w3,
                "zero23": s.zero_activity_w2_w3_flag,
                "w6": s.w6_exam_score,
                "drop": s.dropped_out,
                "p": s.p_drop_cal,
                "tau": s.tau_hat_w3,
                "tw3": s.tau_true_w3,
                "tw6": s.tau_true_w6,
            }
            for s in scored
        ],
    }
    (out_dir / "demo_payload.json").write_text(
        json.dumps(demo_payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"
    )

    render_overview_chart(report, chart_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="retention-lab",
        description="Alerta temprana en Semana 3, triaje de tutorías y auditoría Anexo III.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Ejecuta el benchmark completo y genera artefactos.")
    p_run.add_argument("--seed", type=int, default=2026)
    p_run.add_argument("--budget", type=int, default=24)

    p_audit = sub.add_parser(
        "audit", help="Audita equidad FPR entre modalidades en un CSV de cohorte."
    )
    p_audit.add_argument("--csv", required=True, type=Path)
    p_audit.add_argument("--max-fpr-gap", type=float, default=0.10)

    args = parser.parse_args(argv)
    if args.command == "run":
        report = run_pipeline(seed=args.seed, budget_slots=args.budget)
        print("=== SEÑAL TEMPRANA SEMANA 3 (COHORTE HOLDOUT n=120) ===")
        for m in report.model_metrics:
            print(
                f"  {m.name:<28} | ROC={m.roc_auc:.3f} | PR={m.pr_auc:.3f} | "
                f"Brier={m.brier_score:.3f} | ECE={m.ece_5bin:.3f} | Cap@{report.budget_slots}={m.w3_capture_top25*100:.1f}%"
            )
        print(f"\n=== POLÍTICAS DE ASIGNACIÓN (PRESUPUESTO = {report.budget_slots} PLAZAS) ===")
        for p in report.policies:
            gate = "PASS" if p.annex_iii_fairness_pass else "FAIL"
            print(
                f"  {p.label_es:<32} | Resc={p.rescued_expected_students:4.2f} | "
                f"AdminChk={p.admin_checkins:2d} | Irrec={p.unreachable_withdrawn_slots:2d} | "
                f"FP={p.false_alarm_slots:2d} | ΔFPR={p.modality_fpr_gap*100:4.1f}pp | "
                f"AnexoIII={gate} | Neto=€{p.net_program_value_eur:,.0f}"
            )
        return 0

    with args.csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    res = audit_csv_rows(rows, max_fpr_gap=args.max_fpr_gap)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
