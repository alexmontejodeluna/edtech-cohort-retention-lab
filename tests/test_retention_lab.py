"""Pruebas automatizadas para edtech-cohort-retention-lab."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from retention_lab.charts import _slot_counts
from retention_lab.cli import run_pipeline
from retention_lab.features_sql import build_sqlite_db, extract_causal_features
from retention_lab.model import MODEL_FEATURE_NAMES, train_and_score
from retention_lab.simulator import generate_cohorts


def test_zero_future_leakage_perturbation() -> None:
    students, events = generate_cohorts(seed=2026)
    conn_clean = build_sqlite_db(students, events)
    feats_clean = extract_causal_features(conn_clean, cutoff_week=3)
    conn_clean.close()

    # Corrompemos agresivamente todas las semanas futuras (S4..S10).
    rng = np.random.default_rng(999)
    perturbed = []
    for ev in events:
        if ev.week >= 4:
            perturbed.append(
                ev.model_copy(
                    update={
                        "live_attendance": float(rng.uniform(0.0, 1.0)),
                        "async_video_ratio": float(rng.uniform(0.0, 1.0)),
                        "lms_logins": int(rng.integers(0, 30)),
                        "labs_submitted": int(rng.integers(0, 2)),
                        "lab_delay_days": float(rng.uniform(0.0, 15.0)),
                        "quiz_score": float(rng.uniform(0.0, 10.0)),
                    }
                )
            )
        else:
            perturbed.append(ev)

    conn_pert = build_sqlite_db(students, perturbed)
    feats_pert = extract_causal_features(conn_pert, cutoff_week=3)
    conn_pert.close()

    mat_clean = np.array([[getattr(r, c) for c in MODEL_FEATURE_NAMES] for r in feats_clean])
    mat_pert = np.array([[getattr(r, c) for c in MODEL_FEATURE_NAMES] for r in feats_pert])
    assert np.allclose(mat_clean, mat_pert, atol=0.0)

    scored_a, _, _, _, _, _ = train_and_score(feats_clean, students, budget_slots=24)
    scored_b, _, _, _, _, _ = train_and_score(feats_pert, students, budget_slots=24)
    assert np.allclose(
        [s.p_drop_cal for s in scored_a], [s.p_drop_cal for s in scored_b], atol=0.0
    )
    assert np.allclose(
        [s.tau_hat_w3 for s in scored_a], [s.tau_hat_w3 for s in scored_b], atol=0.0
    )


def test_calibration_and_annex_iii_disparity() -> None:
    students, events = generate_cohorts(seed=2026)
    conn = build_sqlite_db(students, events)
    feats = extract_causal_features(conn, cutoff_week=3)
    conn.close()

    scored, model_metrics, policies, _, _, _ = train_and_score(feats, students, budget_slots=24)
    m_naive, m_raw, m_platt = model_metrics
    assert m_platt.pr_auc > m_naive.pr_auc
    assert m_platt.roc_auc > m_naive.roc_auc
    assert m_platt.brier_score <= m_raw.brier_score
    assert m_platt.ece_5bin <= m_raw.ece_5bin

    pol_map = {p.policy: p for p in policies}
    assert pol_map["naive_attendance_rule"].annex_iii_fairness_pass is False
    assert pol_map["naive_attendance_rule"].modality_fpr_gap > 0.20
    # El modelo multimodal elimina falsas alarmas sobre alumnado trabajador asíncrono.
    assert pol_map["uplift_aware_hitl_triage"].modality_fpr_gap < pol_map["naive_attendance_rule"].modality_fpr_gap
    naive_ids = {s.student_id for s in sorted([x for x in scored if x.live_attendance_rate < 0.65], key=lambda z: z.live_attendance_rate)[:24]}
    uplift_ids = {s.student_id for s in sorted([x for x in scored if x.zero_activity_w2_w3_flag == 0], key=lambda z: z.tau_hat_w3, reverse=True)[:24]}
    naive_trap_fp = sum(1 for s in scored if s.archetype == "async_working_adult_trap" and s.student_id in naive_ids and s.dropped_out == 0)
    uplift_trap_fp = sum(1 for s in scored if s.archetype == "async_working_adult_trap" and s.student_id in uplift_ids and s.dropped_out == 0)
    assert naive_trap_fp >= 5
    assert uplift_trap_fp == 0


def test_budget_constrained_triage_outperforms_baselines() -> None:
    students, events = generate_cohorts(seed=2026)
    conn = build_sqlite_db(students, events)
    feats = extract_causal_features(conn, cutoff_week=3)
    conn.close()

    _, _, policies, _, _, _ = train_and_score(feats, students, budget_slots=24)
    pol_map = {p.policy: p for p in policies}
    for p in policies:
        assert p.slots_used <= 24

    best = pol_map["uplift_aware_hitl_triage"]
    assert best.unreachable_withdrawn_slots == 0
    assert best.admin_checkins > 0
    assert best.rescued_expected_students > pol_map["highest_risk_ml"].rescued_expected_students
    assert best.rescued_expected_students > pol_map["naive_attendance_rule"].rescued_expected_students
    assert best.rescued_expected_students > pol_map["reactive_w6_exam"].rescued_expected_students


def test_cli_run_and_audit_csv(tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    chart_path = tmp_path / "chart.png"
    report = run_pipeline(out_dir=out_dir, chart_path=chart_path, seed=2026, budget_slots=24)
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "triage_queue_cohort.csv").exists()
    assert (out_dir / "demo_payload.json").exists()
    assert chart_path.exists() and chart_path.stat().st_size > 20_000
    assert report.n_train + report.n_calibration + report.n_holdout == 480

    # Caso PASS (equidad entre modalidades).
    pass_csv = tmp_path / "pass.csv"
    with pass_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["student_id", "modality", "predicted_flag", "actual_dropout"])
        w.writeheader()
        for mod in ("presencial", "hibrido", "online_vespertino"):
            for i in range(10):
                w.writerow({"student_id": f"{mod}-{i}", "modality": mod, "predicted_flag": 1 if i == 0 else 0, "actual_dropout": 0})
    r_pass = subprocess.run([sys.executable, "-m", "retention_lab.cli", "audit", "--csv", str(pass_csv)], capture_output=True, text=True)
    assert r_pass.returncode == 0
    assert json.loads(r_pass.stdout)["status"] == "PASS"

    # Caso FAIL (sesgo contra online_vespertino).
    fail_csv = tmp_path / "fail.csv"
    with fail_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["student_id", "modality", "predicted_flag", "actual_dropout"])
        w.writeheader()
        for mod in ("presencial", "hibrido", "online_vespertino"):
            for i in range(10):
                flag = 1 if (mod == "online_vespertino" and i < 5) else 0
                w.writerow({"student_id": f"{mod}-{i}", "modality": mod, "predicted_flag": flag, "actual_dropout": 0})
    r_fail = subprocess.run([sys.executable, "-m", "retention_lab.cli", "audit", "--csv", str(fail_csv)], capture_output=True, text=True)
    assert r_fail.returncode == 2
    assert json.loads(r_fail.stdout)["status"] == "REVIEW_REQUIRED"


def test_slot_counts_exclude_expected_effects() -> None:
    students, events = generate_cohorts(seed=2026)
    conn = build_sqlite_db(students, events)
    features = extract_causal_features(conn, cutoff_week=3)
    conn.close()
    _, _, policies, _, _, _ = train_and_score(features, students, budget_slots=24)
    for policy in policies:
        assert sum(_slot_counts(policy)) == policy.slots_used == 24
    attendance = next(p for p in policies if p.policy == "naive_attendance_rule")
    assert _slot_counts(attendance) == (17, 7)
    assert attendance.rescued_expected_students == 1.98
    with pytest.raises(ValueError):
        _slot_counts(attendance.model_copy(update={"slots_used": 23}))
