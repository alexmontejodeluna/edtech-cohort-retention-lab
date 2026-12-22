"""Modelos NumPy puros (IRLS L2, calibración Platt, T-Learner) y auditoría Anexo III."""

from __future__ import annotations

import numpy as np

from .schemas import (
    BudgetCurvePoint,
    ModelMetrics,
    PolicyName,
    PolicyOutcome,
    ScoredStudent,
    StudentProfile,
    SubgroupFairnessRow,
    Week3Features,
)

# Deliberadamente omite `modality`, `live_attendance_rate` y `async_engagement_rate` crudas;
# usa `combined_engagement_rate = max(live, async)` para tratar con equidad las tres modalidades.
MODEL_FEATURE_NAMES = [
    "combined_engagement_rate",
    "lab_completion_rate",
    "avg_lab_delay_days",
    "login_trend_w3_vs_w1",
    "quiz_avg_w1_w3",
    "quiz_slope_w1_w3",
    "zero_activity_w2_w3_flag",
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _feature_matrix(rows: list[Week3Features]) -> np.ndarray:
    return np.array(
        [[getattr(r, col) for col in MODEL_FEATURE_NAMES] for r in rows],
        dtype=np.float64,
    )


class IRLSLogisticRegression:
    """Regresión logística regularizada L2 entrenada con IRLS en NumPy puro."""

    def __init__(self, l2_reg: float = 2.0, max_iter: int = 40) -> None:
        self.l2_reg = l2_reg
        self.max_iter = max_iter
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "IRLSLogisticRegression":
        self.mean_ = x.mean(axis=0)
        self.std_ = np.where(x.std(axis=0) < 1e-8, 1.0, x.std(axis=0))
        xs = (x - self.mean_) / self.std_
        xb = np.column_stack([np.ones(len(xs)), xs])
        w = np.zeros(xb.shape[1], dtype=np.float64)
        reg = np.eye(xb.shape[1], dtype=np.float64) * self.l2_reg
        reg[0, 0] = 0.0

        for _ in range(self.max_iter):
            p = _sigmoid(xb @ w)
            r = np.clip(p * (1.0 - p), 1e-6, 0.25)
            grad = xb.T @ (p - y) + reg @ w
            hess = (xb.T * r) @ xb + reg + np.eye(xb.shape[1]) * 1e-6
            step = np.linalg.solve(hess, grad)
            w -= step
            if np.max(np.abs(step)) < 1e-6:
                break

        self.weights_ = w
        return self

    def predict_logit(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None and self.weights_ is not None
        xs = (x - self.mean_) / self.std_
        xb = np.column_stack([np.ones(len(xs)), xs])
        return xb @ self.weights_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(self.predict_logit(x))


def fit_platt_calibrator(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Ajusta sigmoid(a * logit + b) vía IRLS 2D sobre el split de calibración."""
    xb = np.column_stack([logits, np.ones(len(logits))])
    theta = np.array([1.0, 0.0], dtype=np.float64)
    reg = np.diag([1e-3, 1e-3])
    for _ in range(40):
        p = _sigmoid(xb @ theta)
        r = np.clip(p * (1.0 - p), 1e-6, 0.25)
        grad = xb.T @ (p - y) + reg @ (theta - np.array([1.0, 0.0]))
        hess = (xb.T * r) @ xb + reg
        step = np.linalg.solve(hess, grad)
        theta -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    a = float(np.clip(theta[0], 0.15, 5.0))
    b = float(np.clip(theta[1], -4.0, 4.0))
    return a, b


def roc_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    rank_sum_pos = float(ranks[pos].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    rec_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - rec_prev) * precision))


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((probs - y_true) ** 2))


def ece_5bin(y_true: np.ndarray, probs: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 6)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(probs[mask].mean()) - float(y_true[mask].mean()))
    return float(ece)


def _compute_subgroup_rows(
    students: list[ScoredStudent], flagged_ids: set[str]
) -> tuple[list[SubgroupFairnessRow], float, float]:
    rows: list[SubgroupFairnessRow] = []

    def _add(group_by: str, values: list[str], attr: str) -> float:
        fprs: list[float] = []
        for val in values:
            subset = [
                s
                for s in students
                if (s.modality == val if attr == "modality" else ("con_base" if s.prior_coding else "sin_base") == val)
            ]
            pos = [s for s in subset if s.dropped_out == 1]
            neg = [s for s in subset if s.dropped_out == 0]
            tp = sum(1 for s in pos if s.student_id in flagged_ids)
            fp = sum(1 for s in neg if s.student_id in flagged_ids)
            tpr = tp / len(pos) if pos else 0.0
            fpr = fp / len(neg) if neg else 0.0
            fprs.append(fpr)
            rows.append(
                SubgroupFairnessRow(
                    group_by=group_by,  # type: ignore[arg-type]
                    group=val,
                    n=len(subset),
                    n_pos=len(pos),
                    n_neg=len(neg),
                    flagged=tp + fp,
                    tp=tp,
                    fp=fp,
                    tpr=round(tpr, 4),
                    fpr=round(fpr, 4),
                )
            )
        return float(max(fprs) - min(fprs)) if len(fprs) >= 2 else 0.0

    mod_gap = _add("modality", ["presencial", "hibrido", "online_vespertino"], "modality")
    code_gap = _add("prior_coding", ["sin_base", "con_base"], "prior_coding")
    return rows, round(mod_gap, 4), round(code_gap, 4)


def _select_flagged_ids(
    students: list[ScoredStudent], policy: PolicyName, budget: int
) -> tuple[set[str], int, bool]:
    """Devuelve (flagged_ids, admin_checkins, human_in_the_loop)."""
    if policy == "reactive_w6_exam":
        eligible = sorted(
            [s for s in students if s.w6_exam_score < 5.0],
            key=lambda s: s.w6_exam_score,
        )
        return {s.student_id for s in eligible[:budget]}, 0, True

    if policy == "naive_attendance_rule":
        # Regla ciega: ordena por menor asistencia en directo (<0.65).
        eligible = sorted(
            [s for s in students if s.live_attendance_rate < 0.65],
            key=lambda s: s.live_attendance_rate,
        )
        return {s.student_id for s in eligible[:budget]}, 0, False

    if policy == "highest_risk_ml":
        ordered = sorted(students, key=lambda s: s.p_drop_cal, reverse=True)
        return {s.student_id for s in ordered[:budget]}, 0, False

    # uplift_aware_hitl_triage: prioriza lift de rescate estimado y deriva abandono silencioso a check-in admin 3 min.
    admin_checkins = sum(1 for s in students if s.zero_activity_w2_w3_flag == 1)
    eligible = sorted(
        [s for s in students if s.zero_activity_w2_w3_flag == 0],
        key=lambda s: s.tau_hat_w3,
        reverse=True,
    )
    return {s.student_id for s in eligible[:budget]}, admin_checkins, True


def evaluate_policy(
    students: list[ScoredStudent],
    policy: PolicyName,
    budget_slots: int,
    faculty_minutes_per_slot: int = 25,
    tuition_eur: float = 1800.0,
    slot_cost_eur: float = 35.0,
    max_fpr_gap_threshold: float = 0.10,
) -> PolicyOutcome:
    labels = {
        "reactive_w6_exam": "Reactivo (parcial S6 < 5,0)",
        "naive_attendance_rule": "Regla ciega (asistencia < 65 %)",
        "highest_risk_ml": "ML mayor riesgo (sin uplift)",
        "uplift_aware_hitl_triage": "Triaje recuperable + HITL (S3)",
    }
    flagged_ids, admin_checkins, hitl = _select_flagged_ids(students, policy, budget_slots)
    flagged = [s for s in students if s.student_id in flagged_ids]
    total_dropouts = sum(1 for s in students if s.dropped_out == 1)
    tp = sum(1 for s in flagged if s.dropped_out == 1)
    fp = sum(1 for s in flagged if s.dropped_out == 0)

    if policy == "reactive_w6_exam":
        rescued = sum(s.tau_true_w6 for s in flagged if s.dropped_out == 1)
        rescued_persuadables = sum(
            s.tau_true_w6
            for s in flagged
            if s.dropped_out == 1 and s.archetype == "persuadable_mid_risk"
        )
        early_w3_capture = 0.0
    else:
        rescued = sum(s.tau_true_w3 for s in flagged if s.dropped_out == 1)
        rescued_persuadables = sum(
            s.tau_true_w3
            for s in flagged
            if s.dropped_out == 1 and s.archetype == "persuadable_mid_risk"
        )
        early_w3_capture = tp / total_dropouts if total_dropouts else 0.0

    unreachable_slots = sum(
        1 for s in flagged if s.archetype == "already_withdrawn_high_risk"
    )
    slots_used = len(flagged)
    faculty_hours = slots_used * faculty_minutes_per_slot / 60.0
    retained_eur = rescued * tuition_eur
    faculty_cost = slots_used * slot_cost_eur
    net_eur = retained_eur - faculty_cost

    subgroup_rows, mod_gap, code_gap = _compute_subgroup_rows(students, flagged_ids)
    # Puerta Anexo III: brecha FPR entre modalidades <= 10 pp y supervisión humana obligatoria.
    fairness_pass = (mod_gap <= max_fpr_gap_threshold) and hitl

    return PolicyOutcome(
        policy=policy,
        label_es=labels[policy],
        budget_slots=budget_slots,
        slots_used=slots_used,
        faculty_hours=round(faculty_hours, 2),
        human_in_the_loop=hitl,
        admin_checkins=admin_checkins,
        early_w3_capture_rate=round(early_w3_capture, 4),
        tp_dropouts_flagged=tp,
        fp_engaged_flagged=fp,
        rescued_expected_students=round(rescued, 2),
        rescued_persuadables=round(rescued_persuadables, 2),
        unreachable_withdrawn_slots=unreachable_slots,
        false_alarm_slots=fp,
        retained_tuition_eur=round(retained_eur, 2),
        faculty_cost_eur=round(faculty_cost, 2),
        net_program_value_eur=round(net_eur, 2),
        modality_fpr_gap=mod_gap,
        prior_coding_fpr_gap=code_gap,
        annex_iii_fairness_pass=fairness_pass,
        subgroup_rows=subgroup_rows,
    )


def train_and_score(
    features: list[Week3Features],
    profiles: list[StudentProfile],
    budget_slots: int = 24,
) -> tuple[
    list[ScoredStudent],
    list[ModelMetrics],
    list[PolicyOutcome],
    list[BudgetCurvePoint],
    float,
    float,
]:
    profile_map = {p.student_id: p for p in profiles}
    train_rows = [r for r in features if r.split == "train"]
    cal_rows = [r for r in features if r.split == "calibration"]
    hold_rows = [r for r in features if r.split == "holdout"]
    hist_rows = train_rows + cal_rows

    x_train = _feature_matrix(train_rows)
    y_train = np.array([r.dropped_out for r in train_rows], dtype=np.float64)
    x_cal = _feature_matrix(cal_rows)
    y_cal = np.array([r.dropped_out for r in cal_rows], dtype=np.float64)
    x_hold = _feature_matrix(hold_rows)
    y_hold = np.array([r.dropped_out for r in hold_rows], dtype=np.float64)

    # 1) Modelo calibrado de riesgo de abandono (entrenado en cohortes históricas sin tratar para estimar riesgo base).
    # Nota: sobre un holdout sin intervención previa, entrenar sobre t=0 evita sesgo de atenuación del riesgo.
    t_train = np.array([r.treated_hist for r in train_rows], dtype=np.float64)
    t_cal = np.array([r.treated_hist for r in cal_rows], dtype=np.float64)
    clf = IRLSLogisticRegression(l2_reg=2.5).fit(x_train[t_train == 0], y_train[t_train == 0])
    cal_logits = clf.predict_logit(x_cal[t_cal == 0])
    platt_a, platt_b = fit_platt_calibrator(cal_logits, y_cal[t_cal == 0])

    hold_raw = clf.predict_proba(x_hold)
    hold_logits = clf.predict_logit(x_hold)
    hold_cal = _sigmoid(platt_a * hold_logits + platt_b)

    # 2) T-Learner en NumPy puro sobre cohortes históricas aleatorizadas (n=360) para estimar uplift tau_hat(x).
    x_hist = _feature_matrix(hist_rows)
    y_hist = np.array([r.dropped_out for r in hist_rows], dtype=np.float64)
    t_hist = np.array([r.treated_hist for r in hist_rows], dtype=np.float64)
    m_control = IRLSLogisticRegression(l2_reg=3.0).fit(x_hist[t_hist == 0], y_hist[t_hist == 0])
    m_treated = IRLSLogisticRegression(l2_reg=3.0).fit(x_hist[t_hist == 1], y_hist[t_hist == 1])
    tau_hat_hold = np.clip(
        m_control.predict_proba(x_hold) - m_treated.predict_proba(x_hold),
        0.0,
        1.0,
    )

    # Construir lista puntuada del cohorte holdout.
    scored: list[ScoredStudent] = []
    for row, p_raw, p_cal, tau_h in zip(hold_rows, hold_raw, hold_cal, tau_hat_hold):
        prof = profile_map[row.student_id]
        scored.append(
            ScoredStudent(
                student_id=row.student_id,
                modality=row.modality,
                prior_coding=bool(row.prior_coding_flag),
                archetype=row.archetype,
                live_attendance_rate=row.live_attendance_rate,
                async_engagement_rate=row.async_engagement_rate,
                combined_engagement_rate=row.combined_engagement_rate,
                lab_completion_rate=row.lab_completion_rate,
                avg_lab_delay_days=row.avg_lab_delay_days,
                login_trend_w3_vs_w1=row.login_trend_w3_vs_w1,
                quiz_avg_w1_w3=row.quiz_avg_w1_w3,
                quiz_slope_w1_w3=row.quiz_slope_w1_w3,
                zero_activity_w2_w3_flag=row.zero_activity_w2_w3_flag,
                w6_exam_score=row.w6_exam_score,
                dropped_out=row.dropped_out,
                p_drop_raw=round(float(p_raw), 4),
                p_drop_cal=round(float(p_cal), 4),
                tau_hat_w3=round(float(tau_h), 4),
                tau_true_w3=prof.true_rescue_lift_w3,
                tau_true_w6=prof.true_rescue_lift_w6,
                recommended_action="seguimiento_estandar",
            )
        )

    # Asignar acción recomendada para el presupuesto operativo (30 plazas).
    top_ids, _, _ = _select_flagged_ids(scored, "uplift_aware_hitl_triage", budget_slots)
    for s in scored:
        if s.zero_activity_w2_w3_flag == 1:
            s.recommended_action = "checkin_admin_3min"
        elif s.student_id in top_ids:
            s.recommended_action = "tutoria_w3_hitl"
        else:
            s.recommended_action = "seguimiento_estandar"

    # Métricas comparativas de señal de riesgo en Semana 3.
    naive_scores = np.array([1.0 - s.live_attendance_rate for s in scored], dtype=np.float64)
    n_pos = int(y_hold.sum())

    def _top25_capture(sc: np.ndarray) -> float:
        idx = np.argsort(-sc, kind="mergesort")[:budget_slots]
        return float(y_hold[idx].sum() / n_pos) if n_pos else 0.0

    model_metrics = [
        ModelMetrics(
            name="Regla asistencia (<65 %)",
            roc_auc=round(roc_auc_score(y_hold, naive_scores), 4),
            pr_auc=round(pr_auc_score(y_hold, naive_scores), 4),
            brier_score=round(brier_score(y_hold, naive_scores), 4),
            ece_5bin=round(ece_5bin(y_hold, naive_scores), 4),
            w3_capture_top25=round(_top25_capture(naive_scores), 4),
        ),
        ModelMetrics(
            name="IRLS L2 sin calibrar (S3)",
            roc_auc=round(roc_auc_score(y_hold, hold_raw), 4),
            pr_auc=round(pr_auc_score(y_hold, hold_raw), 4),
            brier_score=round(brier_score(y_hold, hold_raw), 4),
            ece_5bin=round(ece_5bin(y_hold, hold_raw), 4),
            w3_capture_top25=round(_top25_capture(hold_raw), 4),
        ),
        ModelMetrics(
            name="IRLS L2 + Platt (S3)",
            roc_auc=round(roc_auc_score(y_hold, hold_cal), 4),
            pr_auc=round(pr_auc_score(y_hold, hold_cal), 4),
            brier_score=round(brier_score(y_hold, hold_cal), 4),
            ece_5bin=round(ece_5bin(y_hold, hold_cal), 4),
            w3_capture_top25=round(_top25_capture(hold_cal), 4),
        ),
    ]

    policy_names: list[PolicyName] = [
        "reactive_w6_exam",
        "naive_attendance_rule",
        "highest_risk_ml",
        "uplift_aware_hitl_triage",
    ]
    policies = [evaluate_policy(scored, p, budget_slots=budget_slots) for p in policy_names]

    budget_curve: list[BudgetCurvePoint] = []
    for b in range(0, 51, 5):
        out = {p: evaluate_policy(scored, p, budget_slots=b).rescued_expected_students for p in policy_names}
        budget_curve.append(
            BudgetCurvePoint(
                budget_slots=b,
                reactive_w6_exam=out["reactive_w6_exam"],
                naive_attendance_rule=out["naive_attendance_rule"],
                highest_risk_ml=out["highest_risk_ml"],
                uplift_aware_hitl_triage=out["uplift_aware_hitl_triage"],
            )
        )

    return scored, model_metrics, policies, budget_curve, round(platt_a, 4), round(platt_b, 4)


def audit_csv_rows(rows: list[dict[str, str]], max_fpr_gap: float = 0.10) -> dict[str, object]:
    """Audita un CSV externo de coordinación bajo el umbral de brecha FPR Anexo III."""
    by_mod: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        mod = row["modality"].strip()
        by_mod.setdefault(mod, []).append(row)

    summary = []
    fprs = []
    for mod in sorted(by_mod):
        subset = by_mod[mod]
        pos = [r for r in subset if int(r["actual_dropout"]) == 1]
        neg = [r for r in subset if int(r["actual_dropout"]) == 0]
        tp = sum(1 for r in pos if int(r["predicted_flag"]) == 1)
        fp = sum(1 for r in neg if int(r["predicted_flag"]) == 1)
        tpr = tp / len(pos) if pos else 0.0
        fpr = fp / len(neg) if neg else 0.0
        fprs.append(fpr)
        summary.append(
            {
                "modality": mod,
                "n": len(subset),
                "tpr": round(tpr, 4),
                "fpr": round(fpr, 4),
                "fp": fp,
                "tp": tp,
            }
        )

    gap = round(max(fprs) - min(fprs), 4) if len(fprs) >= 2 else 0.0
    return {
        "n_rows": len(rows),
        "modality_fpr_gap": gap,
        "threshold": max_fpr_gap,
        "status": "PASS" if gap <= max_fpr_gap else "REVIEW_REQUIRED",
        "subgroups": summary,
    }
