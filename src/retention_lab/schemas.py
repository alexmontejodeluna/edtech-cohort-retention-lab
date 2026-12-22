"""Esquemas Pydantic v2 para el laboratorio de alerta temprana y triaje de tutorías."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Modality = Literal["presencial", "hibrido", "online_vespertino"]
CohortSplit = Literal["train", "calibration", "holdout"]
Archetype = Literal[
    "engaged",
    "persuadable_mid_risk",
    "already_withdrawn_high_risk",
    "async_working_adult_trap",
]
PolicyName = Literal[
    "reactive_w6_exam",
    "naive_attendance_rule",
    "highest_risk_ml",
    "uplift_aware_hitl_triage",
]


class StudentProfile(BaseModel):
    student_id: str
    cohort_id: str
    split: CohortSplit
    modality: Modality
    prior_coding: bool
    archetype: Archetype
    true_drop_prob_untreated: float = Field(ge=0.0, le=1.0)
    true_rescue_lift_w3: float = Field(ge=0.0, le=1.0)
    true_rescue_lift_w6: float = Field(ge=0.0, le=1.0)
    treated_hist: int = Field(ge=0, le=1)
    dropped_out: int = Field(ge=0, le=1)
    w6_exam_score: float = Field(ge=0.0, le=10.0)


class WeeklyLMSEvent(BaseModel):
    student_id: str
    week: int = Field(ge=1, le=10)
    live_attendance: float = Field(ge=0.0, le=1.0)
    async_video_ratio: float = Field(ge=0.0, le=1.0)
    lms_logins: int = Field(ge=0)
    labs_submitted: int = Field(ge=0, le=1)
    lab_delay_days: float = Field(ge=0.0)
    quiz_score: float = Field(ge=0.0, le=10.0)


class Week3Features(BaseModel):
    student_id: str
    cohort_id: str
    split: CohortSplit
    modality: Modality
    prior_coding_flag: int = Field(ge=0, le=1)
    live_attendance_rate: float
    async_engagement_rate: float
    combined_engagement_rate: float
    lab_completion_rate: float
    avg_lab_delay_days: float
    login_trend_w3_vs_w1: float
    quiz_avg_w1_w3: float
    quiz_slope_w1_w3: float
    zero_activity_w2_w3_flag: int = Field(ge=0, le=1)
    w6_exam_score: float
    treated_hist: int = Field(ge=0, le=1)
    dropped_out: int = Field(ge=0, le=1)
    archetype: Archetype


class ScoredStudent(BaseModel):
    student_id: str
    modality: Modality
    prior_coding: bool
    archetype: Archetype
    live_attendance_rate: float
    async_engagement_rate: float
    combined_engagement_rate: float
    lab_completion_rate: float
    avg_lab_delay_days: float
    login_trend_w3_vs_w1: float
    quiz_avg_w1_w3: float
    quiz_slope_w1_w3: float
    zero_activity_w2_w3_flag: int
    w6_exam_score: float
    dropped_out: int
    p_drop_raw: float
    p_drop_cal: float
    tau_hat_w3: float
    tau_true_w3: float
    tau_true_w6: float
    recommended_action: Literal[
        "tutoria_w3_hitl", "checkin_admin_3min", "seguimiento_estandar"
    ]


class SubgroupFairnessRow(BaseModel):
    group_by: Literal["modality", "prior_coding"]
    group: str
    n: int
    n_pos: int
    n_neg: int
    flagged: int
    tp: int
    fp: int
    tpr: float
    fpr: float


class PolicyOutcome(BaseModel):
    policy: PolicyName
    label_es: str
    budget_slots: int
    slots_used: int
    faculty_hours: float
    human_in_the_loop: bool
    admin_checkins: int
    early_w3_capture_rate: float
    tp_dropouts_flagged: int
    fp_engaged_flagged: int
    rescued_expected_students: float
    rescued_persuadables: float
    unreachable_withdrawn_slots: int
    false_alarm_slots: int
    retained_tuition_eur: float
    faculty_cost_eur: float
    net_program_value_eur: float
    modality_fpr_gap: float
    prior_coding_fpr_gap: float
    annex_iii_fairness_pass: bool
    subgroup_rows: list[SubgroupFairnessRow]


class ModelMetrics(BaseModel):
    name: str
    roc_auc: float
    pr_auc: float
    brier_score: float
    ece_5bin: float
    w3_capture_top25: float


class BudgetCurvePoint(BaseModel):
    budget_slots: int
    reactive_w6_exam: float
    naive_attendance_rule: float
    highest_risk_ml: float
    uplift_aware_hitl_triage: float


class BenchmarkReport(BaseModel):
    seed: int
    n_train: int
    n_calibration: int
    n_holdout: int
    holdout_dropouts: int
    budget_slots: int
    faculty_minutes_per_slot: int
    illustrative_tuition_eur: float
    illustrative_slot_cost_eur: float
    cutoff_week: int
    platt_slope: float
    platt_intercept: float
    model_metrics: list[ModelMetrics]
    policies: list[PolicyOutcome]
    budget_curve: list[BudgetCurvePoint]
    caveat_es: str
