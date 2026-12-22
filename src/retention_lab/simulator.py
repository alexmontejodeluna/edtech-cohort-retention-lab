"""Generador determinista de cohortes sintéticas (0 datos reales de alumnado)."""

from __future__ import annotations

import numpy as np

from .schemas import Archetype, CohortSplit, Modality, StudentProfile, WeeklyLMSEvent


def _sample_modality(rng: np.random.Generator) -> Modality:
    return str(
        rng.choice(
            ["presencial", "hibrido", "online_vespertino"],
            p=[0.40, 0.35, 0.25],
        )
    )  # type: ignore[return-value]


def _sample_archetype(rng: np.random.Generator, modality: Modality) -> Archetype:
    if modality == "online_vespertino":
        return str(
            rng.choice(
                [
                    "engaged",
                    "persuadable_mid_risk",
                    "already_withdrawn_high_risk",
                    "async_working_adult_trap",
                ],
                p=[0.35, 0.27, 0.10, 0.28],
            )
        )  # type: ignore[return-value]
    return str(
        rng.choice(
            [
                "engaged",
                "persuadable_mid_risk",
                "already_withdrawn_high_risk",
            ],
            p=[0.63, 0.27, 0.10],
        )
    )  # type: ignore[return-value]


def _archetype_params(
    rng: np.random.Generator, archetype: Archetype
) -> tuple[float, float, float]:
    """Devuelve (p_drop_untreated, rescue_lift_w3, rescue_lift_w6)."""
    if archetype == "engaged":
        return (
            float(rng.uniform(0.02, 0.08)),
            float(rng.uniform(0.00, 0.04)),
            float(rng.uniform(0.00, 0.02)),
        )
    if archetype == "async_working_adult_trap":
        return (
            float(rng.uniform(0.03, 0.09)),
            float(rng.uniform(0.01, 0.05)),
            float(rng.uniform(0.00, 0.03)),
        )
    if archetype == "persuadable_mid_risk":
        return (
            float(rng.uniform(0.56, 0.78)),
            float(rng.uniform(0.50, 0.68)),
            float(rng.uniform(0.14, 0.24)),
        )
    # already_withdrawn_high_risk
    return (
        float(rng.uniform(0.84, 0.96)),
        float(rng.uniform(0.06, 0.13)),
        float(rng.uniform(0.02, 0.05)),
    )


def _generate_student_weeks(
    rng: np.random.Generator,
    student_id: str,
    modality: Modality,
    archetype: Archetype,
    prior_coding: bool,
    dropped_out: int,
) -> tuple[list[WeeklyLMSEvent], float]:
    events: list[WeeklyLMSEvent] = []
    coding_bonus = 0.55 if prior_coding else -0.35
    w6_scores: list[float] = []

    for week in range(1, 11):
        decay = max(0.0, (week - 1) / 9.0)
        if archetype == "engaged":
            base_live = 0.88 if modality == "presencial" else (0.78 if modality == "hibrido" else 0.70)
            live = float(np.clip(rng.normal(base_live - 0.03 * decay, 0.08), 0.35, 1.0))
            async_v = float(np.clip(rng.normal(0.76, 0.10), 0.45, 1.0))
            logins = int(np.clip(round(rng.normal(6.8 - 0.4 * decay, 1.5)), 2, 14))
            submitted = int(rng.random() < 0.94)
            delay = float(np.clip(rng.exponential(0.45), 0.0, 2.5)) if submitted else 5.0
            quiz = float(np.clip(rng.normal(7.7 + coding_bonus, 0.85), 4.2, 10.0))

        elif archetype == "async_working_adult_trap":
            # Baja asistencia en directo por turnos laborales, pero seguimiento asíncrono excelente.
            live = float(np.clip(rng.normal(0.32, 0.09), 0.08, 0.52))
            async_v = float(np.clip(rng.normal(0.88, 0.07), 0.70, 1.0))
            logins = int(np.clip(round(rng.normal(6.2, 1.3)), 3, 12))
            submitted = int(rng.random() < 0.96)
            delay = float(np.clip(rng.exponential(0.55), 0.0, 2.2)) if submitted else 4.0
            quiz = float(np.clip(rng.normal(7.9 + coding_bonus, 0.8), 5.0, 10.0))

        elif archetype == "persuadable_mid_risk":
            # Señales tempranas moderadas en S2-S3: bajada gradual de entregas, retrasos y quiz.
            early_drop = 0.0 if week == 1 else (0.18 if week == 2 else 0.30)
            base_live = 0.74 if modality == "presencial" else (0.64 if modality == "hibrido" else 0.56)
            live = float(np.clip(rng.normal(base_live - early_drop - 0.08 * decay, 0.11), 0.15, 0.95))
            async_v = float(np.clip(rng.normal(0.62 - 0.24 * (week >= 2) - 0.10 * decay, 0.12), 0.10, 0.92))
            logins = int(np.clip(round(rng.normal(5.2 - 1.4 * (week >= 2) - 0.7 * decay, 1.4)), 1, 10))
            submit_p = 0.86 if week == 1 else (0.62 if week <= 3 else (0.38 if dropped_out else 0.72))
            submitted = int(rng.random() < submit_p)
            delay = float(np.clip(rng.normal(2.2 + 0.9 * (week >= 3), 0.9), 0.3, 6.0)) if submitted else 6.0
            quiz_mu = 6.9 + coding_bonus - 0.75 * (week - 1 if week <= 3 else 2.2)
            quiz = float(np.clip(rng.normal(quiz_mu, 0.95), 2.2, 9.2))

        else:
            # already_withdrawn_high_risk: desconexión brusca desde S2.
            if week == 1:
                live = float(np.clip(rng.normal(0.55, 0.14), 0.20, 0.88))
                async_v = float(np.clip(rng.normal(0.38, 0.14), 0.08, 0.70))
                logins = int(np.clip(round(rng.normal(2.8, 1.0)), 0, 6))
                submitted = int(rng.random() < 0.42)
                delay = float(np.clip(rng.normal(3.8, 1.1), 1.0, 6.5)) if submitted else 7.0
                quiz = float(np.clip(rng.normal(4.8 + coding_bonus * 0.5, 1.1), 1.0, 7.6))
            else:
                live = float(np.clip(rng.normal(0.03, 0.05), 0.0, 0.18))
                async_v = float(np.clip(rng.normal(0.03, 0.04), 0.0, 0.15))
                logins = int(rng.choice([0, 0, 0, 1], p=[0.78, 0.08, 0.07, 0.07]))
                submitted = 0
                delay = 7.0
                quiz = float(np.clip(rng.normal(2.0, 0.9), 0.0, 4.2))

        if week == 6:
            w6_scores.append(quiz)

        events.append(
            WeeklyLMSEvent(
                student_id=student_id,
                week=week,
                live_attendance=round(live, 3),
                async_video_ratio=round(async_v, 3),
                lms_logins=logins,
                labs_submitted=submitted,
                lab_delay_days=round(delay, 2),
                quiz_score=round(quiz, 2),
            )
        )

    w6_exam = w6_scores[0] if w6_scores else 5.0
    if archetype == "persuadable_mid_risk":
        w6_exam = float(np.clip(w6_exam - (1.4 if dropped_out else 0.2), 1.0, 8.8))
    elif archetype == "already_withdrawn_high_risk":
        w6_exam = float(np.clip(w6_exam, 0.0, 3.8))
    elif archetype in ("engaged", "async_working_adult_trap"):
        w6_exam = float(np.clip(w6_exam + 0.3, 4.5, 10.0))

    return events, round(w6_exam, 2)


def generate_cohorts(
    seed: int = 2026,
    n_train: int = 240,
    n_calibration: int = 120,
    n_holdout: int = 120,
) -> tuple[list[StudentProfile], list[WeeklyLMSEvent]]:
    """Genera 3 splits sintéticos (train, calibration, holdout) con 10 semanas por estudiante."""
    rng = np.random.default_rng(seed)
    students: list[StudentProfile] = []
    events: list[WeeklyLMSEvent] = []

    splits: list[tuple[CohortSplit, str, int]] = [
        ("train", "C2025-A", n_train),
        ("calibration", "C2025-B", n_calibration),
        ("holdout", "C2026-LIVE", n_holdout),
    ]

    counter = 1
    for split_name, cohort_id, count in splits:
        for _ in range(count):
            sid = f"ALU-{counter:04d}"
            counter += 1
            modality = _sample_modality(rng)
            prior_coding = bool(rng.random() < (0.58 if modality != "online_vespertino" else 0.45))
            archetype = _sample_archetype(rng, modality)
            p_drop, lift_w3, lift_w6 = _archetype_params(rng, archetype)

            # En cohortes históricas hubo un piloto aleatorio de tutoría (40%) sin sesgo de asignación.
            treated_hist = int(rng.random() < 0.40) if split_name != "holdout" else 0
            eff_p_drop = max(0.01, p_drop - (lift_w3 if treated_hist == 1 else 0.0))
            dropped_out = int(rng.random() < eff_p_drop)

            stu_events, w6_exam = _generate_student_weeks(
                rng, sid, modality, archetype, prior_coding, dropped_out
            )
            students.append(
                StudentProfile(
                    student_id=sid,
                    cohort_id=cohort_id,
                    split=split_name,
                    modality=modality,
                    prior_coding=prior_coding,
                    archetype=archetype,
                    true_drop_prob_untreated=round(p_drop, 4),
                    true_rescue_lift_w3=round(lift_w3, 4),
                    true_rescue_lift_w6=round(lift_w6, 4),
                    treated_hist=treated_hist,
                    dropped_out=dropped_out,
                    w6_exam_score=w6_exam,
                )
            )
            events.extend(stu_events)

    return students, events
