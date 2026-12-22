"""Ingeniería de variables estrictamente causal en SQLite (cero fuga temporal)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .schemas import StudentProfile, Week3Features, WeeklyLMSEvent

SCHEMA_SQL = """
DROP TABLE IF EXISTS weekly_lms_events;
DROP TABLE IF EXISTS students;

CREATE TABLE students (
    student_id TEXT PRIMARY KEY,
    cohort_id TEXT NOT NULL,
    split TEXT NOT NULL,
    modality TEXT NOT NULL,
    prior_coding INTEGER NOT NULL,
    archetype TEXT NOT NULL,
    treated_hist INTEGER NOT NULL,
    dropped_out INTEGER NOT NULL,
    w6_exam_score REAL NOT NULL
);

CREATE TABLE weekly_lms_events (
    student_id TEXT NOT NULL,
    week INTEGER NOT NULL,
    live_attendance REAL NOT NULL,
    async_video_ratio REAL NOT NULL,
    lms_logins INTEGER NOT NULL,
    labs_submitted INTEGER NOT NULL,
    lab_delay_days REAL NOT NULL,
    quiz_score REAL NOT NULL,
    PRIMARY KEY (student_id, week),
    FOREIGN KEY (student_id) REFERENCES students(student_id)
);
"""

# Solo lee semanas <= :cutoff_week. Ninguna señal de semanas futuras entra en el modelo.
FEATURES_CTE_SQL = """
WITH windowed AS (
    SELECT
        e.student_id,
        e.week,
        e.live_attendance,
        e.async_video_ratio,
        e.lms_logins,
        e.labs_submitted,
        e.lab_delay_days,
        e.quiz_score
    FROM weekly_lms_events e
    WHERE e.week <= :cutoff_week
),
agg AS (
    SELECT
        student_id,
        AVG(live_attendance) AS live_attendance_rate,
        AVG(async_video_ratio) AS async_engagement_rate,
        AVG(CASE WHEN live_attendance >= async_video_ratio THEN live_attendance ELSE async_video_ratio END) AS combined_engagement_rate,
        AVG(CAST(labs_submitted AS REAL)) AS lab_completion_rate,
        AVG(lab_delay_days) AS avg_lab_delay_days,
        AVG(quiz_score) AS quiz_avg_w1_w3,
        SUM(CASE WHEN week = 1 THEN lms_logins ELSE 0 END) AS logins_w1,
        SUM(CASE WHEN week = :cutoff_week THEN lms_logins ELSE 0 END) AS logins_wc,
        SUM(CASE WHEN week = 1 THEN quiz_score ELSE 0 END) AS quiz_w1,
        SUM(CASE WHEN week = :cutoff_week THEN quiz_score ELSE 0 END) AS quiz_wc,
        SUM(CASE WHEN week IN (2, 3) AND week <= :cutoff_week THEN lms_logins ELSE 0 END) AS logins_w2_w3,
        SUM(CASE WHEN week IN (2, 3) AND week <= :cutoff_week THEN labs_submitted ELSE 0 END) AS labs_w2_w3,
        MAX(CASE WHEN week IN (2, 3) AND week <= :cutoff_week THEN live_attendance ELSE 0.0 END) AS max_live_w2_w3
    FROM windowed
    GROUP BY student_id
)
SELECT
    s.student_id,
    s.cohort_id,
    s.split,
    s.modality,
    s.prior_coding AS prior_coding_flag,
    ROUND(a.live_attendance_rate, 4) AS live_attendance_rate,
    ROUND(a.async_engagement_rate, 4) AS async_engagement_rate,
    ROUND(a.combined_engagement_rate, 4) AS combined_engagement_rate,
    ROUND(a.lab_completion_rate, 4) AS lab_completion_rate,
    ROUND(a.avg_lab_delay_days, 4) AS avg_lab_delay_days,
    ROUND(CAST(a.logins_wc - a.logins_w1 AS REAL), 4) AS login_trend_w3_vs_w1,
    ROUND(a.quiz_avg_w1_w3, 4) AS quiz_avg_w1_w3,
    ROUND(a.quiz_wc - a.quiz_w1, 4) AS quiz_slope_w1_w3,
    CASE
        WHEN a.labs_w2_w3 = 0 AND a.logins_w2_w3 <= 1 AND a.max_live_w2_w3 < 0.20 THEN 1
        ELSE 0
    END AS zero_activity_w2_w3_flag,
    s.w6_exam_score,
    s.treated_hist,
    s.dropped_out,
    s.archetype
FROM students s
JOIN agg a ON a.student_id = s.student_id
ORDER BY s.student_id;
"""


def build_sqlite_db(
    students: list[StudentProfile],
    events: list[WeeklyLMSEvent],
    db_path: Path | str = ":memory:",
) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    conn.executemany(
        """
        INSERT INTO students (
            student_id, cohort_id, split, modality, prior_coding,
            archetype, treated_hist, dropped_out, w6_exam_score
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                s.student_id,
                s.cohort_id,
                s.split,
                s.modality,
                int(s.prior_coding),
                s.archetype,
                s.treated_hist,
                s.dropped_out,
                s.w6_exam_score,
            )
            for s in students
        ],
    )
    conn.executemany(
        """
        INSERT INTO weekly_lms_events (
            student_id, week, live_attendance, async_video_ratio,
            lms_logins, labs_submitted, lab_delay_days, quiz_score
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                e.student_id,
                e.week,
                e.live_attendance,
                e.async_video_ratio,
                e.lms_logins,
                e.labs_submitted,
                e.lab_delay_days,
                e.quiz_score,
            )
            for e in events
        ],
    )
    conn.commit()
    return conn


def extract_causal_features(
    conn: sqlite3.Connection, cutoff_week: int = 3
) -> list[Week3Features]:
    rows = conn.execute(FEATURES_CTE_SQL, {"cutoff_week": cutoff_week}).fetchall()
    return [Week3Features(**dict(row)) for row in rows]
