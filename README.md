# edtech-cohort-retention-lab

**Laboratorio docente y kit de coordinación académica de IA (8 h):** alerta temprana en Semana 3 con SQL sin fuga temporal, triaje de tutorías con presupuesto docente limitado (`24` plazas / `10 h`) y auditoría de equidad **Anexo III (Reglamento UE de IA)** sobre `480` expedientes **100 % sintéticos** (cero datos reales de alumnado).

- **Demo interactiva offline (GitHub Pages):** <https://alexmontejodeluna.github.io/edtech-cohort-retention-lab/>
- **Guía docente y rúbrica (8 h, ES):** [`docs/guia_docente_8h.md`](docs/guia_docente_8h.md)
- **Código y CLI reproducible:** `retention-lab run` y `retention-lab audit --csv <archivo.csv>`

![Resumen visual de alerta temprana, equidad Anexo III y triaje con presupuesto](assets/cohort_retention_overview.png)

## Problema que resuelve en una escuela de negocios o FP

Cuando un centro formativo tiene horas limitadas de tutoría (p. ej., **10 h / 24 sesiones de 25 min** para una cohorte de **120 alumnos**), tres errores clásicos arruinan el impacto:

1. **Llegar tarde (reacción en Semana 6):** cuando un estudiante suspende el parcial, la capacidad de rescate cae drásticamente.
2. **Usar reglas ciegas de asistencia en directo (`< 65 %`):** penalizan al alumnado trabajador de modalidad *online vespertino* que sigue el curso en asíncrono con notas altas.
3. **Priorizar únicamente el mayor riesgo (`p_drop`):** dos tercios de las tutorías se consumen intentando contactar a estudiantes ya desconectados desde Semana 2 (`zero_activity_w2_w3`), dejando sin ayuda a estudiantes recuperables.

## Resultados verificados (`seed = 2026`, 480 expedientes sintéticos)

Split estricto: `240` *train* (`C2025-A`) · `120` *calibración* (`C2025-B`) · `120` *holdout live* (`C2026-LIVE`, `40` abandonos simulados). Variables extraídas exclusivamente con CTEs SQL sobre semanas `1..3` (cero *lookahead* verificado por prueba de perturbación).

### 1. Calidad de la señal temprana en Semana 3 (`holdout n = 120`)

| Modelo / Regla | ROC-AUC | PR-AUC | Brier | ECE (5 bins) | Captura S3 (Top 24) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regla asistencia (`< 65 %`) | 0.890 | 0.798 | 0.140 | 0.180 | 42.5 % |
| IRLS L2 sin calibrar (NumPy puro, S3) | 0.968 | 0.933 | 0.070 | 0.090 | 57.5 % |
| **IRLS L2 + Platt (NumPy puro, S3)** | **0.968** | **0.933** | **0.068** | **0.076** | **57.5 %** |

*Nota:* El modelo omite deliberadamente `modality` y `live_attendance_rate` cruda, empleando `combined_engagement_rate = max(live, async)` para tratar de forma simétrica el seguimiento presencial y asíncrono.

### 2. Asignación con presupuesto docente acotado (`24 plazas = 10 h`)

| Política | Rescates esperados* | Check-in admin (3 min) | Plazas en irrecuperables | FP (`engaged` / `async_trap`) | Brecha `ΔFPR` modalidad | Puerta Anexo III (`Δ≤10 pp` + HITL) | Valor neto ilustrativo* |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Reactivo (parcial S6 `< 5,0`) | 1.74 | 0 | 15 | 2 | 3.7 pp | PASS | €2,298 |
| Regla ciega (asistencia `< 65 %`) | 1.98 | 0 | 16 | 7 (**7/10 trabajadores asíncronos**) | **25.9 pp** | **FAIL** | €2,729 |
| ML mayor riesgo (sin *uplift*) | 5.65 | 0 | **16** | 1 | 3.7 pp | FAIL (sin HITL) | €9,329 |
| **Triaje recuperable + HITL (S3)** | **10.01** | **16** | **0** | 7 (**0/10 trabajadores asíncronos**) | **11.0 pp** | **REVIEW_REQUIRED** | **€17,184** |

\* *Detalle honesto sobre `ΔFPR = 11.0 pp`:* en el *holdout*, **0/10** trabajadores asíncronos (`async_working_adult_trap`) y **0** estudiantes `engaged` fueron marcados por error por el triaje recuperable. Los 7 «falsos positivos» fueron *todos* casos `persuadable_mid_risk` (`p_drop = 0.57–0.79`) que no llegaron a abandonar estocásticamente (`presencial 2/27 = 7.4 %`, `hibrido 1/26 = 3.9 %`, `online_vespertino 4/27 = 14.8 %`). La puerta automática **no oculta** ese `11.0 pp > 10.0 pp`: devuelve `REVIEW_REQUIRED` para que coordinación revise manualmente una diferencia de 1 alumno en `n_neg = 27`.

*\* Cifras económicas ilustrativas: `€1,800` de matrícula retenida estimada por rescate menos `€35` por plaza de tutoría (25 min).*

### Limitaciones y transparencia metodológica
- **Datos 100 % sintéticos:** sin registros reales de estudiantes ni datos personales.
- **Piloto histórico aleatorio:** en el simulador, las cohortes históricas (`n = 360`) asignaron tutoría aleatoria al `40 %` (equivalente a un sorteo de lista de espera), permitiendo un T-Learner sin sesgo de confusión. En centros reales debe estimarse primero mediante piloto controlado o ajustando variables de confusión.
- **Curva de saturación:** con presupuestos amplios (`45–50` plazas para `120` alumnos), `ML mayor riesgo` alcanza ligeramente al triaje porque ya tiene plazas sobrantes para atender también a los `16` desconectados (`+1.4` rescates marginales).

## Ejecución rápida

```bash
python -m venv .venv
.venv\Scripts\activate      # En Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# Reproducir benchmark, CSV de cohorte, payload web y gráfico
retention-lab run

# Auditar equidad Anexo III en cualquier CSV externo
retention-lab audit --csv results/triage_queue_cohort.csv

# Pruebas automatizadas (incluye perturbación de cero fuga S4-S10)
pytest -v
```

## English summary

**edtech-cohort-retention-lab** is an 8-hour teaching lab and academic coordination toolkit built on **480 fully synthetic student records** (zero real student data). Using leak-free SQLite CTEs (`week <= 3`), pure-NumPy L2-regularized IRLS Logistic Regression with Platt calibration (`ROC-AUC 0.968`, `PR-AUC 0.933`, `ECE 0.076`), and a historical T-Learner uplift ranker, it compares four advising policies under a realistic **24-slot (10-hour) faculty budget**. Uplift-aware HITL triage raises expected rescues from `1.74` (reactive Week-6 exam) / `1.98` (blind attendance rule, which wrongly flags `7/10` working async learners and fails with `ΔFPR = 25.9 pp`) / `5.65` (highest-risk ML wasting `16/24` slots on already-withdrawn learners) to **`10.01`**, with **`0/10` false alarms on async working adults**. Because 1 stochastic surviving mid-risk learner yields `ΔFPR = 11.0 pp` on `n_neg = 27`, the Annex III gate honestly flags `REVIEW_REQUIRED` for human coordinator oversight.

**Licencia:** MIT · © 2026 Alejandro Montejo de Luna
