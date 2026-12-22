# Guía docente y de coordinación académica (8 horas)

**Módulo / Taller:** Alerta temprana de abandono en Semana 3, triaje de tutorías con presupuesto limitado y auditoría de equidad Anexo III (Reglamento UE de IA)  
**Autor:** Alejandro Montejo de Luna  
**Modalidad:** Presencial, híbrida u online (4 sesiones × 2 h) · Datos 100 % sintéticos (ningún expediente real de alumnado)  
**Demo interactiva de aula:** <https://alexmontejodeluna.github.io/edtech-cohort-retention-lab/>

---

## Objetivos de aprendizaje

Al completar las 8 horas, el alumnado (FP Superior en IA/Big Data, máster profesional o claustro en formación) sabrá:

1. **Diseñar extracciones SQL sin fuga temporal** usando CTEs con filtro estricto `week <= :cutoff_week` y verificar la ausencia de *lookahead* perturbando semanas futuras.
2. **Evaluar calibración probabilística y utilidad operativa**, diferenciando `ROC-AUC`, `PR-AUC`, `Brier` y `ECE` frente a un presupuesto real de plazas docentes (`24` tutorías de `25 min` = `10 h`).
3. **Separar riesgo de recuperabilidad (uplift):** comprender por qué priorizar únicamente `p(abandono)` malgasta tutorías en perfiles ya desconectados y cómo derivarlos a un *check-in* administrativo de 3 min.
4. **Auditar equidad por subgrupos (Anexo III, Reglamento UE de IA):** detectar sesgos estructurales (p. ej., penalización al alumnado trabajador en horario vespertino) y distinguir un sesgo real de la varianza muestral en cohortes pequeñas (`n ≈ 26–27` por modalidad).

---

## Secuencia temporal (4 sesiones × 2 h)

### Sesión 1 (2 h) — SQL causal sin fuga temporal
- **Mini-clase (30 min):** Por qué un `AVG(quiz_score)` sobre las 10 semanas destruye cualquier despliegue real en Semana 3.
- **Práctica guiada (60 min):** Inspeccionar `src/retention_lab/features_sql.py` y ejecutar `test_zero_future_leakage_perturbation` en `tests/test_retention_lab.py`.
- **Reto en parejas (30 min):** Proponer una variable adicional de Semana 1–3 que *no* genere fuga ni penalice a estudiantes que estudian el fin de semana.

### Sesión 2 (2 h) — Calibración vs ranking en Semana 3
- **Mini-clase (30 min):** `ROC-AUC` (`0,968`) frente a `PR-AUC` (`0,933`) y error de calibración `ECE` (`0,180` regla asistencia vs `0,090` ML sin calibrar vs `0,076` ML + Platt).
- **Laboratorio (60 min):** Ejecutar `retention-lab run` y comparar el corte `S3` frente al aviso reactivo tras el parcial de Semana 6 (`1,74` rescates vs `10,01` con triaje S3).
- **Puesta en común (30 min):** ¿Por qué `live_attendance_rate` sola marca `7/10` trabajadores asíncronos activos?

### Sesión 3 (2 h) — Triaje con presupuesto acotado (demo interactiva)
- **Simulación en aula (50 min):** Abrir la [demo offline](https://alexmontejodeluna.github.io/edtech-cohort-retention-lab/). Con presupuesto de `24` plazas:
  1. Activar *Regla asistencia < 65 %* → anotar `ΔFPR`, rescates y plazas perdidas.
  2. Activar *ML mayor riesgo* → observar que `16` de `24` plazas van a alumnos ya desconectados (`zero_activity_w2_w3`).
  3. Activar *Triaje recuperable + HITL* → mover el deslizador (`10–50` plazas) y comprobar cuándo la curva `ML mayor riesgo` alcanza o supera al triaje (`45–50` plazas).
- **Decisión de coordinación (40 min):** Elegir manualmente qué 3 alumnos derivar a *check-in* admin de 3 min y justificar la decisión con el botón de descarga CSV.
- **Debate (30 min):** ¿Cómo estimar efectos causales reales en un centro sin hacer ensayos aleatorios? (diseño escalonado *waitlist* o *regression discontinuity*).

### Sesión 4 (2 h) — Auditoría Anexo III y micro-defensa oral
- **Auditoría práctica (50 min):** Usar `retention-lab audit --csv <archivo.csv>` con `results/triage_queue_cohort.csv`. Interpretar por qué el gate devuelve `REVIEW_REQUIRED` cuando `ΔFPR = 11,0 pp > 10 pp` aunque el `100 %` de los falsos positivos asíncronos sean `0/10` trabajadores activos (varianza en `n_neg = 27`).
- **Micro-defensa oral (50 min, 3 min/equipo):** 3 preguntas obligatorias:
  1. *¿Qué prueba técnica garantiza que tu SQL de Semana 3 no mira el futuro?*
  2. *Si solo tienes 10 horas de profesorado, ¿por qué no atender primero a los 16 casos de riesgo más alto?*
  3. *¿Qué significa en la práctica el estado `REVIEW_REQUIRED` antes de enviar una sola alerta?*
- **Cierre (20 min):** Relleno de rúbrica y recomendaciones para pilotaje con datos reales anonimizados.

---

## Rúbrica de evaluación (12 puntos)

| Criterio | 0 — Insuficiente | 1 — Básico | 2 — Aceptable | 3 — Excelente |
| --- | --- | --- | --- | --- |
| **1. Integridad temporal (SQL)** | Usa datos futuros sin detectarlo. | Identifica fuga pero no la prueba. | Separa S1–S3 correctamente en SQL. | Demuestra invariancia ante perturbación de S4–S10. |
| **2. Lectura de métricas y calibración** | Confunde accuracy o AUC con impacto real. | Cita PR-AUC o Brier de forma aislada. | Explica ventaja de Platt (Brier `0,068`, ECE `0,076`). | Conecta probabilidad calibrada con coste/plazas docentes. |
| **3. Estrategia de presupuesto y HITL** | Aplica la lista automática sin revisar. | Nota las plazas desperdiciadas pero no propone alternativa. | Separa *check-in* admin (3 min) de tutoría docente (25 min). | Argumenta el punto de cruce de la curva de presupuesto (`45–50` plazas). |
| **4. Gobernanza Anexo III (UE IA)** | Asume que "no usar la columna modalidad" garantiza equidad. | Calcula `ΔFPR` pero ignora el tamaño muestral. | Detecta los `7/10` falsos positivos asíncronos de la regla ciega. | Distingue sesgo estructural de varianza muestral y exige supervisión humana. |

**Aprobado mínimo:** 7/12 puntos, sin 0 en *Integridad temporal* ni en *Gobernanza Anexo III*.

---

## Aviso de uso responsable

Todos los expedientes, eventos LMS y efectos contrafactuales de tutoría de este laboratorio son **100 % sintéticos** (`seed=2026`). Los sistemas de alerta temprana educativa entran en la categoría de **alto riesgo del Anexo III del Reglamento (UE) 2024/1689**: nunca deben automatizar decisiones sancionadoras ni evaluaciones sin supervisión humana cualificada, evaluación de impacto, transparencia y auditoría continua con datos reales anonimizados.
