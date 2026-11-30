# FallWatch — Fall Detection and Mobility Decline Monitoring (Stage 2)

**Thematic Seminar (Digital Health — AI + IoT/Wearables)**  
**Team:** Arthur, Eduardo, and Leonardo  
**Status:** Stage 2 functional prototype (built on documented synthetic simulators)

> **Important disclosure:** All signals, patient cohorts, and evaluation numbers in this repository come from documented synthetic simulators (`src/fallwatch/sim/`). Metrics validate the end-to-end engineering and modeling methodology, not clinical performance on real older adults. FallWatch is a screening aid—it does **not** diagnose medical conditions and does **not** replace an emergency call button. See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for full transparency and limitations.

---

## 1. System Architecture

FallWatch monitors community-dwelling older adults across two complementary pipelines—real-time **fall detection** and longitudinal **mobility decline monitoring**—converging on a shared **HL7 FHIR R4** output layer for primary-care EHRs (UBS / RNDS):

```text
Wearable (Edge)               Smartphone / Hub (Fog)           Cloud + EHR (UBS / RNDS)
---------------------------   ------------------------------   ----------------------------
Tri-axial accel. (50 Hz)      Three-band decision rule:        SQLite store (minimized)
Trigger |a| >= 1.8 g     --->   P < 0.50: drop            ---> HMAC-SHA256 pseudonym
3 s window (1 s pre, 2 s post)  0.50-0.80: ask wearer (20 s)   HL7 FHIR R4 (validated):
14 features + Random Forest     P >= 0.80: immediate alert       - Condition (fall)
(raw signal stays on wrist)   Deduplication + offline queue      - Observation (mobility)
                              Local caregiver notification
                              Weekly aggregates -------------> Personal z-score detector
```

---

## 2. Setup and Quick Start

### Prerequisites
- Python 3.10+ (tested with `numpy>=1.24`, `scikit-learn>=1.3`, `streamlit>=1.35`, `fhir.resources>=8.0`).

### Installation
If you cloned the repository root, move into `FallWatch_Stage2/` first (skip this step if your repository files are already at the root):

```bash
cd FallWatch_Stage2
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optionally set a custom pseudonymization secret (defaults to a demo key if unset):

```bash
export FALLWATCH_KEY="your-health-unit-secret-key"
```

### Run the Application, Demo Scenarios, and Tests

```bash
# 1. End-to-end CLI demo: train model, run live fall scenario, run mobility cohort (~15 s)
python demo.py all

# 2. Offline resilience scenario: cut internet connectivity at the moment of the fall
python demo.py live --link-down

# 3. Full evaluation suite: writes outputs/fall_metrics.json, mobility_metrics.json, and report (~40 s)
python demo.py evaluate

# 4. Launch the interactive Streamlit dashboard (run `demo.py evaluate` once for the Evaluation tab)
streamlit run app/dashboard.py

# 5. Run the automated test suite (23 unit tests)
python -m pytest -q
```

Other CLI commands: `python demo.py train` (retrain and save the model) and `python demo.py cohort` (mobility pipeline only).

---

## 3. How the IoT / Wearable Pipeline Works

Because dedicated wearable hardware was unavailable, documented simulators (`sim/fall_data.py` and `sim/mobility_data.py`) generate continuous sensor streams and longitudinal behavioral series that run through the exact three-tier pipeline in `src/fallwatch/pipeline.py`:

1. **Edge Tier (`edge/stream.py`, `edge/features.py`, `edge/fall_model.py`):**
   - Processes a continuous 50 Hz tri-axial accelerometer stream $(a_x, a_y, a_z)$ and computes vector magnitude $\|a\| = \sqrt{a_x^2 + a_y^2 + a_z^2}$.
   - `find_peaks` monitors crossings above the $1.8\text{ g}$ impact trigger (`TRIGGER_G`), finds the local peak within `PEAK_SEARCH_S`, and applies a refractory period (`REFRACTORY_S`).
   - Cuts a $3\text{ s}$ window ($1\text{ s}$ pre-impact + $2\text{ s}$ post-impact) around the peak and runs timed feature extraction and inference (`timed_predict`), emitting an `EdgeEvent`.
   - Average compute time is **$9.34\text{ ms}$** (p95: $9.85\text{ ms}$). Raw sensor windows never leave the wearable.

2. **Fog Tier (`fog/gateway.py`):**
   - Applies a three-band policy to each `EdgeEvent`:
     - $P(\text{fall}) < 0.50$: `dropped` (logged as suppressed).
     - $0.50 \le P(\text{fall}) < 0.80$: asks the wearer for $20\text{ s}$ (`CANCEL_WINDOW_S`); cancelled if the wearer presses *"I am OK"*, otherwise alerts (`after_timeout`, latency $\approx 22\text{ s}$).
     - $P(\text{fall}) \ge 0.80$: `immediate` alert in **$2.21\text{ s}$** ($2.0\text{ s}$ post-impact wait + compute + $0.2\text{ s}$ simulated link, well under the $5\text{ s}$ target).
   - Suppresses secondary impacts within `ALERT_DEDUP_S` as `duplicate`.
   - **Offline resilience:** if the cloud link is down (`link_up=False`), local caregiver notification still fires immediately while the event is queued in `buffer` and flushed to the cloud via `restore_link()` once connectivity returns.

3. **Cloud Tier (`cloud/store.py`, `cloud/mobility.py`):**
   - Stores minimized fall metadata and weekly mobility aggregates (steps/day, sit-to-stand transitions/day, and hours out of home/day) in SQLite under the patient's pseudonym.
   - Evaluates weekly trajectories against each patient's personal baseline (`BASELINE_WEEKS`) to flag sustained decline.

---

## 4. How the AI / Data-Science Component Works

### Pipeline 1 — Edge Fall Classifier (`edge/fall_model.py`, `evaluation/fall_eval.py`)
- **Dataset:** 90 simulated subjects (45 robust, 32 pre-frail, 13 frail; nominal 50%/30%/20%), 14 falls and 140 daily-activity events per subject = **13,860 windows** (1,260 falls including 180 soft slumps; 12,600 ADLs including hard negatives such as *arm hit*, *plop sit*, *stairs down*, *stumble recover*, and *lie down*).
- **Model & Features:** Random Forest (300 trees, max depth 10) using **14 features**—9 Stage 1 features (`mean`, `std`, `min`, `max`, `range`, `rms`, `sma`, `max_jerk`, `energy`) plus 5 Stage 2 orientation/post-impact features (`tilt_change_deg` at 50.2% importance, `freefall_depth`, `post_stillness`, `post_energy`, `pre_activity`).
- **Evaluation Protocol:** 5-fold **subject-wise** cross-validation with 1,000-resample subject bootstrap (95% CIs). Sensitivity is end-to-end (including the 4.7% of falls missed by the $1.8\text{ g}$ trigger). Daily false alarms assume $42.6$ trigger-capable activities/day.

| Model | Sensitivity (95% CI) | Specificity (95% CI) | False Alarms / Patient-Day (95% CI) |
| :--- | :---: | :---: | :---: |
| Peak $\ge 2.5\text{ g}$ threshold only | 79.2% [75.2%, 82.7%] | 76.3% [75.7%, 77.0%] | 10.09 [9.80, 10.37] |
| Stage 1 features (9) | 80.2% [76.5%, 83.7%] | 97.7% [97.4%, 97.9%] | 1.00 [0.89, 1.10] |
| **Stage 2 features (14, final)** | **91.4% [89.1%, 93.5%]** | **99.4% [99.3%, 99.6%]** | **0.24 [0.19, 0.29]** |

- **Fairness Audit by Frailty Group:** Robust **97.3%** (0.24 FA/day), Pre-frail **88.2%** (0.19 FA/day), **Frail 79.1%** (0.37 FA/day). Hard falls reach **99.0%** sensitivity, while soft slumps reach **46.1%**—identifying an equal-opportunity gap documented in `docs/MODEL_CARD.md`.
- **Public Dataset Loader:** `data/sisfall_loader.py` is implemented and unit-tested against a synthetic SisFall-format file, ready to score real SisFall recordings once downloaded.

### Pipeline 2 — Mobility Decline Detector (`cloud/mobility.py`, `evaluation/mobility_eval.py`)
- **Cohort:** 200 simulated patients (62 true decliners; 138 non-decliners across stable, transient dip, and slow drift).
- **Methods:** Personal composite z-score rule (default: $z < -1.5$ for 2 consecutive weeks, with a baseline std floor) compared against a supervised Gradient Boosting model.

| Method | Sensitivity | Specificity (excl. slow drift) | Specificity (all non-decliners) | Median Lead Time |
| :--- | :---: | :---: | :---: | :---: |
| **Personal z-score ($z < -1.5$, 2 wk)** | **91.9%** | **80.0%** *(target 85%)* | **67.4%** | **2.0 weeks** |
| Gradient Boosting (ML comparator) | 72.6% | 99.1% | 94.2% | 4.0 weeks |

- **Threshold Sweep (`outputs/mobility_metrics.json`):** Requiring 3 weeks at $z < -1.5$ achieves **83.9%** sensitivity and **97.3%** specificity (3.0-week lead time); $z < -2.0$ for 2 weeks yields **85.5%** sensitivity and **91.8%** specificity (3.0-week lead time).

---

## 5. Interoperability (HL7 FHIR R4) and Privacy / Ethics

### HL7 FHIR R4 (`fhir/export.py`, `fhir/validate.py`)
Both pipelines export structured resources validated programmatically with `fhir.resources` (`R4B`, R4-compatible for all resources used):
- **`Patient`**: pseudonymized identifier (`urn:fallwatch:pseudonym`) tagged `PSEUDED` (`v3-ObservationValue`).
- **`Device`**: wrist accelerometer metadata (`Device/wrist-wearable-01`).
- **`Condition`** (Pipeline 1): `clinicalStatus: active`, `verificationStatus: unconfirmed` (device detects, clinician diagnoses), dual-coded **SNOMED CT `217082002`** (*Accidental fall*) and **ICD-10 `W19`** (*Unspecified fall*), ISO 8601 UTC timestamps.
- **`Observation`** (Pipeline 2): `category: activity`, **LOINC `41950-7`** (*Number of steps in 24 hour Measured*), ISO 8601 `effectivePeriod`, **UCUM** units (`/d`, `{score}`, `h/d`), `interpretation: L`, and three components (composite z-score, transitions/day, hours out/day). Because no standard LOINC/SNOMED code exists for a personal-baseline mobility trend score, the z-score is explicitly carried as a free-text component.
- **`Bundle`**: `collection` bundles (Patient, Device, and the alert resources) are validated end-to-end via `validate_bundle`. Individual example resources are stored in `outputs/example_condition.json` and `outputs/example_observation.json`.

### Privacy, Regulatory Alignment, and Ethics (`privacy.py`)
- **Edge Data Minimization:** raw accelerometer waveforms remain on the wearable; `minimise_event` limits cloud payloads to timestamp, peak $g$, and probability.
- **HMAC-SHA256 Pseudonymization:** `pseudonymize` replaces patient IDs with irreversible tokens keyed by `FALLWATCH_KEY`, held exclusively by the UBS health unit.
- **Consent Control:** `ConsentRegistry` (`grant`, `revoke`, `has_consent`) gates the fall scenario (`run_fall_scenario`). It is not yet wired into the batch mobility cohort (`run_mobility_cohort`); see the limitations below.
- **Regulatory Scope:** Designed around **LGPD** (Law 13.709/2018): Arts. 7 and 11 (lawful basis and consent for sensitive health data) and Art. 20 (right to review of automated decisions; the `unconfirmed` Condition status keeps a clinician in charge of any diagnosis, and a full clinician review workflow is future work). Under **ANVISA RDC 657/2022**, a clinical deployment would require Software as a Medical Device (SaMD) evaluation, which this academic prototype has not undergone.

---

## 6. Dashboard Previews

The Streamlit application (`app/dashboard.py`) provides four interactive tabs: **Evaluation**, **Live fall scenario** (with offline link cut and *"I am OK"* simulation), **Mobility trends**, and **Privacy and FHIR**.

| Evaluation & Frailty Audit | Live Fall Scenario (Edge–Fog–Cloud) |
| :---: | :---: |
| ![Evaluation Tab](docs/dashboard_evaluation.png) | ![Live Fall Scenario Tab](docs/dashboard_live.png) |

| Longitudinal Mobility Trends |
| :---: |
| ![Mobility Trends Tab](docs/dashboard_mobility.png) |

---

## 7. Repository Structure and Team Ownership

```text
FallWatch_Stage2/
├── app/
│   └── dashboard.py                 # 4-tab Streamlit caregiver & clinician dashboard
├── data/
│   └── sisfall_loader.py            # Loader for real SisFall files (unit-tested)
├── docs/
│   ├── MODEL_CARD.md                # Model card, frailty audit, limitations & ethics
│   └── dashboard_*.png              # Dashboard screenshots
├── outputs/
│   ├── evaluation_report.txt        # Human-readable Stage 2 evaluation summary
│   ├── fall_metrics.json            # Full Pipeline 1 CV + bootstrap + sweep metrics
│   ├── mobility_metrics.json        # Full Pipeline 2 cohort + sweep metrics
│   ├── example_condition.json       # Validated FHIR R4 Condition sample
│   └── example_observation.json     # Validated FHIR R4 Observation sample
├── src/fallwatch/
│   ├── config.py                    # Shared constants and clinical/FHIR codes
│   ├── pipeline.py                  # End-to-end scenario and cohort orchestration
│   ├── privacy.py                   # HMAC-SHA256 pseudonymization, consent, minimization
│   ├── sim/                         # Documented fall & mobility simulators
│   ├── edge/                        # 50 Hz stream trigger, 14 features, RF model
│   ├── fog/                         # Gateway rules, deduplication, offline buffer
│   ├── cloud/                       # Personal z-score detector & SQLite store
│   ├── fhir/                        # FHIR R4 builders & fhir.resources validator
│   └── evaluation/                  # Subject-wise CV, bootstrap, and cohort scripts
├── tests/                           # 23 pytest unit tests across 5 test modules
├── demo.py                          # CLI entry point (train | live | cohort | evaluate | all)
└── requirements.txt                 # Python dependencies
```

| Owner | Responsibility | Key Files |
| :--- | :--- | :--- |
| **Arthur** | Edge, fog, and fall simulator | `sim/fall_data.py`, `edge/features.py`, `edge/fall_model.py`, `edge/stream.py`, `fog/gateway.py` |
| **Eduardo** | Cloud, mobility, and HL7 FHIR R4 | `cloud/mobility.py`, `cloud/store.py`, `sim/mobility_data.py`, `fhir/export.py`, `fhir/validate.py` |
| **Leonardo** | Dashboard, privacy, evaluation, model card | `app/dashboard.py`, `privacy.py`, `evaluation/*.py`, `docs/MODEL_CARD.md` |
| **Shared** | Constants, orchestration, CLI, and tests | `config.py`, `pipeline.py`, `demo.py`, `tests/` |

---

## 8. What Changed Since Stage 1 & Known Limitations

### Major Stage 2 Upgrades
- Added hard negatives, frailty groups, and soft slumps to eliminate trivial ~1.00 synthetic accuracy.
- Introduced a trigger-gated classifier accounting for trigger misses and reporting false alarms per patient-day.
- Added orientation-change and post-impact features (raising sensitivity from 80.2% to 91.4%).
- Added a baseline std floor in Pipeline 2 (fixing Stage 1 artifacts like $z = -8.9$ on normal weeks).
- Replaced invalid FHIR dates (`"day-84"`) with ISO 8601, added LOINC/UCUM coding, and validated with `fhir.resources`.
- Added frailty fairness auditing, privacy controls, 23 unit tests, and `docs/MODEL_CARD.md`.

### Honest Limitations
- **Synthetic data only:** high metrics reflect simulator assumptions, not real elderly falls (real-world benchmark: Bagala et al., 2012 — 57% mean / 82.8% best sensitivity).
- **Weak spots reported, not tuned away:** soft slumps (46.1%), frail group sensitivity (79.1%), and default mobility z-score specificity (80.0% excl. slow drift; 82.1% on slow drift).
- **Single sensor & prototype scope:** wrist accelerometer only (no gyroscope/barometer); `sisfall_loader.py` not yet executed on real SisFall files; no clinical validation or ANVISA assessment.
- **Consent and review gaps:** `ConsentRegistry` guards the fall scenario but not yet the mobility cohort run, and `Observation.status` is emitted as `final` rather than `preliminary` pending clinician review.
