# Brainova — Mental Drift Detection Pipeline

An end-to-end ML pipeline for detecting early mental-state drift from
passive mobile sensing data (built against the StudentLife dataset
schema), matching the four-phase design in the blueprint:

1. **Data Preprocessing** (`01_data_preprocessing.ipynb`) — parses raw, messy
   per-student JSON/CSV sensor logs (activity, dark/screen-off, phonelock,
   conversation, bluetooth, GPS, PHQ-9 / PSS EMA files) into one clean
   daily table per student, then a unified cohort table.
2. **Feature Engineering & Labels** (`02_feature_engineering.ipynb`) — computes
   rolling 14-day *personal-baseline* Z-scores per biomarker
   (`Z_t = (X_t − μ_rolling) / σ_rolling`), 7/14/30-day trend slopes,
   cross-signal convergence counts, missingness indicators with capped
   forward-fill, and forward-looking supervised labels
   (`elevated_risk_label`, `drift_score_reg`) from the sparse EMA
   observations.
3. **Modeling**:
   - `03_baseline_gbm.ipynb` — interpretable XGBoost/LightGBM baseline on
     flattened summary-statistic features, with feature importances.
   - `04_sequential_lstm.ipynb` — a GRU sequence model over `[T × F]` daily
     z-scored feature sequences, trained to recognize the *velocity* of
     drift rather than a single day's snapshot.
4. **Evaluation** (`05_evaluation_comparison.ipynb`) — PR-AUC as the primary metric
   (not accuracy, since elevated-risk days are the rare class), plus
   ROC-AUC, confusion matrices, and a precision-optimal operating point
   for calibrating an escalation trigger. All splits are **temporal**
   (`TimeSeriesSplit` / chronological cutoff) — never random — to avoid
   leaking future days into the past.

## Expected raw data layout

```
raw_data/
    sensing/
        activity/activity_u00.csv       # timestamp, activity_inference (0-3)
        dark/dark_u00.csv               # start, end (epoch seconds) — screen-off intervals
        conversation/conversation_u00.csv  # start_timestamp, end_timestamp
        bluetooth/bt_u00.csv            # time, MAC
        phonelock/phonelock_u00.csv
        gps/gps_u00.csv
    EMA/
        PHQ-9/PHQ-9_u00.json
        Stress/Stress_u00.json
```

CSV or JSON/JSON-lines are both accepted per channel (`_load_any` in
`data_preprocessing.py` tries both). If your dump's column names differ,
adjust the small rename maps near the top of each `aggregate_*` function.

## Running the pipeline

```bash
pip install -r requirements.txt
jupyter lab   # or jupyter notebook
```

Then run the notebooks **in order**, each writes the input the next one needs:

1. `01_data_preprocessing.ipynb` -> `processed_data/daily_unified.csv`
2. `02_feature_engineering.ipynb` -> `processed_data/daily_features.csv`, `tabular_windows.csv`
3. `03_baseline_gbm.ipynb` -> trains + evaluates the GBM baseline
4. `04_sequential_lstm.ipynb` -> trains + evaluates the GRU sequence model
   (requires a working PyTorch install)
5. `05_evaluation_comparison.ipynb` -> side-by-side PR-AUC comparison

Each notebook can also be run non-interactively:

```bash
jupyter nbconvert --to notebook --execute --inplace 01_data_preprocessing.ipynb
```

## Key design decisions

- **Personal, not population, baselines.** Every Z-score is computed
  against that individual's own trailing history — never against cohort
  averages — matching Brainova's "Mental Digital Twin" premise.
- **Trailing windows exclude the current day** (`shift(1)` before
  `.rolling()`), so a day's own value never contaminates the baseline it's
  being scored against.
- **Missing data is flagged, not silently imputed.** Short gaps (≤3 days)
  are forward-filled; longer gaps stay `NaN` plus get an explicit
  `<col>_missing` indicator column so the model can learn "sensor off" ≠
  "value is zero."
- **Labels are forward-looking**, built from the *next* EMA observation
  within a configurable horizon (default 14 days) — this is a genuine
  forecasting task, not same-day correlation.
- **All evaluation is temporal.** Train on early term weeks, test on
  later ones, both for the walk-forward CV inside training and for the
  final held-out test.

## Notes / things to adapt to your actual data dump

- Column names in the `aggregate_*` functions (notebook `01`) use StudentLife's typical
  schema but include fallbacks (`df.columns[0]`, etc.) — verify against
  your actual files rather than trusting the fallback blindly.
- `EMA_COLS` assumes precomputed `phq9_total` / `pss_total` columns, or
  falls back to summing columns named like `q1, q2, ...`; check your EMA
  file's actual item-column naming and adjust `load_ema_labels()`.
- `SEQ_LEN`, `ROLLING_BASELINE_WINDOW`, and the risk-label horizon/
  percentile are all tunable constants at the top of the relevant files.
