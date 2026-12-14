# SHM-DT: sensor + image evidence -> ontology -> fusion

## Pipeline
1. `python shm/sensor_module.py [--model random_forest|extra_trees|gradient_boosting|svm_rbf]
   [--uq probability|ensemble|conformal] [--retrain]`  -> data/sensor_predictions.csv
2. `python shm/image_module.py [--detector blackhat_otsu|canny|adaptive]` -> data/image_assessments.csv
3. `python shm/shm_dt.py [--fusion weighted_mean|worst_case|dempster_shafer]
   [--from 2026-12-01 --to 2026-12-13] [--age-days 30]`
   reads the CSVs, loads the TTL (env SHM_TTL or data/shm-dt.ttl), infers, saves shm-dt_inferred.ttl
4. `streamlit run shm/app.py`  (UI with model/UQ/detector/fusion selectors)

Environment: `conda env create -f environment.yml` then `conda activate shm`
(or `pip install -r requirements.txt`).

## Options (professor extension: selectable methods)
- Sensor models: random_forest, extra_trees, gradient_boosting (HistGB), svm_rbf
- Sensor UQ methods:
  - probability: entropy + margin of the class posterior
  - ensemble: adds disagreement between ensemble members (epistemic)
  - conformal: split-conformal p-values (95% coverage target, prediction sets in CSV)
- Image damage estimators: blackhat_otsu, canny, adaptive (crack-pixel fraction -> 1-exp(-frac/0.03))
- Fusion methods (shm/fusion.py):
  - weighted_mean: reliability-weighted mean of ranks (default)
  - worst_case: worst usable source governs (conservative, ignores disagreement)
  - dempster_shafer: evidence combination on {Concerning, OK}; conflict mass K >= 0.4 -> conflict
- Decision rules (ordered, shared): low reliability -> collect evidence / manual review;
  reliable conflict -> manual review; concerning + high uncertainty -> request additional
  evidence; not concerning -> monitor; severe -> intervention planning; else targeted inspection.

## Ontology/KG additions (created automatically if missing)
hasUncertaintyScore, hasDamageScore, sourceType, HighUncertaintyEvidence,
hasModelName, hasUQMethod, hasDamageEstimationMethod, hasFusionMethod,
hasFusedRank, hasConflictMass, hasBeliefScore  (method provenance on every node)

## Data selection by time (timestamps + staleness)
- Both CSVs carry a `timestamp` column. Sensor: a real time column in the input
  (timestamp/time/datetime/date/t) is used when present; otherwise synthetic
  timestamps spaced by the window length, anchored so the last record ends at run
  time (set ACQ_START in sensor_module.py to pin a fixed start). Images: file
  modification time, or a third `timestamp` column in data/image_manifest.csv.
- Filtering: UI date-range picker in tab 3, or `--from/--to` (ISO) on the CLI.
  Records without timestamps are dropped when a window is set.
- Staleness: evidence older than `--age-days` (UI slider, default 30) cannot
  support decisions: it is excluded from the usable pool; if ALL evidence for a
  component is stale the reason becomes "all evidence stale". The graph marks
  aged reliability nodes with the inferred class StaleEvidence (hasEvidenceAgeDays).

## Notes
- Set the real sampling rate: FS in shm/sensor_module.py (default 200 Hz) or the UI field.
- data/image_manifest.csv (file,component) assigns images to components.
- Images are analysed with a transparent heuristic; swap damage_score() for a CNN later.
