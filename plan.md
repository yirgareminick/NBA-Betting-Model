# Session Prompt: Model Readiness, One Change per Session

Paste this whole file into a new session whenever you want the next change.
Each session first diagnoses the repo, then makes **exactly one** commit from
the list below, pushes it to `origin/main`, and stops. Sessions can be any
distance apart; the changes always land in the same order and the same size.

Progress is read from `git log origin/main`, not from checkboxes, so this file
never needs editing between sessions.

---

## Instructions for Claude

You are continuing an incremental plan in the NBA Betting Model repository.
Follow the four phases in order. Don't skip phase 1, even if you think you
know the state.

### Phase 1 — Diagnose (read-only, change nothing)

Run these and record the results:

1. **Worktree:** `git status --short` and `git stash list`. List every
   modified or untracked file. Anything not belonging to the next commit's
   file list is *unrelated work*: never stage, revert, or overwrite it,
   especially `models/*_metadata.yml`.
2. **Sync:** `git fetch origin main`, then compare `HEAD` with `origin/main`
   (`git log --oneline origin/main -15` and `git status -sb`). Note any local
   commits not on `origin/main`, and any new remote commits.
3. **Progress:** for each commit message in the table below, check whether it
   appears in `git log origin/main --format=%s`. The **next commit** is the
   first message that's missing.
4. **Earlier commits still hold:** for every completed commit, spot-check its
   "Present when" markers below (a quick `grep`). Report any marker that's
   missing; someone may have reverted it.
5. **Partial work:** check whether the worktree already contains edits to
   the next commit's files, for example from an interrupted session. Diff them
   against that commit's spec.
6. **Baseline tests:** before editing, run the full test suite and the CI check
   (commands below). Record pre-existing failures so you don't confuse them with
   your own.
7. **Access:** confirm you can push (`git push --dry-run origin HEAD:main`).

Then print a short **status report**:

```
Next commit:        N — <message>
Completed:          1..N-1 (all markers present: yes/no)
Unpushed local:     <commits or "none">
Unrelated changes:  <files or "none">  (will be left untouched)
Partial work found: <files or "none">
Baseline tests:     <pass / list of failures>
Push access:        <ok / error>
Decision:           proceed | resume partial work | stop (reason)
```

### Phase 2 — Decide

- **Stop and ask me** (don't edit) if any of these are true:
  - a completed commit's markers are missing;
  - `origin/main` has new commits that touch the next commit's files;
  - baseline tests fail in files the next commit touches;
  - there's no push access;
  - all five commits are already done.
- **Resume** when partial work matches the next commit's spec: keep it and
  finish it, don't start over.
- **Proceed** otherwise. If there are local commits not on `origin/main`
  that are earlier plan commits, push those first. Pushing them is this
  session's change; then stop.

### Phase 3 — Implement only the next commit

- Make only the changes in that commit's spec, nothing from later commits.
- Tests must not need network access or the Kaggle data. Use synthetic
  fixtures and `tmp_path`.
- Never skip, weaken, or delete a test to get green.

### Phase 4 — Verify, commit, push, report

1. Run the commit's focused tests, then the full suite and the CI check:

```bash
poetry run pytest -q
```

```bash
poetry run python scripts/ci/check_model_metadata.py
```

2. If anything you introduced fails, fix it within scope. Otherwise stop and
   report without committing.
3. Stage only the files listed for that commit, by name (`git add <file>`;
   never `-A` or `.`). Don't stage anything under `models/` or this file.
4. Commit once with the exact lowercase message from the table, then run
   `git push origin HEAD:main`. On a network error, retry up to 4 times with
   backoff. On a rejection, fetch and merge, don't force-push.
5. Finish with:
   - the status report, updated;
   - what changed;
   - the test results;
   - the commit hash;
   - which commit comes next.

Then stop.

---

## Commit sequence

| # | Commit message | Present when (markers for phase 1, step 4) |
|---|---|---|
| 1 | `verify trained model artifact loads and predicts` | `is_fallback` in `src/predict/predict_games.py`; `tests/unit/test_model_artifact.py` exists |
| 2 | `add brier score log loss and calibration` | `test_brier` and `passes_probability_gate` in `src/models/train_model.py` |
| 3 | `cap daily stake and skip stale odds` | `max_daily_stake` in `configs/model.yml` and `src/stake/kelly_criterion.py` |
| 4 | `log recommendations and settle outcomes for roi` | `src/tracking/bet_log.py` exists, with `record_recommendations` |
| 5 | `surface failed pipeline steps distinctly` | `failed_steps` in `scripts/daily_betting_pipeline.py`; `tests/unit/test_daily_betting_pipeline.py` exists |

Do **1 → 2 → 3** before using any output for real betting decisions.

---

## Commit 1 — verify trained model artifact loads and predicts

**Why:** the saved "latest" model is a placeholder (metadata says
`model_type: dict`, 2 features, `test_accuracy: 0.5`). `NBAPredictor` silently
swaps in a `DummyClassifier`, so the notebook correctly suppresses
recommendations. Nothing proves training can produce a usable artifact.

**Change `src/models/train_model.py`:**
- After fitting, check the model before saving it. Raise `ValueError` if it
  lacks `predict_proba`, is a `DummyClassifier`, or its `classes_` aren't `[0, 1]`.
- In `save_model`, reload each written `.joblib` with `joblib.load` and
  confirm:
  - its SHA-256 matches the metadata;
  - `predict_proba` on a few training rows matches the in-memory model.
  Raise if not, and never write a "latest" file that failed the check.
- Record the estimator name in metadata (`model_name`, e.g.
  `random_forest`) alongside `model_type`, which stays the class name.

**Change `src/predict/predict_games.py`:**
- Add `self.is_fallback` (`False` by default). Set it to `True` everywhere
  `_build_fallback_model` is used: a bad artifact or a checksum mismatch.
- Log the fallback as an error instead of a warning, so it's visible.

**Change `notebooks/nba_betting_analysis.ipynb` (cell 13 only):**
- Gate on `getattr(predictor, 'is_fallback', False)` in addition to the
  existing `isinstance(..., DummyClassifier)` check.

**Tests (new `tests/unit/test_model_artifact.py`):**
- Build a synthetic features DataFrame (about 200 rows over 40+ dates, both rows
  per game), train with `NBAModelTrainer`, and save to `tmp_path`. Point
  `project_root`/`model_dir` at `tmp_path`.
- Load with `NBAPredictor(model_path=tmp_path / "nba_model_latest.joblib")`
  and assert:
  - `is_fallback` is `False`;
  - the model isn't a `DummyClassifier`;
  - `predict_proba` returns shape `(n, 2)`, values in `[0, 1]`, rows summing to 1;
  - `predict_games` returns `home_prob + away_prob == 1` per game.
- Tamper with the saved file's bytes and assert the predictor falls back with
  `is_fallback` set to `True`.
- If the artifact is missing, raise `FileNotFoundError`.
- Keep the existing fallback tests in `tests/unit/test_predictions.py` passing.

**Stage:** `src/models/train_model.py`, `src/predict/predict_games.py`,
`notebooks/nba_betting_analysis.ipynb`, `tests/unit/test_model_artifact.py`

**Focused tests:**

```bash
poetry run pytest tests/unit/test_model_artifact.py tests/unit/test_predictions.py -q
```

**Tell me after pushing:** `*.joblib` is gitignored, so I need to train a real
model locally with the Kaggle data in `data/`:

```bash
poetry run python -m src.features.build_features
```

```bash
poetry run python -m src.models.train_model --config configs/model.yml
```

---

## Commit 2 — add brier score log loss and calibration

**Why:** betting depends on probabilities being right, not just picking
winners. Accuracy alone can't show whether 60% really means 60%.

**Change `src/models/train_model.py`:**
- Keep the chronological split (the last 20% of dates is the out-of-time test
  set) and the date-grouped CV folds.
- Choose the model by CV **log loss** (`scoring='neg_log_loss'`) instead of
  accuracy.
- Add to `metrics` for the held-out test set:
  - `test_brier`, `test_log_loss`, and `test_accuracy` (kept);
  - `baseline_brier` and `baseline_log_loss` from always predicting the
    training base rate;
  - `cv_log_loss_mean` and `cv_log_loss_std`;
  - `test_start_date` and `test_end_date`;
  - `calibration`: 10-bin `sklearn.calibration.calibration_curve` output
    (mean predicted, observed rate, count per bin), as plain lists for YAML.
- Add `passes_probability_gate`, which is true only when the test Brier score
  and log loss both beat the baseline.

**Change `configs/model.yml`:** under `thresholds`, add
`require_probability_gate: true`.

**Change `notebooks/nba_betting_analysis.ipynb`:**
- Add a cell before the recommendations cell that plots the calibration curve
  from the latest metadata with matplotlib, which the notebook already imports:
  predicted vs. observed, a diagonal reference line, and bin counts. Print Brier
  score and log loss against the baseline.
- In the recommendations cell, block recommendations when
  `require_probability_gate` is on and `passes_probability_gate` isn't `True`.

**Tests (`tests/unit/test_model_artifact.py`):**
- On the synthetic fixture, the new metrics exist, are finite, and Brier is
  in `[0, 1]`.
- Calibration bins have matching lengths and counts sum to `n_test_samples`.
- On a fixture with a learnable signal, the gate passes. On pure noise (shuffled
  target), it fails.
- The test dates come after the train dates.

**Stage:** `src/models/train_model.py`, `configs/model.yml`,
`notebooks/nba_betting_analysis.ipynb`, `tests/unit/test_model_artifact.py`

**Focused tests:**

```bash
poetry run pytest tests/unit/test_model_artifact.py -q
```

---

## Commit 3 — cap daily stake and skip stale odds

**Why:**
- With `max_bet_size: 0.1` and no daily limit, ten qualifying games could stake
  100% of the bankroll.
- Missing odds are only skipped indirectly, because the edge comes out empty.
  `calculate_kelly_fraction` itself accepts `NaN` odds (`NaN <= 1` is false),
  so any row with a valid edge but missing odds would get a `NaN` stake.
- Nothing checks how old the odds are.

**Change `configs/model.yml`:** under `betting`, add:
- `max_daily_stake: 0.25` (a fraction of the bankroll);
- `max_odds_age_minutes: 30`.

**Change `src/stake/kelly_criterion.py`:**
- `calculate_kelly_fraction`: return `0.0` for non-finite `p_win` or `odds`.
- `calculate_bet_sizes`:
  - A row is eligible only if its probability, odds and edge are finite, its odds
    are above 1, and its edge is at least `min_edge`.
  - Stale odds: when the frame has an `odds_timestamp` column, rows older than
    `max_odds_age_minutes` (or with no timestamp) aren't eligible. When the
    column is missing entirely, mark *all* rows ineligible and log a warning. No
    timestamp means unverified odds.
  - Add an `exclusion_reason` column (`missing_odds`, `stale_odds`,
    `below_min_edge`, etc.) so skipped games can be explained.
  - After sizing, if the total stake exceeds `max_daily_stake × bankroll`, scale
    all stakes down proportionally (keep the ranking) and recompute expected
    value. Record `daily_cap_applied` in the logs and on the frame.
  - Reject `bankroll <= 0` with `ValueError`.
- Pass an optional `now` argument (defaulting to the current UTC time) so tests
  are deterministic.

`src/ingest/live_data_fetcher.py` returns simulated odds with no timestamp.
Leave it that way, so simulated odds are never sized.

**Change `notebooks/nba_betting_analysis.ipynb` (recommendations cell):**
print how many games were excluded by reason, and whether the daily cap was
applied.

**Tests (`tests/unit/test_kelly_criterion.py`):**
- Ten qualifying bets: total stake is at most `0.25 × bankroll`, the stakes keep
  their order, and no stake is `NaN`.
- NaN, `None`, 0 and 1.0 odds are never recommended and get `missing_odds`.
- Odds 31 minutes old are excluded as `stale_odds`, and 5 minutes old are allowed.
- With no `odds_timestamp` column, nothing is recommended.
- A bankroll of zero or less raises.
- The existing Kelly tests still pass. If they lack timestamps, add fresh ones
  to their fixtures and keep their assertions.

**Stage:** `src/stake/kelly_criterion.py`, `configs/model.yml`,
`notebooks/nba_betting_analysis.ipynb`, `tests/unit/test_kelly_criterion.py`

**Focused tests:**

```bash
poetry run pytest tests/unit/test_kelly_criterion.py -q
```

---

## Commit 4 — log recommendations and settle outcomes for roi

**Why:** short-term win rate is noise. Only a full record of each pick, its
odds and its result shows whether the model adds value.

**New `src/tracking/bet_log.py`** (standard-library `sqlite3`, default path
`data/performance.db`; `*.db` is already gitignored):
- `record_recommendations(bets_df, model_metadata, db_path=None)` stores one
  row per recommended bet:
  - `game_id`, `game_date`, `team`;
  - `model_version` (the metadata `model_sha256` plus `created_at`);
  - `model_prob` and `odds_taken`;
  - `odds_timestamp`, `stake` and `expected_value`;
  - `recorded_at`.

  A unique key on `game_id`, `team` and `model_version` keeps reruns from adding
  duplicates.
- `settle_results(results_df, db_path=None)` fills in `won`, `profit` and
  `closing_odds` by `game_id`, and leaves unsettled bets untouched.
- `performance_report(db_path=None, period='M')` returns, for each period:
  - number of bets, total stake, profit and ROI;
  - mean closing-line value, `odds_taken / closing_odds - 1`;
  - Brier score;
  - a calibration table (predicted vs. actual win rate by probability bin).
- Add `src/tracking/__init__.py`.

**Change `scripts/daily_betting_pipeline.py`:** after betting, when not
`dry_run`, call `record_recommendations` with the predictor's metadata.
Record a tracking failure in the results instead of swallowing it.

**Tests (new `tests/unit/test_bet_log.py`, using `tmp_path` databases):**
- Recording twice doesn't duplicate rows.
- Settlement computes profit correctly for wins (`stake × (odds − 1)`) and
  losses (`−stake`).
- The report's ROI, CLV and Brier score match hand calculations on a small fixture.
- Unsettled bets are excluded from ROI.

**Stage:** `src/tracking/__init__.py`, `src/tracking/bet_log.py`,
`scripts/daily_betting_pipeline.py`, `tests/unit/test_bet_log.py`

**Focused tests:**

```bash
poetry run pytest tests/unit/test_bet_log.py tests/integration/test_pipeline.py -q
```

---

## Commit 5 — surface failed pipeline steps distinctly

**Why:** in `scripts/daily_betting_pipeline.py`, a prediction exception
returns `games_found: 0`. The run then reports `completed_no_games` and exits
0, so a crash looks like a quiet night. A betting or report failure still
ends `completed_successfully`.

**Change `scripts/daily_betting_pipeline.py`:**
- Track `failed_steps` (a list of `{step, error}`) in `pipeline_results`.
- When a prediction fails, set `status: 'failed'` and `failed_step: 'predictions'`,
  and don't treat it as no games.
  `completed_no_games` only applies when predictions succeeded and returned
  zero rows.
- When betting fails, set `status: 'failed'` and `failed_step: 'betting'`.
- When the report, tracking or a required retrain (no model) fails, set
  `status: 'completed_with_errors'` and list the step.
- Retrain failure when a model is required becomes `failed`.
- Log every failed step at ERROR with its name. The summary lists failed steps.
- Exit code: 0 only for `completed_successfully` or `completed_no_games`;
  non-zero for `failed` and `completed_with_errors`.

**Tests (new `tests/unit/test_daily_betting_pipeline.py`, mocking
`predict_daily_games`, `calculate_daily_bets`, `generate_daily_report`):**
- A prediction exception gives `failed` and `failed_step == 'predictions'`, never
  `completed_no_games`.
- Zero games with no error gives `completed_no_games`.
- A betting exception gives `failed` with `betting` listed.
- A report exception gives `completed_with_errors`.
- `main()` exits 1 for failures and 0 for success.
- `tests/integration/test_pipeline.py` still passes.

**Stage:** `scripts/daily_betting_pipeline.py`,
`tests/unit/test_daily_betting_pipeline.py`

**Focused tests:**

```bash
poetry run pytest tests/unit/test_daily_betting_pipeline.py tests/integration/test_pipeline.py -q
```

---

## Known issues outside this plan

Resolved since this plan was written; check they still hold:

- **Feature leakage:** fixed by "stop season features leaking future games".
  Season averages only use earlier games. Models trained before it overstate
  accuracy, so retrain before trusting Commit 2's numbers.
- **Live data:** odds come from The Odds API with quote timestamps; team stats
  come from completed game history ("build live team features from game
  history"); the pipeline adds last night's results and settles bets first
  ("add nightly results and settle bets"). Bets are skipped when stats are
  placeholders or older than `max_stats_age_days`.

## Done when

- All five commit messages appear in `git log origin/main`, and every marker is
  present.
- `poetry run pytest -q` and `scripts/ci/check_model_metadata.py` pass.
- A locally trained model loads without falling back, passes the probability
  gate, and its recommendations are capped, logged and settled.
