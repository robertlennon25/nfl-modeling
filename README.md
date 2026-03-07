# NFL-UI-2025 Pipeline README

## Overview

This project builds an NFL prediction pipeline from raw play-by-play, roster, injury, depth chart, and snap count data into:

- normalized supporting datasets
- weekly player status tables
- actual starter approximations from snap counts
- team lineup features
- team-week play-by-play performance features
- rolling team performance features
- game-level matchup datasets
- baseline prediction models for:
  - home score / away score
  - margin
  - total
- win-probability models
- calibrated win-probability diagnostics
- saved model artifacts for reuse
- matchup simulation tools for historical and synthetic games

The guiding idea is:

1. build clean raw data layers
2. normalize and merge supporting player datasets
3. reconstruct actual historical lineups from snaps
4. aggregate player data into team-level lineup features
5. aggregate play-by-play into team-week performance features
6. create lagged rolling football features
7. join everything into one row per game
8. train predictive models
9. save reusable model artifacts
10. simulate historical and hypothetical matchups without retraining

---

## Project Structure

A simplified version of the project layout:

- `data/raw/`
  - `pbps/`
  - `depth_charts/`
  - `injuries/`
  - `rosters_weekly/`
  - `snap_counts/`
- `data/normalized/`
  - normalized versions of the non-PBP datasets
- `data/processed/`
  - `player_week_status/`
  - `actual_starters_from_snaps/`
  - `team_lineup_features/`
  - `team_week_pbp_features/`
  - `team_week_rolling_features/`
  - `matchup_dataset/`
- `scripts/`
  - data retrieval and preprocessing scripts
- `models/`
  - model training scripts
  - model evaluation / plotting scripts
  - simulation scripts
  - shared feature configuration
  - helper utilities
- `artifacts/`
  - saved trained models
  - saved scalers
  - metadata for simulation / inference

Important note:
- all `train_*.py` files were moved into `models/`
- preprocessing / ETL scripts remain in `scripts/`

Additional note:
- model artifacts are stored separately from code so that simulation can run without retraining
- helper code for saving artifacts was moved into `models/helpers/`

---

## Data Inputs

### Raw Play-by-Play
Stored in:

- `data/raw/pbps/play_by_play_2019.csv`
- `data/raw/pbps/play_by_play_2020.csv`
- ...
- `data/raw/pbps/play_by_play_2025.csv`

These are the core football event-level files.

### Raw Supporting Datasets
Fetched and stored as:

- CSV
- Parquet
- schema JSON

for each season and dataset category:

- depth charts
- injuries
- rosters weekly
- snap counts

These are used for lineup reconstruction and weekly player context.

---

## Full Pipeline Order

This is the order the pipeline was built and should generally be rerun.

### 1. Fetch supporting data
Script:
- `scripts/fetch_supporting_data.py`

Purpose:
- download / retrieve supporting NFL datasets for:
  - depth charts
  - injuries
  - rosters weekly
  - snap counts

Outputs:
- `data/raw/depth_charts/...`
- `data/raw/injuries/...`
- `data/raw/rosters_weekly/...`
- `data/raw/snap_counts/...`

Notes:
- each dataset/season was saved as:
  - `.csv`
  - `.parquet`
  - `_schema.json`

---

### 2. Normalize supporting data
Script:
- `scripts/normalize_supporting_data.py`

Purpose:
- standardize field names and create shared columns across:
  - depth charts
  - injuries
  - rosters weekly
  - snap counts

Standardized columns include things like:
- `season`
- `week`
- `team`
- `team_norm`
- `position`
- `position_norm`
- `player_name`
- `player_name_norm`

Outputs:
- `data/normalized/depth_charts/...`
- `data/normalized/injuries/...`
- `data/normalized/rosters_weekly/...`
- `data/normalized/snap_counts/...`

---

### 3. Build player week status
Script:
- `scripts/build_player_week_status.py`

Purpose:
- merge normalized:
  - depth charts
  - injuries
  - rosters weekly
  - snap counts

into one weekly player table.

This table is the broad weekly player availability / identity table.

Typical columns include:
- player identity
- team
- position
- position group
- depth rank
- injury / report / game status
- roster status
- snap count fields
- starter eligibility flags

Outputs:
- `data/processed/player_week_status/player_week_status_YYYY.parquet`
- `data/processed/player_week_status/player_week_status_YYYY.csv`

Important concept:
- this is not “actual starters”
- this is the canonical weekly player-status table

---

### 4. Build actual historical starters from snap counts
Script:
- `scripts/build_actual_starters_from_snap_counts.py`

Purpose:
- use normalized snap counts as the best available historical truth
- approximate actual starters / highest-usage players by team-week

This script:
- groups positions into broader buckets
- ranks players by the relevant snap percentage
- assigns slots such as:
  - QB1
  - RB1
  - WR1-3
  - TE1
  - OL1-5
  - DL1-4
  - LB1-3
  - DB1-4
  - K1
  - P1
  - LS1

Outputs:
- `data/processed/actual_starters_from_snaps/actual_starters_from_snaps_YYYY.parquet`
- `data/processed/actual_starters_from_snaps/actual_starters_from_snaps_YYYY.csv`
- `data/processed/actual_starters_from_snaps/actual_starters_from_snaps_pivot_YYYY.parquet`
- `data/processed/actual_starters_from_snaps/actual_starters_from_snaps_pivot_YYYY.csv`

Important concept:
- this is historical, not future-facing projection
- snap counts are treated as the source of truth for who actually played

---

### 5. Build team lineup features
Script:
- `scripts/build_team_lineup_features.py`

Purpose:
- aggregate actual starter information into one row per team-week

This creates team-level lineup features such as:
- number of starters found
- number of returning starters from prior week
- QB continuity
- starter counts by position group
- average snap percentages by position group
- sum snap percentages by position group

Outputs:
- `data/processed/team_lineup_features/team_lineup_features_YYYY.parquet`
- `data/processed/team_lineup_features/team_lineup_features_YYYY.csv`

Important note:
- Week 1 returning-starter counts are naturally 0 in this setup
- that is expected because there is no prior week in the same season

---

### 6. Build team-week PBP features
Script:
- `scripts/build_team_week_pbp_features.py`

Purpose:
- convert raw PBP into one row per team per game/week

This creates football performance features such as:
- points for
- points against
- margin
- off plays
- pass plays
- rush plays
- offensive EPA per play
- offensive success rate
- offensive yards per play
- offensive explosive rate
- offensive turnovers
- sacks allowed
- defensive EPA per play allowed
- defensive success rate allowed
- defensive yards per play allowed
- defensive explosive rate allowed
- takeaways
- sacks made

Later updates to this script also added support for:
- game date / `gameday`
- team-level game date propagation for rest calculations downstream

Outputs:
- `data/processed/team_week_pbp_features/team_week_pbp_features_YYYY.parquet`
- `data/processed/team_week_pbp_features/team_week_pbp_features_YYYY.csv`

This is the team performance backbone of the model.

---

### 7. Build team-week rolling features
Script:
- `scripts/build_team_week_rolling_features.py`

Purpose:
- create lagged rolling team performance features from team-week PBP data

Examples:
- lag-1 EPA
- last-3 offensive EPA
- last-5 offensive EPA
- last-3 defensive EPA
- last-5 defensive EPA
- last-3 points for
- last-3 points against

Important concept:
- all rolling features are lagged so current-week information does not leak into the model

Later updates to this script also added:
- rolling success rate features
- rolling explosive-rate features
- rolling pass-rate features
- rolling turnover-rate features
- rolling takeaway-rate features
- rolling sack-rate features
- rolling touchdown-rate features
- rest-day calculations
- bye/short-rest/long-rest flags
- composite strength fields such as:
  - `net_epa_last3`
  - `net_epa_last5`
  - `net_success_rate_last3`
  - `net_success_rate_last5`
  - `net_explosive_rate_last3`
  - `net_explosive_rate_last5`
- a first-pass single-number rolling team strength rating:
  - `team_strength_rating`

Outputs:
- `data/processed/team_week_rolling_features/team_week_rolling_features_YYYY.parquet`
- `data/processed/team_week_rolling_features/team_week_rolling_features_YYYY.csv`

Important note:
- Week 1 rolling features should be null / missing
- that is correct

---

### 8. Build game-level matchup dataset
Script:
- `scripts/build_matchup_dataset.py`

Purpose:
- join home team and away team features into one row per game

Inputs:
- team rolling features
- team lineup features

Outputs:
- `data/processed/matchup_dataset/matchup_dataset_YYYY.parquet`
- `data/processed/matchup_dataset/matchup_dataset_YYYY.csv`

Each row contains:
- game identifiers
- home team
- away team
- home and away rolling football features
- home and away lineup features
- diff features
- targets:
  - home score
  - away score
  - margin
  - total

Later updates to this script also added:
- `home_field_adv`
- rest-day / bye-week difference features
- diff features for the newer rolling football metrics
- home / away team strength rating features
- `diff_team_strength_rating`

This is the core modeling table.

---

## Model Training Scripts

These were placed in:

- `models/`

not in `scripts/`

### 9. Train score models
Script:
- `models/train_linear_model_scores.py`

Purpose:
- baseline linear regression for:
  - home score
  - away score

Notes:
- early versions had leakage issues because current-game columns were still present
- later versions moved toward stricter feature selection

This script was mainly useful for:
- validating the pipeline
- revealing leakage / scaling issues

---

### 10. Train margin and total models
Script:
- `models/train_margin_total_models.py`

Purpose:
- fit:
  - a linear regression model for margin
  - a linear regression model for total

Then recover:
- predicted home score
- predicted away score

using:
- home score = (total + margin) / 2
- away score = (total - margin) / 2

This is the cleaner football modeling structure.

Later updates to this file also added:
- conversion from predicted margin to win probability using a normal-CDF transform
- estimation and saving of `margin_std`
- estimation and saving of `total_std`
- artifact saving for future simulation / inference

---

### 11. Train logistic regression win model
Script:
- `models/train_logistic_win_model.py`

Purpose:
- fit a binary model for home-team win probability

Target:
- `home_win`

Outputs / metrics:
- accuracy
- log loss
- ROC AUC
- top feature drivers
- prediction preview

Later updates to this file also added:
- calibrated classifier support using `CalibratedClassifierCV`
- stricter feature configuration via shared config
- artifact saving for future simulation / inference

This is currently the main baseline win-probability model.

---

### 12. Train XGBoost models
Script:
- `models/train_xgboost_models.py`

Purpose:
- train XGBoost versions of:
  - win model
  - margin model
  - total model

This script is useful for:
- comparing tree-based models against linear/logistic baselines
- improving regression RMSE for:
  - margin
  - total
  - recovered home/away score

Observed behavior so far:
- XGBoost improved regression metrics
- logistic regression remained a stronger baseline for win probability in the current setup

---

### 13. Plot logistic regression calibration
Script:
- `models/plot_logreg_calibration.py`

Purpose:
- visualize calibration of logistic-regression home win probabilities

This script:
- loads the trained win model
- scores the held-out test period
- plots predicted probability vs observed win rate
- computes the Brier score

Use case:
- determine whether the logistic model is overconfident or underconfident
- compare raw probabilities vs future calibrated probabilities

---

### 14. Simulate historical and synthetic matchups
Script:
- `models/simulate_matchup.py`

Purpose:
- run matchup simulations using saved artifacts without retraining

Capabilities:
- historical mode:
  - look up a real game in `matchup_dataset`
- synthetic mode:
  - build a hypothetical game row from:
    - team rolling features
    - team lineup features
- output:
  - logistic home win probability
  - margin-derived home win probability
  - simulation-based home win probability
  - predicted margin
  - predicted total
  - predicted home score
  - predicted away score
  - example spread-cover probability
  - example over probability

Later updates to this file also added:
- CLI args for:
  - `--home`
  - `--away`
  - `--season`
  - `--week`
  - `--recency-rank`
  - `--spread-line`
  - `--total-line`
- default synthetic fallback behavior:
  - use the 4th most recent row
- if `--season` is provided without `--week`:
  - use the 4th most recent row from that season

This is the first reusable inference/simulation layer in the project.

---

## Shared Model Utilities and Config

### Feature config
File:
- `models/feature_config.py`

Purpose:
- centralize feature lists and season splits for all model scripts

This prevents:
- hardcoded duplicate feature lists inside model files
- drift between logistic / linear / XGBoost feature sets

Typical contents:
- train seasons
- test seasons
- logistic win feature list
- linear margin/total feature list
- XGBoost feature lists

---

### Artifact saving helper
File:
- `models/helpers/save_artifacts.py`

Purpose:
- save:
  - trained model
  - scaler
  - feature names
  - metadata

to reusable artifact bundles for later inference / simulation.

This helper supports the artifact directories under:
- `artifacts/logistic_win/`
- `artifacts/margin/`
- `artifacts/total/`

---

## Recommended Rebuild Order From Scratch

If recreating the project from scratch, run the scripts in this order.

### Step 1
Run:
- `scripts/fetch_supporting_data.py`

This populates the raw supporting datasets.

### Step 2
Run:
- `scripts/normalize_supporting_data.py`

This creates normalized versions of the supporting datasets.

### Step 3
Run:
- `scripts/build_player_week_status.py`

This builds the canonical weekly player table.

### Step 4
Run:
- `scripts/build_actual_starters_from_snap_counts.py`

This reconstructs historical actual starters / high-usage players from snap counts.

### Step 5
Run:
- `scripts/build_team_lineup_features.py`

This turns starter data into one row per team-week.

### Step 6
Make sure raw PBP files are present in:
- `data/raw/pbps/`

Then run:
- `scripts/build_team_week_pbp_features.py`

This builds team-week football performance features.

### Step 7
Run:
- `scripts/build_team_week_rolling_features.py`

This creates lagged rolling football features.

### Step 8
Run:
- `scripts/build_matchup_dataset.py`

This merges lineup and rolling performance features into one row per game.

### Step 9
Run one or more model scripts:
- `models/train_linear_model_scores.py`
- `models/train_margin_total_models.py`
- `models/train_logistic_win_model.py`
- `models/train_xgboost_models.py`

Recommended current baselines:
- `models/train_margin_total_models.py`
- `models/train_logistic_win_model.py`

### Step 10
Optional but recommended:
- run `models/plot_logreg_calibration.py`
- run `models/simulate_matchup.py`

---

## Minimal Fresh Start Checklist

If rebuilding the project from zero, this is the shortest practical checklist.

### 1. Environment
Create and activate a virtual environment.

### 2. Install dependencies
Install the Python packages needed for:
- Polars
- NumPy
- scikit-learn
- SciPy
- matplotlib
- joblib
- xgboost
- data retrieval packages used in the fetch script
- parquet support

### 3. Put raw files in place
Ensure:
- PBP CSVs exist in `data/raw/pbps/`
- supporting data can be fetched into `data/raw/...`

### 4. Run preprocessing scripts in order
Run the full ETL chain listed above.

### 5. Inspect outputs at each stage
Check:
- normalized supporting data
- player week status
- actual starters pivot
- team lineup features
- team PBP features
- rolling features
- matchup dataset

### 6. Run baseline models
Train margin / total models and win-probability model after matchup datasets are built.

### 7. Save artifacts
Ensure trained models and scalers are written to:
- `artifacts/`

### 8. Test simulation
Run:
- `models/simulate_matchup.py`

to verify that historical and synthetic inference works.

---

## What Each Layer Is For

### Supporting-data normalization layer
Purpose:
- create shared identifiers and common structure across depth charts, injuries, rosters, and snaps

### Player weekly status layer
Purpose:
- broad weekly player availability / identity table

### Actual starters layer
Purpose:
- historical reconstruction of who actually played meaningful snaps

### Team lineup feature layer
Purpose:
- convert player-level lineup info into model-ready team-week signals

### Team PBP layer
Purpose:
- game-by-game team football performance

### Rolling feature layer
Purpose:
- pregame football form and recent performance

### Matchup dataset layer
Purpose:
- one row per game with home/away features and targets

### Modeling layer
Purpose:
- baseline prediction models for margin / total / score / win probability

### Artifact layer
Purpose:
- reusable saved models, scalers, metadata, and feature lists for inference

### Simulation layer
Purpose:
- run matchup predictions on real or hypothetical games without retraining

---

## Current Modeling Philosophy

The project currently treats model inputs in two major categories.

### 1. Team performance features
Examples:
- offensive EPA
- defensive EPA
- points for / against
- rolling recent form
- success rate
- explosive rate
- turnover rate
- sack rate
- rest days
- team strength rating

### 2. Team lineup features
Examples:
- returning starters
- QB continuity
- starter snap percentages
- position-group continuity

This is the correct starting level of abstraction.

Raw player-level features are not yet being used directly in the matchup model.

Instead:
- player data is processed into team-level lineup features first

Additional note:
- the simulation layer now uses team-level snapshots as the first approximation for hypothetical games
- future player-level overrides will modify these team-level features before inference

---

## Future Extensions

Possible next upgrades:

### Better football features
Add more rolling features such as:
- success rate
- explosive rate
- turnover rate
- sack rate
- pass rate

### Better lineup features
Add:
- offensive line continuity
- WR room continuity
- defensive starter losses
- prior-season returning starter features

### Better models
Try:
- XGBoost
- Random Forest
- neural nets

### Better evaluation
Use:
- time-based train/test splits
- season holdouts
- score calibration
- against-the-line comparisons

### Player value system
Longer term, the player-processing layer can support:
- player value estimation
- replacement-level modeling
- injury-aware weekly lineup projection
- offseason roster-strength adjustment

### Simulation / UI layer
Later extensions now naturally include:
- historical replay mode
- synthetic matchup mode
- roster / injury overrides
- all-starters-healthy toggles
- player-add / player-remove what-if tools

---

## Naming Notes

A few naming distinctions matter:

### `player_week_status`
Broad weekly player-status table.
Not actual starters.

### `actual_starters_from_snaps`
Historical approximation of who actually played major snaps.
Best historical truth table for lineups.

### `team_lineup_features`
Team-week summary of lineup / continuity / starter structure.

### `team_week_pbp_features`
Raw team-week football performance.

### `team_week_rolling_features`
Lagged, recent-form football performance.

### `matchup_dataset`
Final one-row-per-game modeling table.

### `artifacts`
Saved trained models, scalers, and metadata for reuse.

### `simulate_matchup.py`
Inference layer that consumes artifacts and feature snapshots to produce predictions.

---

## Recommended Main Baseline

If only running one model script, use:

- `models/train_margin_total_models.py`

Why:
- margin and total are cleaner football targets
- home / away scores can be recovered from them
- this mirrors how betting markets think about games

For win probability, the current recommended baseline is:
- `models/train_logistic_win_model.py`

Why:
- it currently outperforms the first XGBoost win classifier on probability metrics in this project state

---

## Notes on Current Results

At the current stage of the project:

- logistic regression is the best baseline win-probability model
- XGBoost improved margin / total / recovered score regression metrics
- linear regression and logistic regression remain useful baselines for interpretability
- calibration plots are now part of the model-evaluation toolkit
- synthetic matchup simulation is functional and no longer requires a historical game row to exist

---

## Final Summary

The project pipeline is:

1. fetch supporting datasets
2. normalize supporting datasets
3. build player week status
4. reconstruct actual starters from snap counts
5. build team lineup features
6. build team-week PBP features
7. build lagged rolling features
8. build matchup dataset
9. train baseline and advanced models
10. save reusable artifacts
11. simulate historical and synthetic matchups

This gives a full path from raw NFL data to model-ready game-level prediction features, reusable trained models, and an early what-if simulation layer.

---

## Simple Plan for Including Players That Are Out (for continuation in a new chat)

The next major feature is to make the simulator aware of player-level availability and overrides.

### Goal
Allow simulations like:
- Bills vs Chiefs
- Khalil Shakir out
- all starters healthy
- add DJ Moore to Buffalo
- move a player from one team to another

### Recommended plan

#### Phase 1: Build a player-value table
Create a table that estimates a simple player importance score using things like:
- snap share
- starter slot
- position group
- returning-starter role
- years of experience
- historical usage

Output idea:
- `data/processed/player_value_estimates/...`

#### Phase 2: Build team position-group strength summaries
Aggregate player values into team buckets:
- QB strength
- RB strength
- WR strength
- TE strength
- OL strength
- DL strength
- LB strength
- DB strength

Output idea:
- `data/processed/team_position_group_strength/...`

#### Phase 3: Build expected lineups for simulation
Create a future-facing lineup table from:
- `player_week_status`
- injuries
- depth charts
- roster status

This is different from `actual_starters_from_snaps` because it should estimate who is expected to play, not who historically played.

Output idea:
- `data/processed/expected_lineups/...`

#### Phase 4: Create an override layer
Add a way to specify:
- players out
- players active
- players added from another team
- all starters healthy
- custom depth-chart changes

Possible interface:
- a JSON file
- CLI args
- later a UI form

#### Phase 5: Recompute team features after overrides
When a player is removed or added:
- update position-group strength
- update lineup continuity
- update starter counts
- update team-level lineup features used by the models

#### Phase 6: Plug overrides into `simulate_matchup.py`
Make the simulator accept:
- `--out-player`
- `--active-player`
- `--add-player`
- `--all-healthy`

Then:
1. load baseline team snapshots
2. apply player overrides
3. recompute team feature row
4. run prediction models
5. show baseline vs adjusted output

### Short practical next milestone
The best next milestone is:

1. create `player_value_estimates`
2. aggregate them into `team_position_group_strength`
3. update `simulate_matchup.py` to accept “player out” overrides

That will unlock the first real injury-aware what-if simulator.