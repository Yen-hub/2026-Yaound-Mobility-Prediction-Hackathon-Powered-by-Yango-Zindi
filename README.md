# 2026 Yaounde Mobility Prediction Hackathon Powered by Yango and Zindi

This repository contains the reproducible winning solution package for the Yaounde mobility prediction competition. The task is to predict trip duration for transport routes in Yaounde using route, time, location, distance, and weather data.

The submitted solution achieved a score of **6.045061283**.

## Solution Overview

The final solution is a three-model ensemble built around one main idea: ordinary trips and very long trips do not behave exactly the same. Most of the modeling work focuses on strong route, time, weather, and geography features. The final blend then adapts by trip distance and gives a little more influence to the speed-based model on the longest trips.

The three model ingredients are:

- An aggressive CatBoost duration model.
- A LightGBM duration model with target encoding.
- A LightGBM speed-space model converted back to duration.

The final submission file is `test.csv`.

## Repository Files

```text
.
├── README.md
├── requirements.txt
├── generate_submission_candidates.py
├── generate_v3_family_candidates.py
├── create_final_turbo_longtrip.py
├── Train.csv
├── test_input.csv
├── Yaounde_weather.csv
├── VariableDefinitions.csv
└── test.csv
```

`test_input.csv` is the original competition test set. It was renamed from `Test.csv` so that Windows can also create the final output file named `test.csv` in the same folder.

## EDA and Modeling Thinking

The exploratory work focused on where trip duration varies most:

- Distance is the strongest signal, especially `transporting_distance_fact_km`.
- Rush-hour and time-of-day patterns affect travel duration.
- Repeated routes, origins, destinations, and route categories carry useful historical behavior.
- Weather can interact with distance and rush-hour traffic.
- Long trips behave differently from the majority of trips, so the final ensemble treats the long-distance tail separately.

The solution therefore uses feature engineering for route structure, time patterns, detours, city geometry, and weather, then combines diverse models rather than relying on one global model.

## Step-by-Step Pipeline

### 1. Load the data

All scripts expect the data files to be in the same folder as the Python files:

- `Train.csv`
- `test_input.csv`
- `Yaounde_weather.csv`
- `VariableDefinitions.csv`

The target column is `Target`, and the final predictions are produced for each `trip_id` in `test_input.csv`.

### 2. Build the aggressive CatBoost candidate

Run:

```powershell
python generate_submission_candidates.py
```

This creates:

```text
candidate_aggressive_catboost.csv
```

This model uses `CatBoostRegressor` with seed `2026`.

Main feature groups:

- Trip time features: hour, day of week, weekend, rush hour, cyclic hour/day encodings.
- Route geometry features: haversine distance, bearing, latitude/longitude differences, Manhattan-style proxy distance.
- Distance and detour features: straight-line distance, factual transporting distance, distance ratios, detour-style signals.
- Route identity features: origin, destination, route, category pairs, and grid buckets.
- Weather features: precipitation, temperature, rain flags, and weather interactions.

This branch is called aggressive because it includes `transporting_distance_fact_km`, which helped on harder and longer trips.

### 3. Build the target-encoding LightGBM candidate

Run:

```powershell
python generate_v3_family_candidates.py
```

The first output from this script is:

```text
candidate_v3_target_encoding.csv
```

This model uses LightGBM with seed family `2025`.

What it adds:

- Rich time, route, weather, distance, and geometry features.
- Origin and destination clusters built with `KMeans`.
- Route-level and cluster-level statistics.
- Out-of-fold target encoding for recurring routes and categories.
- Fold averaging using cross-validation.

This model gives the ensemble a stable duration prediction based on repeated route behavior.

### 4. Build the speed-space LightGBM candidate

The same script also creates:

```text
candidate_v3_speed_fact.csv
```

This model also uses LightGBM with seed family `2025`, but it learns in speed space instead of directly predicting duration. The predictions are converted back to trip duration before blending.

This helped because long trips often behave more naturally as speed problems than as raw duration problems.

### 5. Blend the three candidates

Run:

```powershell
python create_final_turbo_longtrip.py
```

This reads:

- `candidate_aggressive_catboost.csv`
- `candidate_v3_target_encoding.csv`
- `candidate_v3_speed_fact.csv`

It then writes:

```text
test.csv
```

The base blend for most trips is:

```text
0.3000 * target_encoding + 0.4500 * speed + 0.2500 * aggressive_catboost
```

For trips in the top distance quartile, the blend shifts slightly toward the speed model:

```text
0.2875 * target_encoding + 0.4625 * speed + 0.2500 * aggressive_catboost
```

For the extreme long-trip tail, the script computes the 90th and 99th percentiles of `transporting_distance_fact_km`, creates a smooth ramp across that range, and adds up to:

```text
0.0150 * (speed - target_encoding)
```

This keeps the ordinary-trip predictions stable while pushing extra improvement into the longest trips, where the speed-space model was most useful.

## How to Run

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the full pipeline:

```powershell
python generate_submission_candidates.py
python generate_v3_family_candidates.py
python create_final_turbo_longtrip.py
```

Expected final output:

```text
test.csv
```

Full training can take some time because CatBoost and LightGBM are retrained from scratch.

## Reproducibility Notes

- CatBoost candidate seed: `2026`
- LightGBM v3 family seed: `2025`
- The final blend is deterministic once the three candidate CSV files are generated.
- All required input files are kept in the repo root because the scripts use same-folder paths.

## Final Submission

The included `test.csv` is the final submitted prediction file for this solution.
