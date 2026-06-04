from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT
SEED = 2026


@dataclass(frozen=True)
class CandidateConfig:
    name: str
    model_type: str
    include_fact_distance: bool
    notes: str


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def haversine_km(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    radius_km = 6371.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    )
    return 2 * radius_km * np.arcsin(np.sqrt(a))


def bearing_deg(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)
    dlon = lon2_rad - lon1_rad

    y = np.sin(dlon) * np.cos(lat2_rad)
    x = np.cos(lat1_rad) * np.sin(lat2_rad) - np.sin(lat1_rad) * np.cos(
        lat2_rad
    ) * np.cos(dlon)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(ROOT / "Train.csv")
    test = pd.read_csv(ROOT / "test_input.csv")
    weather = pd.read_csv(ROOT / "Yaounde_weather.csv")
    return train, test, weather


def attach_weather(df: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    merged = df.copy()
    merged["lcl_start_transporting_dttm"] = pd.to_datetime(
        merged["lcl_start_transporting_dttm"], errors="coerce"
    )
    merged["trip_hour"] = merged["lcl_start_transporting_dttm"].dt.floor("h")

    weather_frame = weather.copy()
    weather_frame["lcl_datetime"] = pd.to_datetime(
        weather_frame["lcl_datetime"], errors="coerce"
    )
    weather_frame["weather_hour"] = weather_frame["lcl_datetime"].dt.floor("h")
    weather_frame = weather_frame.drop_duplicates("weather_hour")

    merged = merged.merge(
        weather_frame[
            [
                "weather_hour",
                "precipitation_type",
                "prev_hour_precipitation_mm",
                "temperature_C",
            ]
        ],
        left_on="trip_hour",
        right_on="weather_hour",
        how="left",
    )

    merged["precipitation_type"] = merged["precipitation_type"].fillna("Unknown")
    merged["prev_hour_precipitation_mm"] = merged[
        "prev_hour_precipitation_mm"
    ].fillna(0.0)
    merged["temperature_C"] = merged["temperature_C"].fillna(
        weather_frame["temperature_C"].median()
    )
    return merged


def add_count_features(
    train_feat: pd.DataFrame, test_feat: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    for col in [
        "origin_name",
        "destination_name",
        "origin_category",
        "destination_category",
        "route",
        "origin_grid",
        "destination_grid",
    ]:
        counts = train_feat[col].value_counts(dropna=False).to_dict()
        train_feat[f"{col}_count"] = train_feat[col].map(counts).fillna(0).astype(float)
        test_feat[f"{col}_count"] = test_feat[col].map(counts).fillna(0).astype(float)
    return train_feat, test_feat


def build_features(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    weather: pd.DataFrame,
    *,
    include_fact_distance: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    train_feat = attach_weather(train_raw, weather)
    test_feat = attach_weather(test_raw, weather)

    for frame in (train_feat, test_feat):
        dt = frame["lcl_start_transporting_dttm"]
        fallback_dt = dt.dropna().min()
        dt_filled = dt.fillna(fallback_dt)

        frame["timestamp_missing"] = dt.isna().astype("int8")
        frame["hour"] = dt_filled.dt.hour.astype("int16")
        frame["dayofweek"] = dt_filled.dt.dayofweek.astype("int16")
        frame["day_of_month"] = dt_filled.dt.day.astype("int16")
        frame["week_of_month"] = (((dt_filled.dt.day - 1) // 7) + 1).astype("int16")
        frame["is_weekend"] = frame["dayofweek"].isin([5, 6]).astype("int8")
        frame["is_rush_hour"] = frame["hour"].isin([7, 8, 9, 16, 17, 18]).astype("int8")
        frame["is_evening"] = frame["hour"].isin([19, 20, 21]).astype("int8")
        frame["hour_sin"] = np.sin(2.0 * np.pi * frame["hour"] / 24.0)
        frame["hour_cos"] = np.cos(2.0 * np.pi * frame["hour"] / 24.0)
        frame["dow_sin"] = np.sin(2.0 * np.pi * frame["dayofweek"] / 7.0)
        frame["dow_cos"] = np.cos(2.0 * np.pi * frame["dayofweek"] / 7.0)
        frame["elapsed_days"] = (
            (dt_filled - dt_filled.min()).dt.total_seconds() / 86400.0
        )

        frame["lat_diff"] = frame["destination_lat"] - frame["origin_lat"]
        frame["lon_diff"] = frame["destination_lon"] - frame["origin_lon"]
        frame["haversine_km"] = haversine_km(
            frame["origin_lat"],
            frame["origin_lon"],
            frame["destination_lat"],
            frame["destination_lon"],
        )
        frame["bearing_deg"] = bearing_deg(
            frame["origin_lat"],
            frame["origin_lon"],
            frame["destination_lat"],
            frame["destination_lon"],
        )
        frame["manhattan_proxy_km"] = (
            haversine_km(
                frame["origin_lat"],
                frame["origin_lon"],
                frame["origin_lat"],
                frame["destination_lon"],
            )
            + haversine_km(
                frame["origin_lat"],
                frame["destination_lon"],
                frame["destination_lat"],
                frame["destination_lon"],
            )
        )
        frame["distance_ratio_haversine"] = frame["str_distance_km"] / np.maximum(
            frame["haversine_km"], 0.1
        )
        frame["origin_dest_same_category"] = (
            frame["origin_category"] == frame["destination_category"]
        ).astype("int8")
        frame["rain_flag"] = (frame["precipitation_type"] == "Rain").astype("int8")
        frame["heavy_rain_flag"] = (
            frame["prev_hour_precipitation_mm"] >= 2.0
        ).astype("int8")
        frame["temp_rain_interaction"] = (
            frame["temperature_C"] * frame["rain_flag"]
        )
        frame["precip_rush_interaction"] = (
            frame["prev_hour_precipitation_mm"] * frame["is_rush_hour"]
        )

        frame["route"] = frame["origin_name"].astype(str) + "__" + frame[
            "destination_name"
        ].astype(str)
        frame["route_category"] = frame["origin_category"].astype(str) + "__" + frame[
            "destination_category"
        ].astype(str)
        frame["hour_bucket"] = np.select(
            [
                frame["hour"].between(6, 9),
                frame["hour"].between(10, 15),
                frame["hour"].between(16, 19),
            ],
            ["morning_peak", "midday", "evening_peak"],
            default="night",
        )
        frame["origin_grid"] = (
            frame["origin_lat"].round(3).astype(str)
            + "_"
            + frame["origin_lon"].round(3).astype(str)
        )
        frame["destination_grid"] = (
            frame["destination_lat"].round(3).astype(str)
            + "_"
            + frame["destination_lon"].round(3).astype(str)
        )

        if include_fact_distance:
            frame["distance_gap_km"] = (
                frame["transporting_distance_fact_km"] - frame["str_distance_km"]
            )
            frame["route_efficiency_ratio"] = frame[
                "transporting_distance_fact_km"
            ] / np.maximum(frame["str_distance_km"], 0.1)

    train_feat, test_feat = add_count_features(train_feat, test_feat)

    y = train_feat["Target"].copy()
    sort_key = train_feat["lcl_start_transporting_dttm"].fillna(
        train_feat["lcl_start_transporting_dttm"].dropna().min()
    )

    drop_cols = {
        "trip_id",
        "Target",
        "lcl_start_transporting_dt",
        "lcl_start_transporting_dttm",
        "trip_hour",
        "weather_hour",
    }
    if not include_fact_distance:
        drop_cols.add("transporting_distance_fact_km")

    feature_cols = [col for col in train_feat.columns if col not in drop_cols]
    X_train = train_feat[feature_cols].copy()
    X_test = test_feat[feature_cols].copy()

    categorical_cols = [
        "origin_name",
        "destination_name",
        "origin_category",
        "destination_category",
        "precipitation_type",
        "route",
        "route_category",
        "hour_bucket",
        "origin_grid",
        "destination_grid",
    ]
    categorical_cols = [col for col in categorical_cols if col in X_train.columns]

    for col in categorical_cols:
        X_train[col] = X_train[col].astype(str).fillna("Unknown")
        X_test[col] = X_test[col].astype(str).fillna("Unknown")

    return X_train, X_test, y, sort_key, categorical_cols


def fit_catboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    sort_key: pd.Series,
    categorical_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, list[float], int]:
    ordered_index = sort_key.sort_values().index.to_numpy()
    target_log = np.log1p(y_train.to_numpy())
    oof_pred = np.zeros(len(X_train), dtype=float)
    best_iters: list[int] = []
    fold_scores: list[float] = []

    splitter = TimeSeriesSplit(n_splits=4)
    for fold_idx, (train_pos, valid_pos) in enumerate(splitter.split(ordered_index), start=1):
        train_idx = ordered_index[train_pos]
        valid_idx = ordered_index[valid_pos]

        model = CatBoostRegressor(
            loss_function="RMSE",
            eval_metric="RMSE",
            iterations=3000,
            learning_rate=0.03,
            depth=8,
            l2_leaf_reg=6.0,
            min_data_in_leaf=20,
            random_strength=0.5,
            bootstrap_type="Bernoulli",
            subsample=0.8,
            random_seed=SEED + fold_idx,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(
            X_train.loc[train_idx],
            target_log[train_idx],
            cat_features=categorical_cols,
            eval_set=(X_train.loc[valid_idx], target_log[valid_idx]),
            use_best_model=True,
        )
        best_iter = int(model.get_best_iteration())
        best_iters.append(best_iter if best_iter > 0 else 1000)

        fold_pred = np.expm1(model.predict(X_train.loc[valid_idx]))
        fold_pred = np.clip(fold_pred, 0.5, None)
        oof_pred[valid_idx] = fold_pred
        fold_scores.append(rmse(y_train.loc[valid_idx], fold_pred))

    final_iterations = max(int(np.mean(best_iters) * 1.1), 400)
    final_model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=final_iterations,
        learning_rate=0.03,
        depth=8,
        l2_leaf_reg=6.0,
        min_data_in_leaf=20,
        random_strength=0.5,
        bootstrap_type="Bernoulli",
        subsample=0.8,
        random_seed=SEED,
        allow_writing_files=False,
        verbose=False,
    )
    final_model.fit(X_train, target_log, cat_features=categorical_cols)
    test_pred = np.expm1(final_model.predict(X_test))
    test_pred = np.clip(test_pred, 0.5, None)
    return oof_pred, test_pred, fold_scores, final_iterations


def fit_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    sort_key: pd.Series,
    categorical_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, list[float], int]:
    train_frame = X_train.copy()
    test_frame = X_test.copy()
    for col in categorical_cols:
        train_frame[col] = train_frame[col].astype("category")
        test_frame[col] = test_frame[col].astype("category")

    ordered_index = sort_key.sort_values().index.to_numpy()
    target_log = np.log1p(y_train.to_numpy())
    oof_pred = np.zeros(len(train_frame), dtype=float)
    best_iters: list[int] = []
    fold_scores: list[float] = []

    splitter = TimeSeriesSplit(n_splits=4)
    for fold_idx, (train_pos, valid_pos) in enumerate(splitter.split(ordered_index), start=1):
        train_idx = ordered_index[train_pos]
        valid_idx = ordered_index[valid_pos]

        model = LGBMRegressor(
            objective="regression",
            n_estimators=4000,
            learning_rate=0.03,
            num_leaves=63,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=30,
            reg_lambda=2.0,
            random_state=SEED + fold_idx,
            bagging_seed=SEED + fold_idx,
            feature_fraction_seed=SEED + fold_idx,
            data_random_seed=SEED + fold_idx,
            deterministic=True,
            force_col_wise=True,
            n_jobs=-1,
        )
        model.fit(
            train_frame.loc[train_idx],
            target_log[train_idx],
            eval_set=[(train_frame.loc[valid_idx], target_log[valid_idx])],
            eval_metric="rmse",
            categorical_feature=categorical_cols,
            callbacks=[early_stopping(200, verbose=False), log_evaluation(0)],
        )
        best_iter = int(model.best_iteration_ or 800)
        best_iters.append(best_iter)

        fold_pred = np.expm1(model.predict(train_frame.loc[valid_idx]))
        fold_pred = np.clip(fold_pred, 0.5, None)
        oof_pred[valid_idx] = fold_pred
        fold_scores.append(rmse(y_train.loc[valid_idx], fold_pred))

    final_iterations = max(int(np.mean(best_iters) * 1.1), 300)
    final_model = LGBMRegressor(
        objective="regression",
        n_estimators=final_iterations,
        learning_rate=0.03,
        num_leaves=63,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=30,
        reg_lambda=2.0,
        random_state=SEED,
        bagging_seed=SEED,
        feature_fraction_seed=SEED,
        data_random_seed=SEED,
        deterministic=True,
        force_col_wise=True,
        n_jobs=-1,
    )
    final_model.fit(
        train_frame,
        target_log,
        categorical_feature=categorical_cols,
        callbacks=[log_evaluation(0)],
    )
    test_pred = np.expm1(final_model.predict(test_frame))
    test_pred = np.clip(test_pred, 0.5, None)
    return oof_pred, test_pred, fold_scores, final_iterations


def save_submission(name: str, trip_ids: pd.Series, preds: np.ndarray) -> Path:
    out_path = OUTPUT_DIR / f"{name}.csv"
    submission = pd.DataFrame({"trip_id": trip_ids, "Target": preds})
    submission.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    train_raw, test_raw, weather = load_data()

    configs = [
        CandidateConfig(
            name="candidate_aggressive_catboost",
            model_type="catboost",
            include_fact_distance=True,
            notes="CatBoost with the realized transport distance included; this is the only ingredient from this script used in the final ensemble.",
        ),
    ]

    for config in configs:
        X_train, X_test, y_train, sort_key, categorical_cols = build_features(
            train_raw,
            test_raw,
            weather,
            include_fact_distance=config.include_fact_distance,
        )

        if config.model_type == "catboost":
            oof_pred, test_pred, fold_scores, final_iterations = fit_catboost(
                X_train, y_train, X_test, sort_key, categorical_cols
            )
        elif config.model_type == "lightgbm":
            oof_pred, test_pred, fold_scores, final_iterations = fit_lightgbm(
                X_train, y_train, X_test, sort_key, categorical_cols
            )
        else:
            raise ValueError(f"Unsupported model type: {config.model_type}")

        overall_rmse = rmse(y_train.to_numpy(), oof_pred)
        submission_path = save_submission(config.name, test_raw["trip_id"], test_pred)

        print(
            json.dumps(
                {
                    "candidate": config.name,
                    "cv_rmse": overall_rmse,
                    "fold_rmse_mean": float(np.mean(fold_scores)),
                    "fold_rmse_std": float(np.std(fold_scores)),
                    "final_iterations": final_iterations,
                    "submission_path": str(submission_path),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
