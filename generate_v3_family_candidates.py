from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT
SEED = 2025
N_FOLDS = 5


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def haversine(lat1, lon1, lat2, lon2):
    radius_km = 6371.0088
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * radius_km * np.arcsin(np.sqrt(a))


def bearing(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return np.degrees(np.arctan2(x, y))


def add_advanced_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dt = df["lcl_start_transporting_dttm"]

    df["day"] = dt.dt.day.astype("int16")
    df["hour"] = dt.dt.hour.astype("int16")
    df["minute"] = dt.dt.minute.astype("int16")
    df["dow"] = dt.dt.dayofweek.astype("int16")
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["minutes_of_day"] = df["hour"] * 60 + df["minute"]

    df["is_morning_rush"] = ((df["hour"] >= 6) & (df["hour"] <= 9)).astype("int8")
    df["is_evening_rush"] = ((df["hour"] >= 16) & (df["hour"] <= 19)).astype("int8")
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype("int8")
    df["is_midday"] = ((df["hour"] >= 11) & (df["hour"] <= 14)).astype("int8")
    df["is_late_night"] = ((df["hour"] >= 0) & (df["hour"] <= 3)).astype("int8")
    df["is_early_morning"] = ((df["hour"] >= 4) & (df["hour"] <= 6)).astype("int8")

    df["rush_intensity"] = 0
    df.loc[(df["hour"] >= 7) & (df["hour"] <= 8), "rush_intensity"] = 2
    df.loc[(df["hour"] >= 17) & (df["hour"] <= 18), "rush_intensity"] = 2
    df.loc[
        ((df["hour"] >= 6) & (df["hour"] < 7)) | ((df["hour"] > 8) & (df["hour"] <= 9)),
        "rush_intensity",
    ] = 1
    df.loc[
        ((df["hour"] >= 16) & (df["hour"] < 17)) | ((df["hour"] > 18) & (df["hour"] <= 19)),
        "rush_intensity",
    ] = 1

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["minofday_sin"] = np.sin(2 * np.pi * df["minutes_of_day"] / 1440)
    df["minofday_cos"] = np.cos(2 * np.pi * df["minutes_of_day"] / 1440)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["day_sin"] = np.sin(2 * np.pi * df["day"] / 30)
    df["day_cos"] = np.cos(2 * np.pi * df["day"] / 30)

    df["haversine_km"] = haversine(
        df["origin_lat"], df["origin_lon"], df["destination_lat"], df["destination_lon"]
    )
    df["bearing_deg"] = bearing(
        df["origin_lat"], df["origin_lon"], df["destination_lat"], df["destination_lon"]
    )
    df["bearing_sin"] = np.sin(np.radians(df["bearing_deg"]))
    df["bearing_cos"] = np.cos(np.radians(df["bearing_deg"]))

    df["detour_ratio"] = df["transporting_distance_fact_km"] / df["str_distance_km"].clip(lower=0.01)
    df["fact_minus_str"] = df["transporting_distance_fact_km"] - df["str_distance_km"]
    df["log_str_distance"] = np.log1p(df["str_distance_km"])
    df["log_fact_distance"] = np.log1p(df["transporting_distance_fact_km"])
    df["sqrt_str_distance"] = np.sqrt(df["str_distance_km"])
    df["sqrt_fact_distance"] = np.sqrt(df["transporting_distance_fact_km"])

    df["distance_efficiency"] = df["str_distance_km"] / df["transporting_distance_fact_km"].clip(lower=0.01)
    df["detour_km"] = df["transporting_distance_fact_km"] - df["str_distance_km"]
    df["detour_pct"] = df["detour_km"] / df["str_distance_km"].clip(lower=0.01) * 100

    df["lat_diff"] = df["destination_lat"] - df["origin_lat"]
    df["lon_diff"] = df["destination_lon"] - df["origin_lon"]
    df["abs_lat_diff"] = df["lat_diff"].abs()
    df["abs_lon_diff"] = df["lon_diff"].abs()
    df["manhattan"] = df["abs_lat_diff"] + df["abs_lon_diff"]
    df["center_lat"] = (df["origin_lat"] + df["destination_lat"]) / 2
    df["center_lon"] = (df["origin_lon"] + df["destination_lon"]) / 2

    yaounde_lat, yaounde_lon = 3.8480, 11.5021
    df["origin_to_center"] = haversine(df["origin_lat"], df["origin_lon"], yaounde_lat, yaounde_lon)
    df["dest_to_center"] = haversine(df["destination_lat"], df["destination_lon"], yaounde_lat, yaounde_lon)
    df["trip_center_to_city"] = haversine(df["center_lat"], df["center_lon"], yaounde_lat, yaounde_lon)
    df["is_outbound"] = (df["dest_to_center"] > df["origin_to_center"]).astype("int8")
    df["is_inbound"] = (df["dest_to_center"] < df["origin_to_center"]).astype("int8")
    df["is_crosstown"] = (np.abs(df["dest_to_center"] - df["origin_to_center"]) < 1.0).astype("int8")

    for c in ["origin_lat", "origin_lon", "destination_lat", "destination_lon"]:
        df[f"{c}_round2"] = df[c].round(2)
        df[f"{c}_round3"] = df[c].round(3)

    df["route"] = df["origin_name"].astype(str) + "->" + df["destination_name"].astype(str)
    df["route_hour"] = df["route"] + "__h" + df["hour"].astype(str)
    df["date_hour"] = dt.dt.floor("h")
    return df


def add_route_clusters(train_fe: pd.DataFrame, test_fe: pd.DataFrame, n_clusters: int = 20):
    all_routes = pd.concat(
        [
            train_fe[["origin_lat", "origin_lon", "destination_lat", "destination_lon"]],
            test_fe[["origin_lat", "origin_lon", "destination_lat", "destination_lon"]],
        ],
        axis=0,
        ignore_index=True,
    )

    kmeans_origin = KMeans(n_clusters=n_clusters, random_state=SEED, n_init=10)
    kmeans_dest = KMeans(n_clusters=n_clusters, random_state=SEED, n_init=10)
    kmeans_origin.fit(all_routes[["origin_lat", "origin_lon"]])
    kmeans_dest.fit(all_routes[["destination_lat", "destination_lon"]])

    for df in (train_fe, test_fe):
        df["origin_cluster"] = kmeans_origin.predict(df[["origin_lat", "origin_lon"]])
        df["dest_cluster"] = kmeans_dest.predict(df[["destination_lat", "destination_lon"]])
        df["cluster_pair"] = df["origin_cluster"].astype(str) + "_" + df["dest_cluster"].astype(str)


def add_weather(train_fe: pd.DataFrame, test_fe: pd.DataFrame, weather: pd.DataFrame):
    weather = weather.copy().sort_values("lcl_datetime").reset_index(drop=True)
    weather["prev_hour_precipitation_mm"] = weather["prev_hour_precipitation_mm"].fillna(0)
    weather["is_rain_any"] = (weather["prev_hour_precipitation_mm"] > 0.01).astype("int8")
    weather["is_rain_light"] = (
        (weather["prev_hour_precipitation_mm"] > 0.01) & (weather["prev_hour_precipitation_mm"] <= 0.5)
    ).astype("int8")
    weather["is_rain_moderate"] = (
        (weather["prev_hour_precipitation_mm"] > 0.5) & (weather["prev_hour_precipitation_mm"] <= 2.0)
    ).astype("int8")
    weather["is_rain_heavy"] = (weather["prev_hour_precipitation_mm"] > 2.0).astype("int8")
    weather["precip_log"] = np.log1p(weather["prev_hour_precipitation_mm"])
    weather["precip_sqrt"] = np.sqrt(weather["prev_hour_precipitation_mm"])
    for w_h in [2, 3, 6, 12]:
        weather[f"precip_sum_{w_h}h"] = weather["prev_hour_precipitation_mm"].rolling(window=w_h, min_periods=1).sum()
        weather[f"precip_max_{w_h}h"] = weather["prev_hour_precipitation_mm"].rolling(window=w_h, min_periods=1).max()
        weather[f"precip_mean_{w_h}h"] = weather["prev_hour_precipitation_mm"].rolling(window=w_h, min_periods=1).mean()
    weather["temp_delta_1h"] = weather["temperature_C"].diff().fillna(0)
    weather["temp_delta_3h"] = weather["temperature_C"].diff(3).fillna(0)
    weather["temp_rolling_3h"] = weather["temperature_C"].rolling(window=3, min_periods=1).mean()
    weather["precip_type_code"] = weather["precipitation_type"].astype("category").cat.codes

    keep_cols = [c for c in weather.columns if c not in ["precipitation_type", "lcl_date"]]
    weather_small = weather[keep_cols].rename(columns={"lcl_datetime": "date_hour"})
    train_fe = train_fe.merge(weather_small, on="date_hour", how="left")
    test_fe = test_fe.merge(weather_small, on="date_hour", how="left")

    fill_cols = [c for c in weather_small.columns if c != "date_hour"]
    for c in fill_cols:
        med = train_fe[c].median()
        train_fe[c] = train_fe[c].fillna(med)
        test_fe[c] = test_fe[c].fillna(med)

    for df in (train_fe, test_fe):
        df["rain_x_distance"] = df["prev_hour_precipitation_mm"] * df["transporting_distance_fact_km"]
        df["rain_x_detour"] = df["prev_hour_precipitation_mm"] * df["detour_ratio"]
        df["heavy_rain_x_rush"] = df["is_rain_heavy"] * df["rush_intensity"]
        df["rain_x_outbound"] = df["prev_hour_precipitation_mm"] * df["is_outbound"]
        df["temp_x_distance"] = df["temperature_C"] * df["transporting_distance_fact_km"]
        df["temp_x_rush"] = df["temperature_C"] * df["rush_intensity"]
        df["rush_x_distance"] = df["rush_intensity"] * df["transporting_distance_fact_km"]
        df["weekend_x_distance"] = df["is_weekend"] * df["transporting_distance_fact_km"]
        df["night_x_distance"] = df["is_night"] * df["transporting_distance_fact_km"]
        df["distance_squared"] = df["transporting_distance_fact_km"] ** 2
        df["detour_squared"] = df["detour_ratio"] ** 2
        df["hour_distance_interaction"] = df["hour"] * df["transporting_distance_fact_km"]
    return train_fe, test_fe


def add_frequency_and_codes(train_fe: pd.DataFrame, test_fe: pd.DataFrame):
    cat_cols = ["origin_category", "destination_category", "origin_name", "destination_name"]
    combined = pd.concat([train_fe[cat_cols], test_fe[cat_cols]], axis=0)
    for c in cat_cols:
        freq = combined[c].value_counts(dropna=False).to_dict()
        train_fe[f"{c}_freq"] = train_fe[c].map(freq).astype("float32")
        test_fe[f"{c}_freq"] = test_fe[c].map(freq).astype("float32")

        codes = pd.concat([train_fe[c], test_fe[c]], axis=0).astype("category")
        train_fe[f"{c}_code"] = codes.iloc[: len(train_fe)].cat.codes.to_numpy()
        test_fe[f"{c}_code"] = codes.iloc[len(train_fe) :].cat.codes.to_numpy()

    for col in ["route", "cluster_pair", "route_hour"]:
        codes = pd.concat([train_fe[col], test_fe[col]], axis=0).astype("category")
        train_fe[f"{col}_code"] = codes.iloc[: len(train_fe)].cat.codes.to_numpy()
        test_fe[f"{col}_code"] = codes.iloc[len(train_fe) :].cat.codes.to_numpy()

        freq = pd.concat([train_fe[col], test_fe[col]], axis=0).value_counts(dropna=False).to_dict()
        train_fe[f"{col}_freq"] = train_fe[col].map(freq).astype("float32")
        test_fe[f"{col}_freq"] = test_fe[col].map(freq).astype("float32")


def add_group_stats(train_fe: pd.DataFrame, test_fe: pd.DataFrame):
    for group_col in ["hour", "dow", "origin_cluster", "dest_cluster", "rush_intensity", "cluster_pair"]:
        group_stats = train_fe.groupby(group_col)["Target"].agg(["mean", "median", "std"]).reset_index()
        group_stats.columns = [
            group_col,
            f"{group_col}_target_mean",
            f"{group_col}_target_median",
            f"{group_col}_target_std",
        ]
        train_fe = train_fe.merge(group_stats, on=group_col, how="left")
        test_fe = test_fe.merge(group_stats, on=group_col, how="left")
        for stat in ["mean", "median", "std"]:
            col_name = f"{group_col}_target_{stat}"
            if stat == "std":
                global_val = train_fe[col_name].std()
            elif stat == "median":
                global_val = train_fe[col_name].median()
            else:
                global_val = train_fe[col_name].mean()
            train_fe[col_name] = train_fe[col_name].fillna(global_val)
            test_fe[col_name] = test_fe[col_name].fillna(global_val)
    return train_fe, test_fe


def add_target_encodings(
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    *,
    target_col: str,
    group_specs: list[tuple[list[str], str, float]],
    n_splits: int = N_FOLDS,
    seed: int = SEED,
):
    train_out = train_fe.copy()
    test_out = test_fe.copy()
    y = train_fe[target_col].reset_index(drop=True)
    global_mean = float(y.mean())
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for cols, name, smooth in group_specs:
        feature_name = f"te_{name}"
        oof = pd.Series(index=train_fe.index, dtype=float)
        for tr_idx, va_idx in kf.split(train_fe):
            part = train_fe.iloc[tr_idx].copy()
            part[target_col] = y.iloc[tr_idx].to_numpy()
            agg = part.groupby(cols)[target_col].agg(["mean", "count"]).reset_index()
            agg[feature_name] = (agg["mean"] * agg["count"] + global_mean * smooth) / (agg["count"] + smooth)
            merged = (
                train_fe.iloc[va_idx][cols]
                .reset_index()
                .merge(agg[cols + [feature_name]], on=cols, how="left")
            )
            oof.loc[merged["index"]] = merged[feature_name].fillna(global_mean).to_numpy()

        full = train_fe[cols].copy()
        full[target_col] = y.to_numpy()
        full_agg = full.groupby(cols)[target_col].agg(["mean", "count"]).reset_index()
        full_agg[feature_name] = (
            full_agg["mean"] * full_agg["count"] + global_mean * smooth
        ) / (full_agg["count"] + smooth)

        train_out[feature_name] = oof.fillna(global_mean).astype("float32")
        test_out[feature_name] = (
            test_fe[cols].reset_index().merge(full_agg[cols + [feature_name]], on=cols, how="left")[feature_name]
            .fillna(global_mean)
            .astype("float32")
            .to_numpy()
        )

    return train_out, test_out


def train_lgb_cv(
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    *,
    target: np.ndarray,
    transform: str,
    feature_cols: list[str],
    params: dict,
    seed: int,
):
    X = train_fe[feature_cols].astype("float32").to_numpy()
    X_test = test_fe[feature_cols].astype("float32").to_numpy()

    if transform == "log_target":
        y_fit = np.log1p(np.clip(target, None, 180.0))
    elif transform == "log_speed_fact":
        speed = np.clip(train_fe["transporting_distance_fact_km"].to_numpy() / np.maximum(target, 0.5) * 60.0, 2.0, 120.0)
        y_fit = np.log1p(speed)
    else:
        raise ValueError(transform)

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    oof = np.zeros(len(train_fe), dtype=float)
    test_preds = np.zeros(len(test_fe), dtype=float)
    fold_scores = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X), start=1):
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X[tr_idx],
            y_fit[tr_idx],
            eval_set=[(X[va_idx], y_fit[va_idx])],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(0)],
        )

        fold_test = model.predict(X_test, num_iteration=model.best_iteration_)
        if transform == "log_target":
            pred_va = np.expm1(model.predict(X[va_idx], num_iteration=model.best_iteration_)).clip(min=0.5)
            fold_test = np.expm1(fold_test).clip(min=0.5)
        else:
            pred_speed = np.expm1(model.predict(X[va_idx], num_iteration=model.best_iteration_)).clip(min=2.0, max=120.0)
            pred_va = train_fe.iloc[va_idx]["transporting_distance_fact_km"].to_numpy() / pred_speed * 60.0
            pred_va = np.clip(pred_va, 0.5, 240.0)
            fold_speed = np.expm1(fold_test).clip(min=2.0, max=120.0)
            fold_test = test_fe["transporting_distance_fact_km"].to_numpy() / fold_speed * 60.0
            fold_test = np.clip(fold_test, 0.5, 240.0)

        oof[va_idx] = pred_va
        test_preds += fold_test / N_FOLDS
        fold_scores.append(rmse(target[va_idx], pred_va))
        print(f"fold={fold} transform={transform} rmse={fold_scores[-1]:.5f} best_iter={model.best_iteration_}")

    return oof, test_preds, fold_scores


def save_submission(name: str, trip_ids: pd.Series, pred: np.ndarray) -> Path:
    out_path = OUT_DIR / f"{name}.csv"
    pd.DataFrame({"trip_id": trip_ids, "Target": np.clip(pred, 0.5, None)}).to_csv(out_path, index=False)
    return out_path


def main():
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(ROOT / "Train.csv")
    test = pd.read_csv(ROOT / "test_input.csv")
    weather = pd.read_csv(ROOT / "Yaounde_weather.csv")

    for df in (train, test):
        df["lcl_start_transporting_dttm"] = pd.to_datetime(df["lcl_start_transporting_dttm"], errors="coerce")
    all_dt = pd.concat([train["lcl_start_transporting_dttm"], test["lcl_start_transporting_dttm"]], axis=0)
    median_dt = all_dt.dropna().median()
    for df in (train, test):
        df["lcl_start_transporting_dttm"] = df["lcl_start_transporting_dttm"].fillna(median_dt)
    weather["lcl_datetime"] = pd.to_datetime(weather["lcl_datetime"], errors="coerce")

    train_fe = add_advanced_features(train)
    test_fe = add_advanced_features(test)
    add_route_clusters(train_fe, test_fe, n_clusters=20)
    train_fe, test_fe = add_weather(train_fe, test_fe, weather)
    add_frequency_and_codes(train_fe, test_fe)
    train_fe, test_fe = add_group_stats(train_fe, test_fe)

    target_specs = [
        (["route"], "route", 20.0),
        (["route_hour"], "route_hour", 30.0),
        (["origin_name"], "origin_name", 15.0),
        (["destination_name"], "destination_name", 15.0),
        (["cluster_pair"], "cluster_pair", 20.0),
        (["origin_cluster", "dest_cluster"], "od_cluster", 15.0),
    ]
    train_te, test_te = add_target_encodings(
        train_fe, test_fe, target_col="Target", group_specs=target_specs, seed=SEED
    )

    drop_cols = {
        "trip_id",
        "Target",
        "lcl_start_transporting_dt",
        "lcl_start_transporting_dttm",
        "origin_name",
        "destination_name",
        "origin_category",
        "destination_category",
        "route",
        "route_hour",
        "cluster_pair",
        "date_hour",
    }
    base_features = [c for c in train_fe.columns if c not in drop_cols]
    te_features = [c for c in train_te.columns if c not in drop_cols]

    params_v3 = dict(
        objective="regression",
        metric="rmse",
        learning_rate=0.02,
        num_leaves=200,
        min_child_samples=20,
        max_depth=12,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=5,
        lambda_l1=0.4,
        lambda_l2=0.4,
        min_gain_to_split=0.01,
        verbosity=-1,
        seed=SEED,
        feature_fraction_seed=SEED,
        bagging_seed=SEED,
        data_random_seed=SEED,
        deterministic=True,
        force_col_wise=True,
        n_estimators=8000,
    )
    params_te = dict(
        objective="regression",
        metric="rmse",
        learning_rate=0.018,
        num_leaves=220,
        min_child_samples=18,
        max_depth=12,
        feature_fraction=0.78,
        bagging_fraction=0.82,
        bagging_freq=5,
        lambda_l1=0.3,
        lambda_l2=0.5,
        min_gain_to_split=0.005,
        verbosity=-1,
        seed=SEED + 17,
        feature_fraction_seed=SEED + 17,
        bagging_seed=SEED + 17,
        data_random_seed=SEED + 17,
        deterministic=True,
        force_col_wise=True,
        n_estimators=9000,
    )

    y = train["Target"].to_numpy()
    print("training v3_target_encoding")
    oof_te, pred_te, folds_te = train_lgb_cv(
        train_te,
        test_te,
        target=y,
        transform="log_target",
        feature_cols=te_features,
        params=params_te,
        seed=SEED + 11,
    )
    te_path = save_submission("candidate_v3_target_encoding", test["trip_id"], pred_te)

    print("training v3_speed_fact")
    oof_speed, pred_speed, folds_speed = train_lgb_cv(
        train_te,
        test_te,
        target=y,
        transform="log_speed_fact",
        feature_cols=te_features,
        params=params_te,
        seed=SEED + 29,
    )
    speed_path = save_submission("candidate_v3_speed_fact", test["trip_id"], pred_speed)

    print(
        json.dumps(
            [
                {
                    "candidate": "candidate_v3_target_encoding",
                    "cv_rmse": rmse(y, oof_te),
                    "fold_rmse_mean": float(np.mean(folds_te)),
                    "feature_count": len(te_features),
                    "path": str(te_path),
                },
                {
                    "candidate": "candidate_v3_speed_fact",
                    "cv_rmse": rmse(y, oof_speed),
                    "fold_rmse_mean": float(np.mean(folds_speed)),
                    "feature_count": len(te_features),
                    "path": str(speed_path),
                },
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
