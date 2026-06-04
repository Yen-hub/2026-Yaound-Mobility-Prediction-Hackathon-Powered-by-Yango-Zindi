from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


def load_submission(path: Path, alias: str) -> pd.DataFrame:
    return pd.read_csv(path).rename(columns={"Target": alias})


def main() -> None:
    te = load_submission(ROOT / "candidate_v3_target_encoding.csv", "te")
    speed = load_submission(ROOT / "candidate_v3_speed_fact.csv", "speed")
    aggr = load_submission(ROOT / "candidate_aggressive_catboost.csv", "aggr")
    test = pd.read_csv(ROOT / "test_input.csv")

    base = te.merge(speed, on="trip_id").merge(aggr, on="trip_id").merge(
        test[["trip_id", "transporting_distance_fact_km"]],
        on="trip_id",
        how="inner",
    )

    dist = base["transporting_distance_fact_km"].to_numpy()
    gap = base["speed"].to_numpy() - base["te"].to_numpy()

    # Recreate the winning adaptive-longtrip recipe exactly.
    pred = (
        0.3000 * base["te"].to_numpy()
        + 0.4500 * base["speed"].to_numpy()
        + 0.2500 * base["aggr"].to_numpy()
    )
    q75 = float(np.quantile(dist, 0.75))
    q90 = float(np.quantile(dist, 0.90))
    q99 = float(np.quantile(dist, 0.99))

    long_mask = dist >= q75
    pred[long_mask] = (
        0.2875 * base.loc[long_mask, "te"].to_numpy()
        + 0.4625 * base.loc[long_mask, "speed"].to_numpy()
        + 0.2500 * base.loc[long_mask, "aggr"].to_numpy()
    )

    # Push the same idea harder only on the extreme long-trip tail.
    extreme_scale = np.clip((dist - q90) / max(q99 - q90, 1e-9), 0.0, 1.0)
    pred = pred + (0.0150 * extreme_scale) * gap

    out_path = ROOT / "test.csv"
    pd.DataFrame(
        {
            "trip_id": base["trip_id"],
            "Target": np.clip(pred, 0.5, None),
        }
    ).to_csv(out_path, index=False)

    print(f"Saved: {out_path}")
    print(f"q75={q75:.4f}, q90={q90:.4f}, q99={q99:.4f}")
    print("Recipe: base 30/45/25, top distance quartile 28.75/46.25/25,")
    print("then add up to another 1.5 points from te -> speed across the top distance decile tail.")


if __name__ == "__main__":
    main()
