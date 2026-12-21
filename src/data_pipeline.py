import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generate_synthetic_fleet_data(rows: int = 300, seed: int = 42) -> pd.DataFrame:
    """
    Real-world courier/bike fleet ke liye synthetic maintenance dataset banata hai.
    Logic: Seed fix rakhte hain taake har baar same data aaye (reproducible).
    """
    rng = np.random.default_rng(seed)

    bike_ids = [f"BIKE-{i:03d}" for i in rng.integers(1, 31, size=rows)]
    mileage_km = rng.integers(5000, 95000, size=rows)
    days_since_oil = rng.integers(10, 120, size=rows)
    parts = rng.choice(
        ["Brake Pads", "Chain Set", "Engine Oil", "Tire", "Battery"],
        size=rows,
        p=[0.22, 0.20, 0.28, 0.18, 0.12],
    )

    # Logic: Zyada mileage aur purana oil -> zyada repair cost
    base_cost = (mileage_km * 0.03) + (days_since_oil * 25) + rng.normal(400, 250, size=rows)
    repair_cost = np.clip(base_cost, 300, None).round(2)

    df = pd.DataFrame({
        "bike_id": bike_ids,
        "mileage_km": mileage_km,
        "days_since_oil": days_since_oil,
        "part_replaced": parts,
        "repair_cost_pkr": repair_cost,
    })

    # Thoda realistic noise: kuch rows mein missing value daal rahe hain
    missing_idx = rng.choice(df.index, size=10, replace=False)
    df.loc[missing_idx, "days_since_oil"] = np.nan

    return df


def clean_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Missing values fill karta hai aur naye useful columns (features) banata hai.
    """
    cleaned = df.copy()

    # Median use karte hain taake extreme values average ko kharab na karein
    median_days = cleaned["days_since_oil"].median()
    cleaned["days_since_oil"] = cleaned["days_since_oil"].fillna(median_days)

    # Feature engineering: har 1,000 km par kitna kharcha aa raha hai
    cleaned["cost_per_1000km_pkr"] = (
        cleaned["repair_cost_pkr"] / np.maximum(cleaned["mileage_km"], 1)
    ) * 1000
    cleaned["cost_per_1000km_pkr"] = cleaned["cost_per_1000km_pkr"].round(2)

    return cleaned


def save_summary_chart(df: pd.DataFrame, output_path: str = "data/part_cost_chart.png") -> None:
    """
    Part-wise average repair cost ka bar chart save karta hai.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    part_avg = df.groupby("part_replaced")["repair_cost_pkr"].mean().sort_values(ascending=True)

    plt.figure(figsize=(8, 4.5))
    plt.barh(part_avg.index, part_avg.values)
    plt.title("Average Repair Cost by Part (PKR)")
    plt.xlabel("Average Cost (PKR)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    raw_df = generate_synthetic_fleet_data()
    raw_df.to_csv("data/fleet_raw.csv", index=False)

    clean_df = clean_and_engineer_features(raw_df)
    clean_df.to_csv("data/fleet_clean.csv", index=False)

    save_summary_chart(clean_df)

    print("Rows:", len(clean_df))
    print("Remaining nulls:", int(clean_df.isna().sum().sum()))
    print("Average repair cost (PKR):", round(float(clean_df["repair_cost_pkr"].mean()), 2))
    print("Saved: data/fleet_raw.csv, data/fleet_clean.csv, data/part_cost_chart.png")