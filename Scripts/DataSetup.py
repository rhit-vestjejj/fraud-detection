import pandas as pd
import numpy as np
from pathlib import Path

# --- Configuration ---
DATA_DIR = Path("Data")
INPUT_CSV = DATA_DIR / "fraudTrain.csv"
OUTPUT_CSV = DATA_DIR / "fraudTrain_clean.csv"

# Columns to drop (PII / noisy / index artifacts)
DROP_COLS = [
    "Unnamed: 0",
    "first", "last",
    "street", "city", "state", "zip",
]


def haversine_km(lat1, lon1, lat2, lon2) -> pd.Series:
    """Vectorized haversine distance in kilometers."""
    # Convert to radians
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    R = 6371.0
    return R * c


def main() -> None:
    # Load
    df = pd.read_csv(INPUT_CSV)

    # Drop PII / noisy columns (ignore if missing)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

    # --- Core renames to make downstream code clearer ---
    # Treat cc_num as your "user_id" entity (card/account)
    rename_map = {
        "cc_num": "user_id",
        "trans_num": "txn_id",
        "amt": "amount",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # --- Time features ---
    # Prefer unix_time if present (fast & clean), but also parse the human-readable timestamp.
    if "unix_time" in df.columns:
        # unix_time is seconds since epoch
        df["event_time"] = pd.to_datetime(df["unix_time"], unit="s", utc=True).dt.tz_convert(None)
    elif "trans_date_trans_time" in df.columns:
        df["event_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
    else:
        raise ValueError("No time column found. Expected 'unix_time' or 'trans_date_trans_time'.")

    df["hour"] = df["event_time"].dt.hour.astype("Int64")
    df["day_of_week"] = df["event_time"].dt.dayofweek.astype("Int64")  # Monday=0
    df["is_night"] = df["hour"].between(0, 5).astype(int)

    # --- Amount transforms ---
    if "amount" in df.columns:
        df["log_amount"] = np.log1p(df["amount"].astype(float))

    # --- Demographic transform: DOB -> age (then drop dob) ---
    if "dob" in df.columns:
        dob = pd.to_datetime(df["dob"], errors="coerce")
        # Age in years at event_time
        df["age"] = ((df["event_time"] - dob).dt.days / 365.25).round(1)
        df = df.drop(columns=["dob"], errors="ignore")

    # --- Geo feature: distance between cardholder and merchant (km) ---
    geo_cols = {"lat", "long", "merch_lat", "merch_long"}
    if geo_cols.issubset(set(df.columns)):
        df["cust_to_merch_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])

    # Optional: drop the original string timestamp once event_time exists
    if "trans_date_trans_time" in df.columns:
        df = df.drop(columns=["trans_date_trans_time"], errors="ignore")

    # Basic sanity checks
    required = ["user_id", "txn_id", "event_time", "amount", "is_fraud"]
    missing_required = [c for c in required if c not in df.columns]
    if missing_required:
        print("Warning: missing expected columns:", missing_required)

    # Save cleaned dataset for downstream pipeline steps
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print("Saved cleaned dataset to:", OUTPUT_CSV)
    print("Columns:")
    print(df.columns)
    print("Shape:", df.shape)


if __name__ == "__main__":
    main()
