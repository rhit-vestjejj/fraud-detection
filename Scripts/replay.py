from __future__ import annotations

import argparse
import time

import pandas as pd
import requests


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="Data/fraudTrain_clean.csv")
    p.add_argument("--url", default="http://127.0.0.1:8000/score")
    p.add_argument("--speedup", type=float, default=500.0, help="Timestamp replay speedup factor (higher = faster)")
    p.add_argument("--max", type=int, default=500, help="Max transactions to replay")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    if "event_time" not in df.columns:
        raise ValueError("Expected 'event_time' in cleaned CSV. Run DataSetup.py first.")

    df["event_time"] = pd.to_datetime(df["event_time"])
    df = df.sort_values("event_time").reset_index(drop=True)

    # replay only first N for sanity
    df = df.head(args.max)

    print(f"Replaying {len(df)} txns to {args.url} with speedup={args.speedup}x")

    prev_t = None
    for i, row in df.iterrows():
        t = row["event_time"]
        if prev_t is not None:
            gap = (t - prev_t).total_seconds()
            sleep_s = max(gap / args.speedup, 0.0)
            if sleep_s > 0:
                time.sleep(sleep_s)

        payload = {
            "txn_id": str(row.get("txn_id", row.get("trans_num", f"tx_{i}"))),
            "user_id": str(row["user_id"]),
            "event_time": t.isoformat(sep=" "),
            "amount": float(row["amount"]),
            "merchant": row.get("merchant"),
            "category": row.get("category"),
            "hour": int(row["hour"]) if "hour" in df.columns and pd.notna(row["hour"]) else None,
            "day_of_week": int(row["day_of_week"]) if "day_of_week" in df.columns and pd.notna(row["day_of_week"]) else None,
            "is_night": int(row["is_night"]) if "is_night" in df.columns and pd.notna(row["is_night"]) else None,
            "cust_to_merch_km": float(row["cust_to_merch_km"]) if "cust_to_merch_km" in df.columns and pd.notna(row["cust_to_merch_km"]) else None,
            "is_fraud": int(row["is_fraud"]) if "is_fraud" in df.columns and pd.notna(row["is_fraud"]) else None,
        }

        resp = requests.post(args.url, json=payload, timeout=10)
        if resp.status_code != 200:
            print("ERROR", resp.status_code, resp.text)
            continue

        out = resp.json()
        if i % 20 == 0:
            print(
                f"[{i:04d}] user={payload['user_id']} amt={payload['amount']} -> "
                f"score={out['fraud_score']:.3f} {out['decision']} feats={out['features_used']}"
            )

        prev_t = t

    print("Replay complete.")


if __name__ == "__main__":
    main()