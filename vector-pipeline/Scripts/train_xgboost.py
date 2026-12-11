import psycopg2
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split


# -----------------------
# Config
# -----------------------
PG_DSN = "dbname=postgres user=jean-paulvestjens host=localhost port=5432"

FEATURE_COLS = [
    "amount",
    "cust_to_merch_km",
    "is_night",
    "hour",
    "day_of_week",
    "txn_count_24h",
    "time_since_last_txn",
    "top1_similarity",
    "mean_top5_similarity",
]

TARGET_COL = "is_fraud"


# -----------------------
# Load data
# -----------------------
with psycopg2.connect(PG_DSN) as conn:
    df = pd.read_sql(
        """
        SELECT
            event_time,
            amount,
            cust_to_merch_km,
            is_night,
            hour,
            day_of_week,
            txn_count_24h,
            time_since_last_txn,
            top1_similarity,
            mean_top5_similarity,
            is_fraud
        FROM offline_user_features
        ORDER BY event_time
        """,
        conn,
    )

print("Loaded rows:", len(df))

# Fill NULL similarity values (cold start)
df["top1_similarity"] = df["top1_similarity"].fillna(0.0)
df["mean_top5_similarity"] = df["mean_top5_similarity"].fillna(0.0)

# -----------------------
# Train / validation split (time-based)
# -----------------------
split_idx = int(len(df) * 0.8)

train_df = df.iloc[:split_idx]
val_df = df.iloc[split_idx:]

X_train = train_df[FEATURE_COLS]
y_train = train_df[TARGET_COL]

X_val = val_df[FEATURE_COLS]
y_val = val_df[TARGET_COL]

# -----------------------
# Handle imbalance
# -----------------------
pos = y_train.sum()
neg = len(y_train) - pos
scale_pos_weight = neg / max(pos, 1)

print(f"Fraud rate (train): {pos / len(y_train):.4%}")
print("scale_pos_weight:", scale_pos_weight)

# -----------------------
# Train XGBoost
# -----------------------
model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="aucpr",
    scale_pos_weight=scale_pos_weight,
    random_state=42,
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=True,
)

# -----------------------
# Evaluate
# -----------------------
val_probs = model.predict_proba(X_val)[:, 1]

roc = roc_auc_score(y_val, val_probs)
pr = average_precision_score(y_val, val_probs)

print("\nValidation metrics")
print("------------------")
print("ROC-AUC:", roc)
print("PR-AUC :", pr)

# -----------------------
# Feature importance
# -----------------------
imp = pd.Series(model.feature_importances_, index=FEATURE_COLS)
print("\nFeature importance:")
print(imp.sort_values(ascending=False))

import joblib
joblib.dump(model, "Artifacts/xgb_fraud.pkl")