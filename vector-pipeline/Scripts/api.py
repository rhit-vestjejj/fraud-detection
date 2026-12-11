from __future__ import annotations

import csv
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import redis
import psycopg2
from fastapi import FastAPI
from pydantic import BaseModel

import joblib
import numpy as np


# ----------------------------
# Config
# ----------------------------
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
PG_DSN = os.getenv("PG_DSN", "dbname=postgres user=jean-paulvestjens host=localhost port=5432")

DATA_DIR = Path("Data")
DECISIONS_CSV = DATA_DIR / "decisions.csv"


WINDOW_SEC = 24 * 60 * 60  # 24 hours rolling window for count

# Embedding / similarity config
EMBED_DIM = 64
ROLLING_N = 20  # keep last N txns worth of micro-signals in Redis for embeddings

# Postgres table for embeddings (pgvector)
EMBED_TABLE = os.getenv("EMBED_TABLE", "user_embeddings")

MODEL_PATH = os.getenv("MODEL_PATH", "Artifacts/xgb_fraud.pkl")

if not Path(MODEL_PATH).exists():
    raise RuntimeError(f"Model not found at {MODEL_PATH}")

MODEL = joblib.load(MODEL_PATH)

MODEL_FEATURES = [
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


# ----------------------------
# Redis client
# ----------------------------
r = redis.Redis.from_url(REDIS_URL, decode_responses=True)


# ----------------------------
# API
# ----------------------------
app = FastAPI(title="VectorFraud Scoring API", version="0.1")


class Txn(BaseModel):
    txn_id: str
    user_id: str
    event_time: str  # ISO string
    amount: float

    # Optional fields (present in your clean dataset)
    merchant: Optional[str] = None
    category: Optional[str] = None
    hour: Optional[int] = None
    day_of_week: Optional[int] = None
    is_night: Optional[int] = None
    cust_to_merch_km: Optional[float] = None

    # Label might exist in replay payload, but online scoring shouldn't rely on it
    is_fraud: Optional[int] = None


def parse_event_ts(event_time: str) -> int:
    """
    Parse event_time ISO string into epoch seconds.
    Your DataSetup outputs event_time as a pandas datetime -> CSV string.
    """
    # Handle "YYYY-MM-DD HH:MM:SS" or ISO-ish strings
    dt = datetime.fromisoformat(event_time.replace("Z", ""))
    return int(dt.timestamp())


def get_user_features(user_id: str, now_ts: int) -> dict:
    """
    Pull online features from Redis.
    v0: rolling txn_count_24h, time_since_last_txn
    """
    zkey = f"txns:{user_id}"
    last_key = f"last_ts:{user_id}"

    # Remove old entries and count remaining
    r.zremrangebyscore(zkey, 0, now_ts - WINDOW_SEC)
    txn_count_24h = r.zcard(zkey)

    last_ts = r.get(last_key)
    if last_ts is None:
        time_since_last_txn = None
    else:
        time_since_last_txn = now_ts - int(last_ts)

    return {
        "txn_count_24h": int(txn_count_24h),
        "time_since_last_txn": time_since_last_txn,
    }


def _clip01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


def _sigmoid_like(x: float, scale: float) -> float:
    # smooth squashing to 0..1; avoids hard thresholds
    return float(x / (x + scale)) if x is not None and x >= 0 else 0.0


def _vector_literal(v: list[float]) -> str:
    # pgvector text literal format: '[0.1,0.2,...]'
    return "[" + ",".join(f"{float(x):.6f}" for x in v) + "]"


def build_embedding_v1(user_id: str, txn: Txn, feats: dict, now_ts: int) -> list[float]:
    """Build a simple 64-d behavior embedding from online state + current txn.

    v1 idea: combine a few normalized macro features (velocity, recency, amount, distance, night)
    with the last N micro-signals stored in Redis (amounts/distances/night flags), then pad.
    """
    # Macro signals (0..1)
    txn_count_24h = float(feats.get("txn_count_24h", 0) or 0)
    time_since_last = feats.get("time_since_last_txn")

    v_macro = [
        _sigmoid_like(txn_count_24h, 10.0),                 # higher count -> closer to 1
        _sigmoid_like(float(time_since_last or 10**9), 600.0),  # larger gap -> closer to 1
        _sigmoid_like(float(txn.amount), 200.0),            # larger amount -> closer to 1
        _sigmoid_like(float(txn.cust_to_merch_km or 0.0), 200.0),
        1.0 if txn.is_night == 1 else 0.0,
    ]

    # Micro signals (last N)
    amt_key = f"amt:{user_id}"
    dist_key = f"dist:{user_id}"
    night_key = f"night:{user_id}"

    amts = r.lrange(amt_key, 0, ROLLING_N - 1)
    dists = r.lrange(dist_key, 0, ROLLING_N - 1)
    nights = r.lrange(night_key, 0, ROLLING_N - 1)

    # Normalize micro signals into 0..1
    v_amt = [_sigmoid_like(float(a), 200.0) for a in amts]
    v_dist = [_sigmoid_like(float(d), 200.0) for d in dists]
    v_night = [_clip01(float(n)) for n in nights]

    v = v_macro + v_amt + v_dist + v_night

    # Pad/truncate to EMBED_DIM
    if len(v) < EMBED_DIM:
        v = v + [0.0] * (EMBED_DIM - len(v))
    else:
        v = v[:EMBED_DIM]

    return [float(x) for x in v]


def upsert_user_embedding(user_id: str, window_end_iso: str, emb: list[float]) -> None:
    """Upsert per-user embedding into pgvector table."""
    vec = _vector_literal(emb)
    with psycopg2.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {EMBED_TABLE} (user_id, window_end, embedding)
                VALUES (%s, %s, (%s)::vector({EMBED_DIM}))
                ON CONFLICT (user_id)
                DO UPDATE SET window_end = EXCLUDED.window_end,
                              embedding = EXCLUDED.embedding,
                              updated_at = now();
                """,
                (user_id, window_end_iso, vec),
            )


def query_similarity_features(user_id: str, emb: list[float], k: int = 5) -> dict:
    """Query pgvector for nearest neighbors and return scalar similarity features."""
    vec = _vector_literal(emb)
    with psycopg2.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            # cosine distance operator: <=> (smaller is closer)
            cur.execute(
                f"""
                SELECT user_id,
                       1 - (embedding <=> (%s)::vector({EMBED_DIM})) AS cosine_sim
                FROM {EMBED_TABLE}
                WHERE user_id <> %s
                ORDER BY embedding <=> (%s)::vector({EMBED_DIM})
                LIMIT %s;
                """,
                (vec, user_id, vec, k),
            )
            rows = cur.fetchall()

    sims = [float(r[1]) for r in rows] if rows else []
    if not sims:
        return {
            "top1_similarity": None,
            "mean_top5_similarity": None,
        }

    top1 = sims[0]
    meank = sum(sims) / len(sims)
    return {
        "top1_similarity": float(top1),
        "mean_top5_similarity": float(meank),
    }


def score_with_model(txn: Txn, feats: dict) -> float:
    row = {
        "amount": txn.amount,
        "cust_to_merch_km": txn.cust_to_merch_km or 0.0,
        "is_night": txn.is_night or 0,
        "hour": txn.hour or 0,
        "day_of_week": txn.day_of_week or 0,
        "txn_count_24h": feats.get("txn_count_24h", 0),
        "time_since_last_txn": feats.get("time_since_last_txn") or 0,
        "top1_similarity": feats.get("top1_similarity") or 0.0,
        "mean_top5_similarity": feats.get("mean_top5_similarity") or 0.0,
    }

    X = np.array([[row[f] for f in MODEL_FEATURES]], dtype=float)
    return float(MODEL.predict_proba(X)[0, 1])


def update_state_after_score(txn: Txn, now_ts: int) -> None:
    """
    This is Step 8: update online state AFTER scoring.
    Here: update Redis rolling window + last_ts.
    """
    zkey = f"txns:{txn.user_id}"
    last_key = f"last_ts:{txn.user_id}"

    # Add this txn to the rolling window set
    # Member must be unique; use txn_id
    r.zadd(zkey, {txn.txn_id: now_ts})

    # Trim old
    r.zremrangebyscore(zkey, 0, now_ts - WINDOW_SEC)

    # Update last timestamp
    r.set(last_key, now_ts)

    # Store small rolling "micro-signals" for embeddings
    # Keep last N amounts/distances/night flags
    r.lpush(f"amt:{txn.user_id}", float(txn.amount))
    r.ltrim(f"amt:{txn.user_id}", 0, ROLLING_N - 1)

    r.lpush(f"dist:{txn.user_id}", float(txn.cust_to_merch_km or 0.0))
    r.ltrim(f"dist:{txn.user_id}", 0, ROLLING_N - 1)

    r.lpush(f"night:{txn.user_id}", float(1.0 if txn.is_night == 1 else 0.0))
    r.ltrim(f"night:{txn.user_id}", 0, ROLLING_N - 1)


def append_decision_row(txn: Txn, feats: dict, score: float, decision: str) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    file_exists = DECISIONS_CSV.exists()

    with open(DECISIONS_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow([
                "logged_at",
                "txn_id",
                "user_id",
                "merchant",
                "event_time",
                "amount",
                "txn_count_24h",
                "time_since_last_txn",
                "cust_to_merch_km",
                "is_night",
                "score",
                "decision",
            ])


        w.writerow([
            datetime.utcnow().isoformat(timespec="seconds"),
            txn.txn_id,
            txn.user_id,
            txn.merchant,
            txn.event_time,
            txn.amount,
            feats.get("txn_count_24h"),
            feats.get("time_since_last_txn"),
            txn.cust_to_merch_km,
            txn.is_night,
            score,
            decision,
        ])

def insert_decision_row(txn: Txn, feats: dict, score: float, decision: str) -> None:
    """Persist the scoring result to Postgres (fraud_decisions table)."""
    with psycopg2.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO fraud_decisions (
                    txn_id, user_id, event_time, amount,
                    txn_count_24h, time_since_last_txn,
                    cust_to_merch_km, is_night,
                    fraud_score, decision, model_version
                )
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    txn.txn_id,
                    txn.user_id,
                    txn.event_time,
                    txn.amount,
                    feats.get("txn_count_24h"),
                    feats.get("time_since_last_txn"),
                    txn.cust_to_merch_km,
                    txn.is_night,
                    score,
                    decision,
                    os.getenv("MODEL_VERSION", "xgb_v1"),
                ),
            )


@app.post("/score")
def score(txn: Txn):
    now_ts = parse_event_ts(txn.event_time)

    # Step 2: read features (online)
    feats = get_user_features(txn.user_id, now_ts)

    # Step 3: vector similarity features (pgvector)
    # Build embedding from current state + txn, then query neighbors.
    vec_emb = build_embedding_v1(txn.user_id, txn, feats, now_ts)
    try:
        sim_feats = query_similarity_features(txn.user_id, vec_emb, k=5)
    except Exception as e:
        print(f"[warn] Vector similarity query failed: {e}")
        sim_feats = {"top1_similarity": None, "mean_top5_similarity": None}

    # Merge similarity features into feats so the model can use them
    feats = {**feats, **sim_feats}

    # Step 5: score (placeholder model)
    s = score_with_model(txn, feats)

    # Simple thresholding
    if s >= 0.85:
        decision = "BLOCK"
    elif s >= 0.65:
        decision = "REVIEW"
    else:
        decision = "ALLOW"

    # Step 6: store decision (csv for now; swap to Postgres later)
    # Always write to CSV for local inspection / debugging
    append_decision_row(txn, feats, s, decision)

    # Also write to Postgres (source of truth)
    try:
        insert_decision_row(txn, feats, s, decision)
    except Exception as e:
        print(f"[warn] Postgres insert failed: {e}")

    # Step 8: update state AFTER scoring
    update_state_after_score(txn, now_ts)

    # Step 8b: upsert embedding AFTER scoring so future txns see updated behavior
    try:
        # Rebuild embedding after state update so it reflects the new txn
        feats_after = get_user_features(txn.user_id, now_ts)
        emb_after = build_embedding_v1(txn.user_id, txn, feats_after, now_ts)
        upsert_user_embedding(txn.user_id, txn.event_time, emb_after)
    except Exception as e:
        print(f"[warn] Embedding upsert failed: {e}")

    return {
        "fraud_score": s,
        "decision": decision,
        "features_used": feats,
    }