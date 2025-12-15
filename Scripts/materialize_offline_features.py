from __future__ import annotations

import argparse
import os
from collections import deque
from dataclasses import dataclass
from datetime import timedelta

import pandas as pd
import psycopg2


EMBED_DIM = 64
ROLLING_N = 20
WINDOW_SEC = 24 * 60 * 60


def _clip01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


def _sigmoid_like(x: float, scale: float) -> float:
    """Squash non-negative values into 0..1 with a smooth curve."""
    if x is None:
        return 0.0
    try:
        x = float(x)
    except Exception:
        return 0.0
    if x < 0:
        return 0.0
    return float(x / (x + scale))


def _vector_literal(v: list[float]) -> str:
    """pgvector text literal format: '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(x):.6f}" for x in v) + "]"


@dataclass
class TxnRow:
    txn_id: str
    user_id: str
    event_time: pd.Timestamp
    amount: float
    merchant: str | None
    category: str | None
    hour: int | None
    day_of_week: int | None
    is_night: int | None
    cust_to_merch_km: float | None
    is_fraud: int


@dataclass
class UserState:
    times_24h: deque  # deque[pd.Timestamp]
    last_time: pd.Timestamp | None
    last_amounts: deque  # deque[float]
    last_dists: deque  # deque[float]
    last_nights: deque  # deque[float]


def ensure_offline_embed_table(conn, embed_table: str) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {embed_table} (
              user_id    TEXT PRIMARY KEY,
              window_end TIMESTAMPTZ NOT NULL,
              embedding  vector({EMBED_DIM}) NOT NULL,
              updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """
        )
    conn.commit()


def build_embedding_v1_offline(state: UserState, txn: TxnRow, txn_count_24h: int, time_since_last: int | None) -> list[float]:
    """64-d behavior embedding from offline-computed state + current txn."""
    v_macro = [
        _sigmoid_like(float(txn_count_24h), 10.0),
        _sigmoid_like(float(time_since_last if time_since_last is not None else 10**9), 600.0),
        _sigmoid_like(float(txn.amount), 200.0),
        _sigmoid_like(float(txn.cust_to_merch_km or 0.0), 200.0),
        1.0 if (txn.is_night == 1) else 0.0,
    ]

    # Micro history (most recent first)
    v_amt = [_sigmoid_like(a, 200.0) for a in list(state.last_amounts)]
    v_dist = [_sigmoid_like(d, 200.0) for d in list(state.last_dists)]
    v_night = [_clip01(n) for n in list(state.last_nights)]

    v = v_macro + v_amt + v_dist + v_night

    if len(v) < EMBED_DIM:
        v = v + [0.0] * (EMBED_DIM - len(v))
    else:
        v = v[:EMBED_DIM]

    return [float(x) for x in v]


def query_similarity_features(conn, embed_table: str, user_id: str, emb: list[float], k: int = 5) -> tuple[float | None, float | None]:
    vec = _vector_literal(emb)
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT 1 - (embedding <=> (%s)::vector({EMBED_DIM})) AS cosine_sim
            FROM {embed_table}
            WHERE user_id <> %s
            ORDER BY embedding <=> (%s)::vector({EMBED_DIM})
            LIMIT %s;
            """,
            (vec, user_id, vec, k),
        )
        rows = cur.fetchall()

    sims = [float(r[0]) for r in rows] if rows else []
    if not sims:
        return None, None
    top1 = sims[0]
    mean_k = sum(sims) / len(sims)
    return float(top1), float(mean_k)


def upsert_embedding(conn, embed_table: str, user_id: str, window_end: pd.Timestamp, emb: list[float]) -> None:
    vec = _vector_literal(emb)
    with conn.cursor() as cur:
        cur.execute(
            f"""
            INSERT INTO {embed_table} (user_id, window_end, embedding)
            VALUES (%s, %s, (%s)::vector({EMBED_DIM}))
            ON CONFLICT (user_id)
            DO UPDATE SET window_end = EXCLUDED.window_end,
                          embedding = EXCLUDED.embedding,
                          updated_at = now();
            """,
            (user_id, window_end.to_pydatetime(), vec),
        )


def insert_offline_row(conn, txn: TxnRow, txn_count_24h: int, time_since_last: int | None, top1: float | None, mean5: float | None) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO offline_user_features (
              txn_id, user_id, event_time,
              amount, merchant, category, hour, day_of_week, is_night, cust_to_merch_km,
              txn_count_24h, time_since_last_txn,
              top1_similarity, mean_top5_similarity,
              is_fraud
            )
            VALUES (
              %s,%s,%s,
              %s,%s,%s,%s,%s,%s,%s,
              %s,%s,
              %s,%s,
              %s
            )
            ON CONFLICT (txn_id) DO NOTHING;
            """,
            (
                txn.txn_id,
                txn.user_id,
                txn.event_time.to_pydatetime(),
                float(txn.amount),
                txn.merchant,
                txn.category,
                txn.hour,
                txn.day_of_week,
                txn.is_night,
                float(txn.cust_to_merch_km) if txn.cust_to_merch_km is not None else None,
                int(txn_count_24h),
                int(time_since_last) if time_since_last is not None else None,
                float(top1) if top1 is not None else None,
                float(mean5) if mean5 is not None else None,
                int(txn.is_fraud),
            ),
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="Data/fraudTest_clean.csv")
    p.add_argument("--max", type=int, default=0, help="Max txns to process (0 = all)")
    p.add_argument("--k", type=int, default=5, help="Nearest neighbors to use")
    p.add_argument("--truncate", action="store_true", help="TRUNCATE offline_user_features + offline embed table before run")
    p.add_argument(
        "--dsn",
        default=os.getenv("PG_DSN", "dbname=postgres user=jean-paulvestjens host=localhost port=5432"),
        help="Postgres DSN (defaults to PG_DSN env var)",
    )
    p.add_argument("--embed-table", default=os.getenv("OFFLINE_EMBED_TABLE", "user_embeddings_offline"))
    p.add_argument("--commit-every", type=int, default=1000)
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    if "event_time" not in df.columns:
        raise ValueError("Expected 'event_time' in cleaned CSV. Run DataSetup.py first.")
    if "txn_id" not in df.columns and "trans_num" not in df.columns:
        raise ValueError("Expected 'txn_id' or 'trans_num' in cleaned CSV.")
    if "user_id" not in df.columns:
        raise ValueError("Expected 'user_id' in cleaned CSV.")
    if "amount" not in df.columns:
        raise ValueError("Expected 'amount' in cleaned CSV.")
    if "is_fraud" not in df.columns:
        raise ValueError("Expected 'is_fraud' in cleaned CSV.")

    df["event_time"] = pd.to_datetime(df["event_time"])
    df = df.sort_values("event_time").reset_index(drop=True)
    if args.max and args.max > 0:
        df = df.head(args.max)

    print(f"Materializing {len(df)} offline rows into offline_user_features")

    states: dict[str, UserState] = {}

    def get_state(uid: str) -> UserState:
        st = states.get(uid)
        if st is None:
            st = UserState(
                times_24h=deque(),
                last_time=None,
                last_amounts=deque(maxlen=ROLLING_N),
                last_dists=deque(maxlen=ROLLING_N),
                last_nights=deque(maxlen=ROLLING_N),
            )
            states[uid] = st
        return st

    with psycopg2.connect(args.dsn) as conn:
        conn.autocommit = False
        ensure_offline_embed_table(conn, args.embed_table)

        if args.truncate:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE offline_user_features;")
                cur.execute(f"TRUNCATE TABLE {args.embed_table};")
            conn.commit()

        processed = 0
        for i, row in df.iterrows():
            txn = TxnRow(
                txn_id=str(row.get("txn_id", row.get("trans_num", f"tx_{i}"))),
                user_id=str(row["user_id"]),
                event_time=row["event_time"],
                amount=float(row["amount"]),
                merchant=None if pd.isna(row.get("merchant")) else row.get("merchant"),
                category=None if pd.isna(row.get("category")) else row.get("category"),
                hour=None if ("hour" not in df.columns or pd.isna(row.get("hour"))) else int(row.get("hour")),
                day_of_week=None if ("day_of_week" not in df.columns or pd.isna(row.get("day_of_week"))) else int(row.get("day_of_week")),
                is_night=None if ("is_night" not in df.columns or pd.isna(row.get("is_night"))) else int(row.get("is_night")),
                cust_to_merch_km=None if ("cust_to_merch_km" not in df.columns or pd.isna(row.get("cust_to_merch_km"))) else float(row.get("cust_to_merch_km")),
                is_fraud=int(row["is_fraud"]),
            )

            st = get_state(txn.user_id)

            cutoff = txn.event_time - timedelta(seconds=WINDOW_SEC)
            while st.times_24h and st.times_24h[0] < cutoff:
                st.times_24h.popleft()
            txn_count_24h = len(st.times_24h)

            time_since_last = None
            if st.last_time is not None:
                time_since_last = int((txn.event_time - st.last_time).total_seconds())

            emb = build_embedding_v1_offline(st, txn, txn_count_24h, time_since_last)

            try:
                top1, mean5 = query_similarity_features(conn, args.embed_table, txn.user_id, emb, k=args.k)
            except Exception as e:
                print(f"[warn] similarity query failed at row {i}: {e}")
                top1, mean5 = None, None

            insert_offline_row(conn, txn, txn_count_24h, time_since_last, top1, mean5)

            st.times_24h.append(txn.event_time)
            st.last_time = txn.event_time
            st.last_amounts.appendleft(float(txn.amount))
            st.last_dists.appendleft(float(txn.cust_to_merch_km or 0.0))
            st.last_nights.appendleft(float(1.0 if txn.is_night == 1 else 0.0))

            emb_after = build_embedding_v1_offline(st, txn, len(st.times_24h), 0)
            upsert_embedding(conn, args.embed_table, txn.user_id, txn.event_time, emb_after)

            processed += 1
            if processed % args.commit_every == 0:
                conn.commit()
                print(f"Committed {processed} rows...")

        conn.commit()

    print("Materialization complete.")


if __name__ == "__main__":
    main()