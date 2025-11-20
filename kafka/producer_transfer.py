
import os, sys, json, time
from datetime import datetime, timezone

import pandas as pd
from kafka import KafkaProducer
from kafka.errors import KafkaTimeoutError, KafkaError, NoBrokersAvailable

KAFKA_BROKER = "127.0.0.1:29092"
TOPIC = "transactions"
CSV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "fraudTrain_new.csv")

def die(msg, code=1):
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)

def main():
    print(f"[producer] CSV path: {CSV_PATH}", flush=True)
    if not os.path.isfile(CSV_PATH):
        die(f"CSV not found at {CSV_PATH}")

    print("[producer] Loading CSV…", flush=True)
    try:
        df = pd.read_csv(CSV_PATH)
    except Exception as e:
        die(f"Failed to read CSV: {e}")

    print(f"[producer] CSV loaded with {len(df)} rows and columns: {list(df.columns)}", flush=True)
    if len(df) == 0:
        die("CSV has 0 rows.")

    print(f"[producer] Connecting to Kafka at {KAFKA_BROKER}…", flush=True)
    try:
        producer = KafkaProducer(
            bootstrap_servers=[KAFKA_BROKER],
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            key_serializer=lambda v: v.encode("utf-8"),
            acks="all",
            linger_ms=0,
            request_timeout_ms=15000,
            retries=3,
        )
    except NoBrokersAvailable as e:
        die(f"Cannot connect to Kafka at {KAFKA_BROKER}: {e}")

    print(f"[producer] Checking topic '{TOPIC}' existence…", flush=True)
    parts = None
    try:
        for _ in range(10):
            parts = producer.partitions_for(TOPIC)
            if parts:
                break
            time.sleep(0.3)
    except Exception as e:
        die(f"Error while checking topic: {e}")
    if not parts:
        die(
            f"Topic '{TOPIC}' does not exist (or broker not responding).\n"
            "Create it with:\n"
            "  docker exec -it csse-kafka-1 kafka-topics --bootstrap-server localhost:9092 "
            f"--create --topic {TOPIC} --partitions 1 --replication-factor 1"
        )
    print(f"[producer] Topic '{TOPIC}' is present with partitions: {sorted(parts)}", flush=True)

    colmap = {
        "transactionId": "transactionId",
        "sourceAccountId": "sourceAccountId",
        "sourseAccountId": "sourceAccountId",
        "destAccountId": "destAccountId",
        "amount": "amount",
        "ammount": "amount",
        "timestamp": "timestamp",
        "fraud": "fraud",
    }

    print("[producer] Normalizing and sending… (sync sends; prints every 50 rows)", flush=True)
    sent = 0
    skipped = 0
    for i, row in df.iterrows():
        rec = {}
        for src, dst in colmap.items():
            if src in df.columns:
                rec[dst] = row[src]

        required = ("transactionId", "sourceAccountId", "destAccountId", "amount", "timestamp")
        if not all(k in rec and pd.notna(rec[k]) for k in required):
            skipped += 1
            continue

        try:
            rec["amount"] = float(rec["amount"])
        except Exception:
            skipped += 1
            continue

        ts = pd.to_datetime(str(rec["timestamp"]), utc=True, errors="coerce")
        rec["timestamp"] = ts.isoformat().replace("+00:00", "Z") if pd.notna(ts) else str(rec["timestamp"])

        if "fraud" in rec and pd.notna(rec["fraud"]):
            try:
                rec["fraud"] = int(rec["fraud"])
            except Exception:
                rec.pop("fraud", None)

        try:
            fut = producer.send(TOPIC, key=str(rec["transactionId"]), value=rec)
            fut.get(timeout=10)  
            sent += 1
            if sent % 50 == 0:
                print(f"[producer] Sent {sent} rows (skipped {skipped})…", flush=True)
        except (KafkaTimeoutError, KafkaError) as e:
            die(f"Kafka send failed at row {i}: {e}")

    producer.flush()
    print(f"Done. Sent {sent} rows (skipped {skipped}) to topic '{TOPIC}' via {KAFKA_BROKER}.", flush=True)

if __name__ == "__main__":
    main()
