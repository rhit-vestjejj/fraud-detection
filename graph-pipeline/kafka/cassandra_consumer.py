import os
import sys
import time
import json
import signal
import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, Optional, Tuple

from kafka import KafkaConsumer
from kafka.errors import KafkaError

from cassandra.cluster import Cluster, ExecutionProfile, EXEC_PROFILE_DEFAULT
from cassandra.policies import DCAwareRoundRobinPolicy
from cassandra.query import PreparedStatement
from cassandra import ConsistencyLevel
from cassandra.concurrent import execute_concurrent_with_args

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
log = logging.getLogger("kafka-to-cassandra")

def _lib_versions():
    try:
        import kafka as _k
        import cassandra as _c
        return getattr(_k, "__version__", "unknown"), getattr(_c, "__version__", "unknown")
    except Exception:
        return "unknown", "unknown"

kafka_ver, cass_ver = _lib_versions()
log.info(f"Starting consumer. kafka-python={kafka_ver}, cassandra-driver={cass_ver}, LOG_LEVEL={LOG_LEVEL}")

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "127.0.0.1:29092")
KAFKA_TOPIC     = os.getenv("KAFKA_TOPIC", "transactions")
KAFKA_GROUP_ID  = os.getenv("KAFKA_GROUP_ID", "cassandra-writer")
BATCH_SIZE      = int(os.getenv("BATCH_SIZE", "500"))

CASSANDRA_HOSTS = os.getenv("CASSANDRA_HOSTS", "127.0.0.1").split(",")  
CASSANDRA_DC    = os.getenv("CASSANDRA_DC", "datacenter1")
KEYSPACE        = os.getenv("KEYSPACE", "eventdata")
TABLE           = os.getenv("TABLE", "event_log")

DROP_EVENTS_OLDER_THAN_HOURS = int(os.getenv("DROP_EVENTS_OLDER_THAN_HOURS", "0"))

stop_requested = False

def _signal_handler(sig, frame):
    global stop_requested
    log.info("Shutdown signal received, finishing current batch then exiting...")
    stop_requested = True

for s in (signal.SIGINT, signal.SIGTERM):
    signal.signal(s, _signal_handler)


def _to_naive_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(timezone.utc).replace(tzinfo=None)

def _parse_timestamp(ts_raw: Any) -> Optional[datetime]:
    if ts_raw is None:
        return None
    if isinstance(ts_raw, datetime):
        return _to_naive_utc(ts_raw)

    s = str(ts_raw).strip()
    if not s:
        return None

    try:
        dt = datetime.fromisoformat(s)
        return _to_naive_utc(dt)
    except Exception:
        pass

    try:
        dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        return _to_naive_utc(dt)
    except Exception:
        pass

    try:
        sec = float(s)
        dt = datetime.fromtimestamp(sec, tz=timezone.utc)
        return _to_naive_utc(dt)
    except Exception:
        return None

def parse_event(payload: Dict[str, Any]) -> Dict[str, Any]:
    txid = (
        payload.get("transactionId")
        or payload.get("transaction_id")
        or payload.get("transaction-id")
    )
    src = (
        payload.get("sourceAccountId")
        or payload.get("sourseAccountId")  # typo from CSV/producer
        or payload.get("source_account")
        or payload.get("source_account_id")
    )
    dst = (
        payload.get("destAccountId")
        or payload.get("destinationAccountId")
        or payload.get("dest_account_id")
        or payload.get("destination_account")
    )

    amt_raw = (
        payload.get("amount")
        or payload.get("ammount")
    )
    try:
        amount = float(amt_raw) if amt_raw is not None else None
    except Exception:
        amount = None

    fraud_raw = payload.get("fraud")
    if fraud_raw is None:
        fraud_raw = payload.get("is_fraud")
    try:
        is_fraud = bool(int(fraud_raw)) if fraud_raw is not None else None
    except Exception:
        if isinstance(fraud_raw, bool):
            is_fraud = fraud_raw
        elif isinstance(fraud_raw, str):
            is_fraud = fraud_raw.strip().lower() in ("1", "true", "t", "yes", "y")
        else:
            is_fraud = None

    ts = _parse_timestamp(payload.get("timestamp") or payload.get("ts"))

    ccn = payload.get("credit_card_number")

    return {
        "transaction_id": str(txid) if txid is not None else None,
        "ts": ts,
        "credit_card_number": str(ccn) if ccn is not None else None,
        "destination_account": str(dst) if dst is not None else None,
        "source_account": str(src) if src is not None else None,
        "amount": amount,
        "is_fraud": is_fraud,
    }

def build_cassandra():
    log.debug(f"Connecting to Cassandra hosts={CASSANDRA_HOSTS}, dc={CASSANDRA_DC}, keyspace={KEYSPACE}")
    profile = ExecutionProfile(
        load_balancing_policy=DCAwareRoundRobinPolicy(local_dc=CASSANDRA_DC),
        consistency_level=ConsistencyLevel.ONE,
    )
    cluster = Cluster(
        CASSANDRA_HOSTS,
        execution_profiles={EXEC_PROFILE_DEFAULT: profile}
    )
    session = cluster.connect()
    session.set_keyspace(KEYSPACE)

    insert_cql = f"""
        INSERT INTO {KEYSPACE}.{TABLE} (
            transaction_id, ts, credit_card_number, destination_account, source_account, amount, is_fraud
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
    """
    log.debug(f"Preparing statement: {insert_cql.strip()}")
    ps: PreparedStatement = session.prepare(insert_cql)
    return cluster, session, ps

def build_cassandra_with_retry(retry_delay: float = 2.0):
    while not stop_requested:
        try:
            cluster, session, ps = build_cassandra()
            session.execute("SELECT now() FROM system.local")
            log.info(f"Connected to Cassandra ({CASSANDRA_HOSTS}) and keyspace '{KEYSPACE}'")
            return cluster, session, ps
        except Exception as e:
            log.warning(f"Cassandra unavailable ({e}). Retrying in {retry_delay:.1f}s...")
            time.sleep(retry_delay)
    sys.exit(0)

def run():
    log.debug(f"Creating KafkaConsumer bootstrap={KAFKA_BOOTSTRAP} topic={KAFKA_TOPIC} group={KAFKA_GROUP_ID}")
    consumer = KafkaConsumer(
        KAFKA_TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP,
        group_id=KAFKA_GROUP_ID,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        key_deserializer=lambda k: k.decode("utf-8") if k else None,
        max_poll_records=BATCH_SIZE,
        consumer_timeout_ms=1000,  # allows loop to exit on stop_requested
    )

    cluster, session, prepared = build_cassandra_with_retry()
    log.info(f"Connected to Cassandra ({CASSANDRA_HOSTS}) and subscribed to {KAFKA_TOPIC}")

    try:
        while not stop_requested:
            records = consumer.poll(timeout_ms=1000, max_records=BATCH_SIZE)
            if not records:
                continue

            args = []
            total_msgs = 0

            for tp, msgs in records.items():
                total_msgs += len(msgs)
                for m in msgs:
                    try:
                        event = parse_event(m.value)
                        txid = event.get("transaction_id")
                        if not txid:
                            log.warning("Skipping message with missing transaction_id")
                            continue

                        if DROP_EVENTS_OLDER_THAN_HOURS and event["ts"] is not None:
                            if datetime.utcnow() - event["ts"] > timedelta(hours=DROP_EVENTS_OLDER_THAN_HOURS):
                                log.warning(
                                    f"Skipping stale event {txid} "
                                    f"(evt_ts={event['ts']}, drop_threshold={DROP_EVENTS_OLDER_THAN_HOURS}h)"
                                )
                                continue

                        args.append((
                            event["transaction_id"],
                            event["ts"],  # None allowed if ts column is nullable
                            event["credit_card_number"],
                            event["destination_account"],
                            event["source_account"],
                            event["amount"],
                            event["is_fraud"],
                        ))

                    except Exception as ex:
                        log.exception(f"Failed to parse/process message at {tp} offset {m.offset}: {ex}")

            if not args:
                continue

            log.debug(f"Writing {len(args)} / polled {total_msgs} rows to Cassandra with concurrency=64")
            results = execute_concurrent_with_args(
                session, prepared, args, concurrency=64, raise_on_first_error=False
            )

            failed = 0
            for (success, res) in results:
                if not success:
                    failed += 1

            if failed:
                log.error(f"Batch had {failed}/{len(args)} failed inserts. Offsets NOT committed.")
                continue

            try:
                consumer.commit()  # commit current position for all assigned partitions
                log.info(f"Wrote {len(args)} rows to Cassandra and committed offsets.")
            except Exception as e:
                log.exception(f"Commit failed: {e}")
                continue

    except KafkaError as ke:
        log.exception(f"Kafka error: {ke}")
        raise
    except Exception as e:
        log.exception(f"Unhandled error: {e}")
        raise
    finally:
        try:
            consumer.close()
        except Exception:
            pass
        try:
            cluster.shutdown()
        except Exception:
            pass
        log.info("Consumer stopped cleanly.")

if __name__ == "__main__":
    run()
