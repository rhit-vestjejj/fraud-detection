import json
import logging
import signal
import sys
import time
from typing import Dict, Any, List

from kafka import KafkaConsumer
from kafka.errors import KafkaError

from pymongo import MongoClient
from pymongo import errors as pymongo_errors

KAFKA_BROKER = "127.0.0.1:29092"
KAFKA_TOPIC = "transactions"
KAFKA_GROUP_ID = "mongo-writer"

MONGO_URI = "mongodb://root:cassandra25@127.0.0.1:27018/?authSource=admin"
MONGO_DB = "fraud"
MONGO_COLLECTION = "transactions"

BATCH_SIZE = 200
POLL_TIMEOUT_MS = 1000 

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("mongo-consumer")

_running = True


def _shutdown(signum, frame):
    global _running
    log.info("Received signal %s, shutting down gracefully...", signum)
    _running = False


for _sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(_sig, _shutdown)


def build_consumer() -> KafkaConsumer:
    consumer = KafkaConsumer(
        KAFKA_TOPIC,
        bootstrap_servers=[KAFKA_BROKER],
        group_id=KAFKA_GROUP_ID,
        enable_auto_commit=False,               
        auto_offset_reset="earliest",
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        key_deserializer=lambda v: v.decode("utf-8") if v is not None else None,
        consumer_timeout_ms=10_000,             
        max_poll_records=BATCH_SIZE,            
    )
    return consumer


def build_mongo_with_retry(retry_delay: float = 2.0):
    while _running:
        try:
            client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=1500)
            client.admin.command("ping")
            db = client[MONGO_DB]
            coll = db[MONGO_COLLECTION]
            log.info("Connected to MongoDB at %s (db=%s, coll=%s)", MONGO_URI, MONGO_DB, MONGO_COLLECTION)
            return client, coll
        except Exception as e:
            log.warning("MongoDB unavailable (%s). Retrying in %.1fs...", e, retry_delay)
            time.sleep(retry_delay)
    sys.exit(0)


def to_event(record_value: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return {
            "_id": str(record_value["transactionId"]),  
            "txId": str(record_value["transactionId"]),
            "sourceAccountId": str(record_value["sourceAccountId"]),
            "destAccountId": str(record_value["destAccountId"]),
            "amount": float(record_value["amount"]),
            "timestamp": str(record_value["timestamp"]),  
            "fraud": int(record_value.get("fraud", 0)),
        }
    except Exception as e:
        raise ValueError(f"Bad message schema: {e}; value={record_value!r}") from e


def write_batch(coll, batch: List[Dict[str, Any]]):
    if not batch:
        return

    try:
        result = coll.insert_many(batch, ordered=False)
        inserted = len(result.inserted_ids)
        log.debug("Mongo insert_many inserted=%d", inserted)
    except pymongo_errors.BulkWriteError as bwe:
        write_errors = bwe.details.get("writeErrors", [])
        dup_errors = sum(1 for err in write_errors if err.get("code") == 11000)
        non_dup_errors = [err for err in write_errors if err.get("code") != 11000]
        if non_dup_errors:
            raise
        else:
            log.info(
                "Batch contained %d duplicate(s); treating as success and continuing.",
                dup_errors,
            )


def main():
    consumer = None
    client = None
    coll = None
    try:
        consumer = build_consumer()
        log.info("Connected to Kafka at %s; subscribed to topic '%s'", KAFKA_BROKER, KAFKA_TOPIC)

        client, coll = build_mongo_with_retry()

        pending_docs: List[Dict[str, Any]] = []
        pending_tp_offsets = {} 

        while _running:
            try:
                records = consumer.poll(timeout_ms=POLL_TIMEOUT_MS, max_records=BATCH_SIZE)
            except KafkaError as ke:
                log.error("Kafka poll error: %s", ke)
                time.sleep(1.0)
                continue

            empty_poll = True
            for tp, msgs in records.items():
                if not msgs:
                    continue
                empty_poll = False

                for msg in msgs:
                    try:
                        doc = to_event(msg.value)
                        pending_docs.append(doc)
                        pending_tp_offsets[tp] = msg.offset
                    except ValueError as ve:
                        log.warning("Skipping bad message at %s:%s offset %s: %s",
                                    tp.topic, tp.partition, msg.offset, ve)

            if pending_docs and (len(pending_docs) >= BATCH_SIZE or empty_poll):
                try:
                    write_batch(coll, pending_docs)
                    consumer.commit()
                    log.info("Wrote %d documents to MongoDB and committed offsets.", len(pending_docs))
                    pending_docs.clear()
                    pending_tp_offsets.clear()
                except Exception as e:
                    log.error("Mongo write failed; will retry next loop. Error: %s", e)
                    time.sleep(1.0)

        if pending_docs:
            try:
                write_batch(coll, pending_docs)
                consumer.commit()
                log.info("Final flush: wrote %d documents and committed offsets.", len(pending_docs))
            except Exception as e:
                log.error("Final flush failed: %s", e)

    finally:
        try:
            if consumer is not None:
                consumer.close()
        except Exception:
            pass
        try:
            if client is not None:
                client.close()
        except Exception:
            pass
        log.info("Shutdown complete.")


if __name__ == "__main__":
    main()
