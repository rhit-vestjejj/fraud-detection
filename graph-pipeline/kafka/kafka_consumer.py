import json, logging, time
from datetime import datetime, timezone
from typing import Dict, Any

from kafka import KafkaConsumer

from cassandra.cluster import Cluster, ExecutionProfile, EXEC_PROFILE_DEFAULT, NoHostAvailable
from cassandra.policies import DCAwareRoundRobinPolicy, TokenAwarePolicy
from cassandra import OperationTimedOut

from pymongo import MongoClient
from neo4j import GraphDatabase


KAFKA_BROKER = "127.0.0.1:29092"
KAFKA_TOPIC  = "transactions"
KAFKA_GROUP  = "fraud-consumers-host-v2"   

CASSANDRA_HOST = "127.0.0.1"               
CASSANDRA_PORT = 9042
CASS_KEYSPACE  = "eventdata"
CASS_TABLE     = "event_log"

MONGO_URI  = "mongodb://root:cassandra25@127.0.0.1:27018/?authSource=admin"
MONGO_DB   = "fraud_project"
MONGO_COL  = "accounts"

NEO4J_URI  = "bolt://127.0.0.1:7688"
NEO4J_USER = "neo4j"
NEO4J_PASS = "cassandra25"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("consumer")

def parse_ts(ts):
    if isinstance(ts, datetime): return ts
    if isinstance(ts, str):
        try: return datetime.fromisoformat(ts.replace("Z","+00:00"))
        except Exception: pass
    return datetime.now(timezone.utc)

def validate(tx: Dict[str, Any]):
    return [k for k in ("transactionId","sourceAccountId","destAccountId","amount","timestamp") if not tx.get(k)]

def init_cassandra(max_wait_sec: int = 600, backoff_sec: float = 2.0):
    exec_profile = ExecutionProfile(
        load_balancing_policy=TokenAwarePolicy(DCAwareRoundRobinPolicy(local_dc="datacenter1"))
    )
    start = time.time()
    attempt = 0
    while True:
        attempt += 1
        try:
            log.info("Cassandra connect attempt %d -> %s:%s", attempt, CASSANDRA_HOST, CASSANDRA_PORT)
            cluster = Cluster(
                contact_points=[CASSANDRA_HOST],
                port=CASSANDRA_PORT,
                execution_profiles={EXEC_PROFILE_DEFAULT: exec_profile},
                protocol_version=5,
            )
            sess = cluster.connect()
            log.info("Connected. Ensuring schema …")
            sess.execute(f"""
                CREATE KEYSPACE IF NOT EXISTS {CASS_KEYSPACE}
                WITH replication = {{'class':'SimpleStrategy','replication_factor':1}};
            """)
            sess.execute(f"""
                CREATE TABLE IF NOT EXISTS {CASS_KEYSPACE}.{CASS_TABLE} (
                    event_id uuid PRIMARY KEY,
                    event_type text,
                    event_ts timestamp,
                    payload text
                );
            """)
            insert_stmt = sess.prepare(f"""
                INSERT INTO {CASS_KEYSPACE}.{CASS_TABLE} (event_id, event_type, event_ts, payload)
                VALUES (uuid(), ?, ?, ?)
            """)
            log.info("Schema ready.")
            return cluster, sess, insert_stmt
        except (NoHostAvailable, OperationTimedOut, ConnectionRefusedError, OSError) as e:
            waited = time.time() - start
            log.warning("Cassandra not ready (%.0fs): %s: %s", waited, type(e).__name__, e)
            if waited >= max_wait_sec:
                log.error("Giving up after %.0fs", waited)
                raise
            time.sleep(backoff_sec)

def cass_log(sess, insert_stmt, event_type: str, payload: dict):
    sess.execute(insert_stmt, (event_type, parse_ts(payload.get("timestamp")), json.dumps(payload, separators=(",",":"))))

def init_mongo():
    client = MongoClient(MONGO_URI)
    db = client[MONGO_DB]
    return client, db, db[MONGO_COL]

def mongo_upsert(col, tx: Dict[str, Any]):
    amt = float(tx.get("amount", 0) or 0.0)
    ts  = tx.get("timestamp")
    src = tx.get("sourceAccountId")
    dst = tx.get("destAccountId")
    tid = tx.get("transactionId")
    if src:
        col.update_one({"_id": src},
            {"$set": {"lastTransactionTimestamp": ts},
             "$inc": {"transactionSummary.sentCount": 1, "transactionSummary.sentValue": amt},
             "$push": {"recentTransactions": {"$each": [{"transactionId": tid, "role": "SENT", "counterparty": dst, "amount": amt, "timestamp": ts}],
                                              "$sort": {"timestamp": -1}, "$slice": 10}},
             "$setOnInsert": {"transactionSummary": {"sentCount": 0, "sentValue": 0.0, "receivedCount": 0, "receivedValue": 0.0},
                              "accountStatus": "ACTIVE", "joinDate": ts}},
            upsert=True)
    if dst:
        col.update_one({"_id": dst},
            {"$set": {"lastTransactionTimestamp": ts},
             "$inc": {"transactionSummary.receivedCount": 1, "transactionSummary.receivedValue": amt},
             "$push": {"recentTransactions": {"$each": [{"transactionId": tid, "role": "RECEIVED", "counterparty": src, "amount": amt, "timestamp": ts}],
                                              "$sort": {"timestamp": -1}, "$slice": 10}},
             "$setOnInsert": {"transactionSummary": {"sentCount": 0, "sentValue": 0.0, "receivedCount": 0, "receivedValue": 0.0},
                              "accountStatus": "ACTIVE", "joinDate": ts}},
            upsert=True)

def init_neo4j():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    driver.verify_connectivity()
    return driver

def neo4j_transfer(session, tx: Dict[str, Any]):
    cy = """
    MERGE (src:Account {id:$src})
    MERGE (dst:Account {id:$dst})
    MERGE (src)-[t:TRANSFER {transactionId:$tid}]->(dst)
      ON CREATE SET t.amount = $amt, t.timestamp = $ts
      ON MATCH  SET t.amount = $amt, t.timestamp = $ts
    """
    session.run(cy, src=str(tx["sourceAccountId"]), dst=str(tx["destAccountId"]),
                tid=str(tx["transactionId"]), amt=float(tx["amount"]), ts=str(tx["timestamp"]))

def main():
    log.info("Starting consumer. Kafka=%s topic=%s", KAFKA_BROKER, KAFKA_TOPIC)

    cass_cluster, cass_sess, cass_insert = init_cassandra()
    log.info("Connected to Cassandra.")

    mongo_client, mongo_db, accounts_col = init_mongo()
    log.info("Connected to MongoDB.")

    neo_driver = init_neo4j()
    log.info("Connected to Neo4j.")

    consumer = KafkaConsumer(
        KAFKA_TOPIC,
        bootstrap_servers=[KAFKA_BROKER],
        group_id=KAFKA_GROUP,
        auto_offset_reset="earliest",
        enable_auto_commit=True,
        value_deserializer=lambda x: json.loads(x.decode("utf-8")),
        key_deserializer=lambda x: x.decode("utf-8") if x else None,
    )

    try:
        with neo_driver.session() as neo_sess:
            for msg in consumer:
                tx = msg.value
                missing = validate(tx)
                if missing:
                    log.error("Skipping invalid (missing %s): %s", missing, tx)
                    continue
                log.info("tx=%s src=%s dst=%s amt=%s", tx["transactionId"], tx["sourceAccountId"], tx["destAccountId"], tx["amount"])
                try: cass_log(cass_sess, cass_insert, "TRANSACTION_PARSED", tx)
                except Exception as e: log.exception("Cassandra write failed: %s", e); continue
                try: mongo_upsert(accounts_col, tx)
                except Exception as e: log.exception("Mongo update failed: %s", e); continue
                try: neo4j_transfer(neo_sess, tx)
                except Exception as e: log.exception("Neo4j write failed: %s", e); continue
    except KeyboardInterrupt:
        log.info("Shutting down…")
    finally:
        try: consumer.close()
        except: pass
        try: neo_driver.close()
        except: pass
        try: mongo_client.close()
        except: pass
        try: cass_cluster.shutdown()
        except: pass
        log.info("Closed all connections.")

if __name__ == "__main__":
    main()
