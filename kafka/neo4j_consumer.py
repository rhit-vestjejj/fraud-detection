import json
import logging
import signal
import sys
import time
from typing import Dict, Any, List, Tuple
from pathlib import Path
from datetime import datetime

import torch
import pandas as pd
from joblib import load as joblib_load
from kafka import KafkaConsumer
from kafka.errors import KafkaError
from neo4j import GraphDatabase, basic_auth

KAFKA_BROKER = "127.0.0.1:29092"
KAFKA_TOPIC = "transactions"
KAFKA_GROUP_ID = "neo4j-writer"

NEO4J_URI = "bolt://localhost:7688"
NEO4J_USER = "neo4j"
NEO4J_PASS = "cassandra25"

BATCH_SIZE = 200
POLL_TIMEOUT_MS = 1000 

_THIS = Path(__file__).resolve()
PROJECT_ROOT = _THIS.parent.parent      
API_DIR = PROJECT_ROOT / "api"

GRAPH_PACK_PATH = str(API_DIR / "graph_data.pt")
MODEL_WEIGHTS   = str(API_DIR / "edge_gnn.pt")
MODEL_META_JSON = str(API_DIR / "edge_gnn.meta.json")
XGB_MODEL_PATH  = str(API_DIR / "tx_model.joblib")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("neo4j-consumer")

_running = True
def _shutdown(signum, frame):
    global _running
    log.info("Received signal %s, shutting down gracefully...", signum)
    _running = False

for _sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(_sig, _shutdown)

NEO4J_UPSERT_QUERY = """
UNWIND $events AS e
MERGE (src:Account {id: e.source})
MERGE (dst:Account {id: e.dest})
MERGE (src)-[t:TRANSFER {txId: e.txId}]->(dst)
ON CREATE SET
  t.amount            = e.amount,
  t.timestamp         = e.timestamp,
  t.fraud             = e.fraud,
  t.fraud_score_graph = e.fraud_score_graph,
  t.fraud_score_xgb   = e.fraud_score_xgb,
  t.fraud_pred        = e.fraud_pred
ON MATCH SET
  t.amount            = e.amount,
  t.timestamp         = e.timestamp,
  t.fraud             = e.fraud,
  t.fraud_score_graph = e.fraud_score_graph,
  t.fraud_score_xgb   = e.fraud_score_xgb,
  t.fraud_pred        = e.fraud_pred
"""

def build_consumer() -> KafkaConsumer:
    return KafkaConsumer(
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

def build_driver_with_retry(retry_delay: float = 2.0):
    while _running:
        try:
            driver = GraphDatabase.driver(NEO4J_URI, auth=basic_auth(NEO4J_USER, NEO4J_PASS))
            with driver.session() as sess:
                sess.run("RETURN 1").consume()
            log.info("Connected to Neo4j at %s", NEO4J_URI)
            return driver
        except Exception as e:
            log.warning("Neo4j unavailable (%s). Retrying in %.1fs...", e, retry_delay)
            time.sleep(retry_delay)
    sys.exit(0)

def _normalize_ts(ts: str) -> str:
    if not ts:
        return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    fmts = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%m/%d/%Y %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S.%f",
    ]
    for f in fmts:
        try:
            return datetime.strptime(ts, f).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            pass
    return ts[:19].replace("T", " ")

def _to_epoch_s(ts_str: str) -> int:
    s = _normalize_ts(ts_str)
    return int(datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp())

def _load_gnn():
    import json as _json
    pack = torch.load(GRAPH_PACK_PATH, map_location="cpu")
    x          = pack["node_feat"]
    id2idx     = pack["id2idx"]
    stats      = pack["stats"]

    with open(MODEL_META_JSON, "r") as f:
        meta = _json.load(f)
    in_dim = int(meta["in_dim"])
    hidden = int(meta["hidden"])
    layers = int(meta["layers"])
    edge_attr_dim = int(meta["edge_attr_dim"])

    import torch.nn as nn
    import torch.nn.functional as Ffunc
    from torch_geometric.nn import SAGEConv

    class EdgeGNN(nn.Module):
        def __init__(self, in_dim, hidden, layers, edge_attr_dim):
            super().__init__()
            self.convs = nn.ModuleList()
            self.bns   = nn.ModuleList()
            for i in range(layers):
                in_ch = in_dim if i == 0 else hidden
                self.convs.append(SAGEConv(in_ch, hidden))
                self.bns.append(nn.BatchNorm1d(hidden))
            self.pred = nn.Sequential(
                nn.Linear(2 * hidden + edge_attr_dim, 2 * hidden),
                nn.ReLU(),
                nn.Linear(2 * hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1)
            )

        def encode(self, x, edge_index):
            h = x
            for conv, bn in zip(self.convs, self.bns):
                h = conv(h, edge_index)
                h = bn(h)
                h = torch.relu(h)
                h = Ffunc.dropout(h, p=0.2, training=self.training)
            return h

        def forward(self, x, edge_index, edge_attr):
            u, v = edge_index
            h = self.encode(x, edge_index)
            z = torch.cat([h[u], h[v], edge_attr], dim=1)
            return self.pred(z).squeeze(-1)

    model = EdgeGNN(in_dim, hidden, layers, edge_attr_dim)
    state_dict = torch.load(MODEL_WEIGHTS, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    def score_event(src_id: str, dst_id: str, amount: float, ts_str: str) -> float:
        if src_id not in id2idx or dst_id not in id2idx:
            return 0.5
        u = id2idx[src_id]; v = id2idx[dst_id]
        ts_min = float(stats["ts_min"]); ts_range = float(stats["ts_range"]) or 1.0
        ts_sec = _to_epoch_s(ts_str)
        ts_norm = (ts_sec - ts_min) / ts_range
        edge_attr = torch.tensor([[float(amount), float(ts_norm)]], dtype=torch.float32)
        edge_index = torch.tensor([[u], [v]], dtype=torch.long)
        with torch.no_grad():
            logit = model(x, edge_index, edge_attr)
            return float(torch.sigmoid(logit).item())
    return score_event

try:
    SCORE_GNN = _load_gnn()
    log.info("Loaded Graph GNN scorer.")
except Exception as e:
    SCORE_GNN = None
    log.warning("GNN scorer not available (%s). Will use 0.5 fallback.", e)

def _load_xgb() -> Tuple[Any, List[str]]:
    """
    Supports:
      - raw estimator/pipeline saved directly
      - dict artifacts: {"model": <pipe/est>, "feature_names": [...]} or similar
    Recognized keys:
      model / pipeline / clf / estimator
      feature_names / features / feature_order / columns
    """
    obj = joblib_load(XGB_MODEL_PATH)
    meta = obj if isinstance(obj, dict) else {}
    model = obj
    if isinstance(obj, dict):
        chosen = None
        for k in ("model", "pipeline", "clf", "estimator"):
            if k in obj and obj[k] is not None:
                chosen = obj[k]
                break
        if chosen is None:
            raise ValueError("Joblib dict missing a model under keys: model/pipeline/clf/estimator")
        model = chosen
    cols: List[str] = []
    for k in ("feature_names", "features", "feature_order", "columns"):
        if k in meta and meta[k] is not None:
            cols = list(meta[k])
            break
    if not cols:
        cols = list(getattr(model, "feature_names_in_", []))
    return model, cols

try:
    XGB_MODEL, XGB_FEATURES = _load_xgb()
    log.info("Loaded XGBoost model. Feature count=%s", len(XGB_FEATURES) if XGB_FEATURES else "N/A")
except Exception as e:
    XGB_MODEL, XGB_FEATURES = None, []
    log.warning("XGBoost model not available (%s). Will use 0.5 fallback.", e)

K = 10
Q_SRC_HISTORY = """
MATCH (a:Account {id:$id})-[t:TRANSFER]->(:Account)
WHERE datetime(replace(t.timestamp,' ','T')) < datetime(replace($ts,' ','T'))
RETURN toFloat(t.amount) AS amount,
       toFloat(datetime(replace($ts,' ','T')).epochSeconds - datetime(replace(t.timestamp,' ','T')).epochSeconds) AS gap_s,
       coalesce(t.fraud_score, 0.0) AS fraud_scr
ORDER BY t.timestamp DESC
LIMIT $K
"""

Q_DST_HISTORY = """
MATCH (:Account)-[t:TRANSFER]->(b:Account {id:$id})
WHERE datetime(replace(t.timestamp,' ','T')) < datetime(replace($ts,' ','T'))
RETURN toFloat(t.amount) AS amount,
       toFloat(datetime(replace($ts,' ','T')).epochSeconds - datetime(replace(t.timestamp,' ','T')).epochSeconds) AS gap_s,
       coalesce(t.fraud_score, 0.0) AS fraud_scr
ORDER BY t.timestamp DESC
LIMIT $K
"""

def _as_seconds(v):
    try:
        from neo4j.time import Duration
    except Exception:
        Duration = ()
    if isinstance(v, (int, float)):
        return float(v)
    sec = getattr(v, "seconds", None)
    if sec is not None:
        return float(sec)
    try:
        return float(v.total_seconds())
    except Exception:
        return 0.0

def _pad_hist(rows: List[Dict[str, Any]], prefix: str) -> Dict[str, Any]:
    feats = {}
    for i in range(K):
        if i < len(rows):
            r = rows[i]
            feats[f"{prefix}_last{i+1}_amount"] = float(r.get("amount", 0.0) or 0.0)
            feats[f"{prefix}_last{i+1}_gap_s"]  = _as_seconds(r.get("gap_s"))
            feats[f"{prefix}_last{i+1}_fraud_scr"] = float(r.get("fraud_scr", 0.0) or 0.0)
        else:
            feats[f"{prefix}_last{i+1}_amount"] = 0.0
            feats[f"{prefix}_last{i+1}_gap_s"]  = 0.0
            feats[f"{prefix}_last{i+1}_fraud_scr"] = 0.0
    return feats

def _build_xgb_row(sess, txid: str, source: str, dest: str, amount: float, ts_str: str) -> Dict[str, Any]:
    ts_norm = _normalize_ts(ts_str)
    dt = datetime.strptime(ts_norm, "%Y-%m-%d %H:%M:%S")
    base = {
        "txId": txid,
        "timestamp": ts_norm,
        "amount": float(amount),
        "fraud": 0,  # unknown online
        "hour": dt.hour,
        "dow": dt.weekday(),
        "A_id": source,
        "B_id": dest,
    }
    src_rows = [dict(r) for r in sess.run(Q_SRC_HISTORY, {"id": source, "ts": ts_norm, "K": K})]
    dst_rows = [dict(r) for r in sess.run(Q_DST_HISTORY, {"id": dest,   "ts": ts_norm, "K": K})]
    base.update(_pad_hist(src_rows, "s"))
    base.update(_pad_hist(dst_rows, "r"))
    return base

def _align_features(df: pd.DataFrame, expected: List[str]) -> pd.DataFrame:
    if not expected:
        return df
    for col in expected:
        if col not in df.columns:
            df[col] = 0.0
    return df[expected]

def _xgb_score(sess, txid: str, source: str, dest: str, amount: float, ts_str: str) -> float:
    if XGB_MODEL is None:
        return 0.5
    row = _build_xgb_row(sess, txid, source, dest, amount, ts_str)
    df = pd.DataFrame([row])
    df = _align_features(df, XGB_FEATURES)
    try:
        proba = XGB_MODEL.predict_proba(df)[:, 1]
        return float(proba[0])
    except Exception:
        pred = XGB_MODEL.predict(df)
        val = float(pred[0])
        return max(0.0, min(1.0, val))

def _get_any(d: Dict[str, Any], *, names: List[str], required: bool = True):
    for n in names:
        if n in d:
            return d[n]
    if required:
        raise KeyError(f"Missing required key (tried {names})")
    return None

def to_event(record_value: Dict[str, Any], sess) -> Dict[str, Any]:
    txid = str(_get_any(record_value, names=["transactionId"]))
    source = str(_get_any(record_value, names=["sourceAccountId", "sourseAccountId"]))
    dest   = str(_get_any(record_value, names=["destAccountId"]))
    amount = float(_get_any(record_value, names=["amount", "ammount"]))
    ts_in  = str(_get_any(record_value, names=["timestamp"]))
    ts_out = _normalize_ts(ts_in)
    fraud  = int(record_value.get("fraud", 0))

    graph_score = 0.5
    if SCORE_GNN is not None:
        try:
            graph_score = SCORE_GNN(source, dest, amount, ts_out)
        except Exception as e:
            log.warning("GNN score failed for %s: %s", txid, e)

    try:
        xgb_score = _xgb_score(sess, txid, source, dest, amount, ts_out)
    except Exception as e:
        log.warning("XGB score failed for %s: %s", txid, e)
        xgb_score = 0.5

    avg_score = (graph_score + xgb_score) / 2.0
    fraud_pred = 1 if avg_score >= 0.5 else 0

    return {
        "txId": txid,
        "source": source,
        "dest": dest,
        "amount": amount,
        "timestamp": ts_out,
        "fraud": fraud,
        "fraud_score_graph": float(graph_score),
        "fraud_score_xgb": float(xgb_score),
        "fraud_pred": int(fraud_pred),
    }

def write_batch(driver, batch: List[Dict[str, Any]]):
    if not batch:
        return
    with driver.session() as session:
        session.execute_write(lambda tx: tx.run(NEO4J_UPSERT_QUERY, events=batch).consume())

def main():
    consumer = None
    driver = None
    try:
        consumer = build_consumer()
        log.info("Connected to Kafka at %s; subscribed to topic '%s'", KAFKA_BROKER, KAFKA_TOPIC)
        driver = build_driver_with_retry()

        pending_events: List[Dict[str, Any]] = []

        while _running:
            try:
                records = consumer.poll(timeout_ms=POLL_TIMEOUT_MS, max_records=BATCH_SIZE)
            except KafkaError as ke:
                log.error("Kafka poll error: %s", ke)
                time.sleep(1.0)
                continue

            empty_poll = True
            with driver.session() as read_sess:
                for tp, msgs in records.items():
                    if not msgs:
                        continue
                    empty_poll = False
                    for msg in msgs:
                        try:
                            event = to_event(msg.value, read_sess)
                            pending_events.append(event)
                        except ValueError as ve:
                            log.warning("Skipping bad message at %s:%s offset %s: %s",
                                        tp.topic, tp.partition, msg.offset, ve)

            if pending_events and (len(pending_events) >= BATCH_SIZE or empty_poll):
                try:
                    write_batch(driver, pending_events)
                    consumer.commit()
                    log.info("Wrote %d events to Neo4j and committed offsets.", len(pending_events))
                    pending_events.clear()
                except Exception as e:
                    log.error("Neo4j write failed; will retry next loop. Error: %s", e)
                    time.sleep(1.0)

        if pending_events:
            try:
                write_batch(driver, pending_events)
                consumer.commit()
                log.info("Final flush: wrote %d events and committed offsets.", len(pending_events))
            except Exception as e:
                log.error("Final flush failed: %s", e)

    finally:
        try:
            if consumer is not None:
                consumer.close()
        except Exception:
            pass
        try:
            if driver is not None:
                driver.close()
        except Exception:
            pass
        log.info("Shutdown complete.")

if __name__ == "__main__":
    main()
