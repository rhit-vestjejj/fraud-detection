import os, time, math, json
from collections import defaultdict
from datetime import datetime
import numpy as np
import torch
from neo4j import GraphDatabase
from sklearn.model_selection import StratifiedShuffleSplit

NEO4J_URI  = os.getenv("NEO4J_URI",  "bolt://127.0.0.1:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASS", "cassandra25")
OUT_PATH   = os.getenv("OUT_PATH",   "graph_data.pt")

Q_NODES = """
MATCH (a:Account)
RETURN a.id AS id
"""

Q_EDGES = """
MATCH (s:Account)-[t:TRANSFER]->(r:Account)
RETURN s.id AS src, r.id AS dst,
       toFloat(t.amount) AS amount,
       t.timestamp AS ts_str,
       coalesce(t.fraud,0) AS fraud
"""

def parse_ts(ts_str: str) -> int:
    dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
    return int(dt.timestamp())

def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    with driver.session() as ses:
        id2idx = {}
        for i, r in enumerate(ses.run(Q_NODES)):
            id2idx[r["id"]] = i
        N = len(id2idx)
        if N == 0:
            raise RuntimeError("No :Account nodes found.")

        src_idx, dst_idx = [], []
        amounts, ts_secs, labels = [], [], []
        for r in ses.run(Q_EDGES):
            s = id2idx.get(r["src"]); d = id2idx.get(r["dst"])
            if s is None or d is None: 
                continue
            src_idx.append(s)
            dst_idx.append(d)
            amounts.append(float(r["amount"] or 0.0))
            ts_secs.append(parse_ts(r["ts_str"]))
            labels.append(int(r["fraud"] or 0))

    E = len(src_idx)
    if E == 0:
        raise RuntimeError("No TRANSFER edges found.")

    out_deg = np.zeros(N, dtype=np.int32)
    in_deg  = np.zeros(N, dtype=np.int32)
    out_tx  = np.zeros(N, dtype=np.int32)
    in_tx   = np.zeros(N, dtype=np.int32)
    amt_out = np.zeros(N, dtype=np.float32)
    amt_in  = np.zeros(N, dtype=np.float32)

    out_neighbors = defaultdict(set)
    in_neighbors  = defaultdict(set)
    for s,d,a in zip(src_idx, dst_idx, amounts):
        out_neighbors[s].add(d)
        in_neighbors[d].add(s)
        out_tx[s] += 1
        in_tx[d]  += 1
        amt_out[s] += a
        amt_in[d]  += a
    for i in range(N):
        out_deg[i] = len(out_neighbors[i])
        in_deg[i]  = len(in_neighbors[i])

    deg     = out_deg + in_deg
    tx_cnt  = out_tx + in_tx
    amt_sum = amt_out + amt_in

    avg_out = np.divide(amt_out, np.maximum(out_tx, 1), where=(np.maximum(out_tx,1)>0)).astype(np.float32)
    avg_in  = np.divide(amt_in,  np.maximum(in_tx, 1), where=(np.maximum(in_tx,1)>0)).astype(np.float32)

    node_feat = np.stack([
        out_deg.astype(np.float32),
        in_deg.astype(np.float32),
        deg.astype(np.float32),
        out_tx.astype(np.float32),
        in_tx.astype(np.float32),
        tx_cnt.astype(np.float32),
        amt_out.astype(np.float32),
        amt_in.astype(np.float32),
        amt_sum.astype(np.float32),
        avg_out, avg_in
    ], axis=1)  # [N, 11]

    nf_mean = node_feat.mean(axis=0)
    nf_std  = node_feat.std(axis=0) + 1e-6
    node_feat = (node_feat - nf_mean) / nf_std

    edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)       

    ts_min = float(min(ts_secs))
    ts_range = float(max(ts_secs) - ts_min) or 1.0
    ts_norm = [(t - ts_min)/ts_range for t in ts_secs]
    edge_attr = torch.tensor(np.stack([amounts, ts_norm], axis=1), dtype=torch.float32)  

    edge_y = torch.tensor(labels, dtype=torch.long)  

    y_np = np.array(labels)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(sss1.split(np.zeros(E), y_np))
    y_temp = y_np[temp_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_sub, test_sub = next(sss2.split(np.zeros_like(y_temp), y_temp))
    val_idx  = temp_idx[val_sub]
    test_idx = temp_idx[test_sub]

    train_mask = np.zeros(E, dtype=bool); train_mask[train_idx] = True
    val_mask   = np.zeros(E, dtype=bool); val_mask[val_idx]     = True
    test_mask  = np.zeros(E, dtype=bool); test_mask[test_idx]   = True

    torch.save({
        "node_feat": torch.tensor(node_feat, dtype=torch.float32),
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "edge_y": edge_y,
        "train_mask": torch.tensor(train_mask),
        "val_mask": torch.tensor(val_mask),
        "test_mask": torch.tensor(test_mask),
        "id2idx": id2idx,
        "stats": {
            "nf_mean": nf_mean.tolist(),
            "nf_std": nf_std.tolist(),
            "ts_min": ts_min,
            "ts_range": ts_range,
        }
    }, OUT_PATH)
    print(f"Saved {OUT_PATH}  | Nodes: {N}  Edges: {E}")

if __name__ == "__main__":
    main()
