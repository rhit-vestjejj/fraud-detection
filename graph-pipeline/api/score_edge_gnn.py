import os, json, torch
import numpy as np
from datetime import datetime

DATA_PATH = os.getenv("DATA_PATH", "graph_data.pt")
MODEL_IN  = os.getenv("MODEL_IN",  "edge_gnn.pt")

def _to_epoch(ts_str: str) -> int:
    return int(datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").timestamp())

def load_model_and_data():
    pack = torch.load(DATA_PATH, map_location="cpu")
    x          = pack["node_feat"]
    edge_index = pack["edge_index"]
    edge_attr  = pack["edge_attr"]
    id2idx     = pack["id2idx"]
    stats      = pack["stats"]

    ckpt = torch.load(MODEL_IN, map_location="cpu")
    in_dim = ckpt["in_dim"]; hidden = ckpt["hidden"]; layers = ckpt["layers"]
    edge_attr_dim = ckpt["edge_attr_dim"]

    from train_edge_gnn import EdgeGNN  
    model = EdgeGNN(in_dim, hidden, layers, edge_attr_dim)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, x, edge_index, edge_attr, id2idx, stats

def score_one(model, x, edge_index_full, id2idx, stats, src_id, dst_id, amount, ts_str):
    if src_id not in id2idx or dst_id not in id2idx:
        return 0.5
    u = id2idx[src_id]; v = id2idx[dst_id]

    edge_index = torch.tensor([[u],[v]], dtype=torch.long).repeat(1,1)  
    ts_sec = _to_epoch(ts_str)
    ts_min = stats["ts_min"]; ts_range = stats["ts_range"] or 1.0
    ts_norm = (ts_sec - ts_min) / ts_range
    eattr = torch.tensor([[float(amount), float(ts_norm)]], dtype=torch.float32)

    with torch.no_grad():
        logits = model(x, edge_index, eattr)
        prob = torch.sigmoid(logits).item()
    return float(prob)

if __name__ == "__main__":
    model, x, edge_index, edge_attr, id2idx, stats = load_model_and_data()
    p = score_one(model, x, edge_index, id2idx, stats,
                  src_id="Alice", dst_id="Bob",
                  amount=123.45, ts_str="2020-07-26 15:21:26")
    print("score:", p)
