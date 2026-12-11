import os, csv
from datetime import datetime
from neo4j import GraphDatabase

NEO4J_URI  = os.getenv("NEO4J_URI",  "bolt://127.0.0.1:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASS", "cassandra25")
K          = int(os.getenv("HISTORY_K", "10"))
MIN_PRIOR  = int(os.getenv("MIN_PRIOR", "1"))
BIDIR      = int(os.getenv("BIDIR", "0"))   # 0 or 1
CSV_OUT    = os.getenv("CSV_OUT", "tx_features.csv")

BASE_TX_QUERY = """
MATCH (s:Account)-[t:TRANSFER]->(r:Account)
RETURN t.txId AS txId,
       t.timestamp AS timestamp,
       toFloat(t.amount) AS amount,
       coalesce(t.fraud,0) AS fraud,
       s.id AS src,
       r.id AS dst
ORDER BY datetime(replace(t.timestamp,' ','T'))
"""

A_OUT = """
MATCH (a:Account {id:$id})-[t:TRANSFER]->(peer:Account)
WHERE datetime(replace(t.timestamp,' ','T')) < datetime(replace($ts,' ','T'))
RETURN t.txId AS txId, t.timestamp AS timestamp, toFloat(t.amount) AS amount,
       a.id AS Sender, peer.id AS Receiver, 0.0 AS fraud_score
ORDER BY datetime(replace(t.timestamp,' ','T')) DESC
LIMIT $K
"""

A_IN = """
MATCH (peer:Account)-[t:TRANSFER]->(a:Account {id:$id})
WHERE datetime(replace(t.timestamp,' ','T')) < datetime(replace($ts,' ','T'))
RETURN t.txId AS txId, t.timestamp AS timestamp, toFloat(t.amount) AS amount,
       peer.id AS Sender, a.id AS Receiver, 0.0 AS fraud_score
ORDER BY datetime(replace(t.timestamp,' ','T')) DESC
LIMIT $K
"""

B_IN = """
MATCH (peer:Account)-[t:TRANSFER]->(b:Account {id:$id})
WHERE datetime(replace(t.timestamp,' ','T')) < datetime(replace($ts,' ','T'))
RETURN t.txId AS txId, t.timestamp AS timestamp, toFloat(t.amount) AS amount,
       peer.id AS Sender, b.id AS Receiver, 0.0 AS fraud_score
ORDER BY datetime(replace(t.timestamp,' ','T')) DESC
LIMIT $K
"""

B_OUT = """
MATCH (b:Account {id:$id})-[t:TRANSFER]->(peer:Account)
WHERE datetime(replace(t.timestamp,' ','T')) < datetime(replace($ts,' ','T'))
RETURN t.txId AS txId, t.timestamp AS timestamp, toFloat(t.amount) AS amount,
       b.id AS Sender, peer.id AS Receiver, 0.0 AS fraud_score
ORDER BY datetime(replace(t.timestamp,' ','T')) DESC
LIMIT $K
"""

def parse_ts(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")

def pack_lastK(txns, ref: datetime, K: int):
    out = []
    for i in range(K):
        if i < len(txns):
            t = txns[i]
            amt = float(t["amount"])
            gap = max(0, int((ref - parse_ts(t["timestamp"])).total_seconds()))
            fs  = float(t.get("fraud_score", 0.0))
        else:
            amt, gap, fs = 0.0, 0, 0.0
        out.append((amt, gap, fs))
    return out

def fetch_histories(session, party_id: str, ts: str, role: str):
    if BIDIR == 0:
        if role == 'A':
            rows = [dict(r) for r in session.run(A_OUT, {"id": party_id, "ts": ts, "K": K})]
        else:
            rows = [dict(r) for r in session.run(B_IN,  {"id": party_id, "ts": ts, "K": K})]
        return rows, len(rows)
    else:
        a = [dict(r) for r in session.run(A_OUT if role=='A' else B_OUT, {"id": party_id, "ts": ts, "K": K})]
        b = [dict(r) for r in session.run(A_IN  if role=='A' else B_IN,  {"id": party_id, "ts": ts, "K": K})]
        merged = a + b
        merged.sort(key=lambda r: parse_ts(r["timestamp"]), reverse=True)
        return merged[:K], len(merged)

def make_row(base_tx, s_hist, r_hist):
    ref = parse_ts(base_tx["timestamp"])
    sK  = pack_lastK(s_hist, ref, K)
    rK  = pack_lastK(r_hist, ref, K)
    row = {
        "txId": base_tx["txId"],
        "timestamp": base_tx["timestamp"],
        "amount": float(base_tx["amount"]),
        "fraud": int(base_tx["fraud"]),
        "hour": ref.hour,
        "dow":  ref.weekday(),
        "A_id": base_tx["src"],
        "B_id": base_tx["dst"],
    }
    for i,(amt,gap,fs) in enumerate(sK, start=1):
        row[f"s_last{i}_amount"]    = amt
        row[f"s_last{i}_gap_s"]     = gap
        row[f"s_last{i}_fraud_scr"] = fs
    for i,(amt,gap,fs) in enumerate(rK, start=1):
        row[f"r_last{i}_amount"]    = amt
        row[f"r_last{i}_gap_s"]     = gap
        row[f"r_last{i}_fraud_scr"] = fs
    return row

def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    with driver.session() as ses, open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        base = [dict(r) for r in ses.run(BASE_TX_QUERY)]
        writer = None
        kept = 0
        for idx, tx in enumerate(base, 1):
            s_hist, s_cnt = fetch_histories(ses, tx["src"], tx["timestamp"], role='A')
            r_hist, r_cnt = fetch_histories(ses, tx["dst"], tx["timestamp"], role='B')

            if (s_cnt + r_cnt) < MIN_PRIOR:
                continue

            row = make_row(tx, s_hist, r_hist)

            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)
            kept += 1

            if idx % 1000 == 0:
                print(f"Scanned {idx} base txs | kept {kept} rows...")

    print(f"Done → {CSV_OUT}")

if __name__ == "__main__":
    main()
