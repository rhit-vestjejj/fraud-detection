import os, csv, math
from neo4j import GraphDatabase

NEO4J_URI  = os.getenv("NEO4J_URI",  "bolt://127.0.0.1:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASS", "cassandra25")
GRAPH_OUT  = os.getenv("GRAPH_OUT",  "graph_edges.csv")
EMB_DIM    = 32

EDGE_QUERY = """
MATCH (s:Account)-[t:TRANSFER]->(r:Account)
RETURN t.txId AS txId, coalesce(t.fraud,0) AS fraud, s.id AS src, r.id AS dst
"""

NODE_QUERY = """
MATCH (a:Account)
RETURN a.id AS id, a.pr AS pr, a.deg AS deg, a.community AS comm, a.fastrp AS emb
"""

def pair_feats(s, r):
    es = (s.get("emb") or [])
    er = (r.get("emb") or [])
    es = (es + [0.0]*EMB_DIM)[:EMB_DIM]
    er = (er + [0.0]*EMB_DIM)[:EMB_DIM]

    had  = [es[i]*er[i] for i in range(EMB_DIM)]
    absd = [abs(es[i]-er[i]) for i in range(EMB_DIM)]
    dot  = sum(had)
    ns   = math.sqrt(sum(x*x for x in es)) or 1.0
    nr   = math.sqrt(sum(x*x for x in er)) or 1.0
    cos  = dot/(ns*nr)

    base = {
        "s_pr": float(s.get("pr") or 0), "s_deg": float(s.get("deg") or 0), "s_comm": int(s.get("comm") or 0),
        "r_pr": float(r.get("pr") or 0), "r_deg": float(r.get("deg") or 0), "r_comm": int(r.get("comm") or 0),
        "emb_dot": dot, "emb_cos": cos
    }
    for i,v in enumerate(had, 1):  base[f"emb_hadamard_{i}"] = v
    for i,v in enumerate(absd, 1): base[f"emb_absdiff_{i}"]  = v
    return base

def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    with driver.session() as ses, open(GRAPH_OUT, "w", newline="", encoding="utf-8") as f:
        nodes = {}
        for rec in ses.run(NODE_QUERY):
            nodes[rec["id"]] = dict(rec)
        writer = None
        for e in ses.run(EDGE_QUERY):
            e = dict(e)
            sfeat = nodes.get(e["src"], {})
            rfeat = nodes.get(e["dst"], {})
            row = {"txId": e["txId"], "fraud": int(e["fraud"])}
            row.update(pair_feats(sfeat, rfeat))
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)
    print(f"Wrote {GRAPH_OUT}")

if __name__ == "__main__":
    main()
