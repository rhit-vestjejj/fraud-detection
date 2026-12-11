import os
import time
import signal
import subprocess
import sys
from datetime import datetime, date
from typing import Any

from flask import Flask, jsonify, request
from flask_cors import CORS

NEO4J_URI  = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASS", "cassandra25")

CASSANDRA_HOSTS    = os.getenv("CASSANDRA_HOSTS", "127.0.0.1").split(",")
CASSANDRA_PORT     = int(os.getenv("CASSANDRA_PORT", "9042"))
CASSANDRA_KEYSPACE = os.getenv("CASSANDRA_KEYSPACE", "eventdata")

MONGO_URI = os.getenv("MONGO_URI", "mongodb://root:cassandra25@127.0.0.1:27018/?authSource=admin")
MONGO_DB  = os.getenv("MONGO_DB", "fraud")

API_MAX_ROWS            = int(os.getenv("API_MAX_ROWS", "500"))
API_DEFAULT_TIMEOUT_MS  = int(os.getenv("API_DEFAULT_TIMEOUT_MS", "4000"))

app = Flask(__name__)
CORS(app)


import re, json

def _js_like_to_json(s: str) -> str:
    s = re.sub(r"//.*?$|/\*.*?\*/", "", s, flags=re.S | re.M)
    s = re.sub(r'([{,]\s*)([A-Za-z_\$][\w\$]*)\s*:', r'\1"\2":', s)
    s = re.sub(r"'([^'\\]*(?:\\.[^'\\]*)*)'", r'"\1"', s)
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s

def _loads_js_like(obj_text: str):
    try:
        return json.loads(obj_text)
    except Exception:
        return json.loads(_js_like_to_json(obj_text))



def _coerce(o: Any) -> Any:
    if isinstance(o, (datetime, date)):
        return o.isoformat()
    if hasattr(o, "items"):
        return {k: _coerce(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_coerce(v) for v in o]
    return o

def _ok(data: Any, elapsed_ms: int):
    return jsonify({"ok": True, "elapsed_ms": elapsed_ms, "data": data})

def _err(msg: str, elapsed_ms: int, status=400):
    resp = jsonify({"ok": False, "elapsed_ms": elapsed_ms, "error": msg})
    resp.status_code = status
    return resp

def _ms(t0: float) -> int:
    return int((time.time() - t0) * 1000)

_neo4j_driver = None
def neo4j_driver():
    global _neo4j_driver
    if _neo4j_driver is None:
        from neo4j import GraphDatabase
        _neo4j_driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USER, NEO4J_PASS),
            max_connection_lifetime=60
        )
    return _neo4j_driver

_cassandra_session = None
def cassandra_session():
    global _cassandra_session
    if _cassandra_session is None:
        from cassandra.cluster import Cluster, ExecutionProfile, EXEC_PROFILE_DEFAULT
        from cassandra.policies import DCAwareRoundRobinPolicy
        from cassandra.query import dict_factory

        profile = ExecutionProfile(
            load_balancing_policy=DCAwareRoundRobinPolicy(),
            row_factory=dict_factory,                                   
            request_timeout=API_DEFAULT_TIMEOUT_MS / 1000.0
        )

        cluster = Cluster(
            CASSANDRA_HOSTS,
            port=CASSANDRA_PORT,
            execution_profiles={EXEC_PROFILE_DEFAULT: profile}
        )
        _cassandra_session = cluster.connect(CASSANDRA_KEYSPACE)
    return _cassandra_session

_mongo_client = None
def mongo_client():
    global _mongo_client
    if _mongo_client is None:
        from pymongo import MongoClient
        _mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=API_DEFAULT_TIMEOUT_MS)
    return _mongo_client

PID_DIR = "/tmp/fraud-pids"
os.makedirs(PID_DIR, exist_ok=True)

SCRIPTS = {
    "producer":  [sys.executable, "/home/csse/kafka/producer_2.py"],
    "cassandra": [sys.executable, "/home/csse/kafka/cassandra_consumer.py"],
    "neo4j":     [sys.executable, "/home/csse/kafka/neo4j_consumer.py"],
    "mongo":     [sys.executable, "/home/csse/kafka/mongo_consumer.py"],
}

def _pidfile(name): return os.path.join(PID_DIR, f"{name}.pid")

def _read_pid(name):
    try:
        with open(_pidfile(name), "r") as f:
            return int(f.read().strip())
    except Exception:
        return None

def _is_running(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False

def _status(name):
    pid = _read_pid(name)
    running = _is_running(pid)
    return {"running": running, "pid": pid if running else None}

def _start(name):
    st = _status(name)
    if st["running"]:
        return st
    cmd = SCRIPTS[name]
    stdout = open(os.path.join(PID_DIR, f"{name}.out"), "ab", buffering=0)
    stderr = open(os.path.join(PID_DIR, f"{name}.err"), "ab", buffering=0)
    p = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, start_new_session=True)
    with open(_pidfile(name), "w") as f:
        f.write(str(p.pid))
    return _status(name)

def _stop(name, grace=5.0):
    pid = _read_pid(name)
    if not _is_running(pid):
        try: os.remove(_pidfile(name))
        except Exception: pass
        return {"running": False, "pid": None}
    try:
        os.kill(pid, signal.SIGTERM)
    except Exception:
        pass
    t0 = time.time()
    while time.time() - t0 < grace:
        if not _is_running(pid):
            break
        time.sleep(0.2)
    if _is_running(pid):
        try: os.kill(pid, signal.SIGKILL)
        except Exception: pass
    try: os.remove(_pidfile(name))
    except Exception: pass
    return {"running": False, "pid": None}

@app.get("/procs")
def procs_all():
    t0 = time.time()
    data = {name: _status(name) for name in ("producer", "cassandra", "neo4j", "mongo")}
    return _ok(data, _ms(t0))

@app.get("/status/<name>")
def proc_status(name):
    t0 = time.time()
    if name not in SCRIPTS:
        return _err("unknown process", _ms(t0), 404)
    return _ok(_status(name), _ms(t0))

@app.post("/run/<name>")
def proc_start(name):
    t0 = time.time()
    if name not in SCRIPTS:
        return _err("unknown process", _ms(t0), 404)
    st = _start(name)
    return _ok({"msg": f"{name} started", **st}, _ms(t0))

@app.post("/stop/<name>")
def proc_stop(name):
    t0 = time.time()
    if name not in SCRIPTS:
        return _err("unknown process", _ms(t0), 404)
    st = _stop(name)
    return _ok({"msg": f"{name} stopped", **st}, _ms(t0))

@app.post("/run/producer")
def run_prod_alias(): return proc_start("producer")
@app.post("/run/consumer/cassandra")
def run_cass_alias(): return proc_start("cassandra")
@app.post("/run/consumer/neo4j")
def run_neo4j_alias(): return proc_start("neo4j")
@app.post("/run/consumer/mongo")
def run_mongo_alias(): return proc_start("mongo")

@app.get("/healthz")
def healthz():
    return jsonify({"status": "ok"})

@app.post("/query/neo4j")
def query_neo4j():
    t0 = time.time()
    body = request.get_json(silent=True) or {}
    query  = (body.get("query") or "").strip()
    params = body.get("params") or {}
    limit  = int(body.get("limit") or API_MAX_ROWS)

    if not query:
        return _err("Missing 'query' string.", _ms(t0))

    if " limit " not in query.lower():
        query = f"{query.rstrip(';')} LIMIT {limit}"

    try:
        drv = neo4j_driver()
        with drv.session() as sess:
            def run_tx(tx):
                res = tx.run(query, **params)
                rows = []
                for i, r in enumerate(res):
                    if i >= limit:
                        break
                    rows.append(_coerce(r.data()))
                return rows
            rows = sess.execute_read(run_tx)
        return _ok({"rows": rows}, _ms(t0))
    except Exception as e:
        return _err(f"Neo4j error: {type(e).__name__}: {e}", _ms(t0), status=500)

@app.post("/query/cassandra")
def query_cassandra():
    t0 = time.time()
    body = request.get_json(silent=True) or {}
    query = (body.get("query") or "").strip()
    limit = int(body.get("limit") or API_MAX_ROWS)
    fetch_size = min(limit, 500)

    if not query:
        return _err("Missing 'query' string.", _ms(t0))

    try:
        sess = cassandra_session()
        from cassandra.query import SimpleStatement

        stmt = SimpleStatement(query, fetch_size=fetch_size)
        rs = sess.execute(stmt, timeout=API_DEFAULT_TIMEOUT_MS / 1000.0)

        rows = []
        for i, row in enumerate(rs):
            if i >= limit:
                break
            rows.append(_coerce(row))

        return _ok({"rows": rows}, _ms(t0))
    except Exception as e:
        return _err(f"Cassandra error: {type(e).__name__}: {e}", _ms(t0), status=500)


@app.post("/query/mongodb")
def query_mongodb():
    import re, json
    t0 = time.time()

    body = request.get_json(silent=True) or {}
    raw_text = body.get("text") or body.get("query") or (request.data.decode("utf-8").strip() if request.data else "")

    coll_name = body.get("collection") or "transactions"
    limit     = int(body.get("limit") or API_MAX_ROWS)
    mode      = (body.get("mode") or body.get("op") or "").lower()

    pipeline  = body.get("pipeline")

    if not mode and raw_text:
        txt = raw_text.replace("\n", " ").strip()
        mdb = re.search(r'getSiblingDB\(\s*"(.*?)"\s*\)', txt)
        mco = re.search(r'\)\.(\w+)\.(aggregate|find|countDocuments|estimatedDocumentCount)\s*\(', txt)
        if mdb:
            dbname = mdb.group(1)
        else:
            dbname = MONGO_DB

        if mco:
            coll_name = mco.group(1)
            opword = mco.group(2)
            if opword == "aggregate":
                mode = "aggregate"
                arr = re.search(r'aggregate\s*\(\s*(\[(?:.|\s)*\])\s*\)', txt)
                if not arr:
                    return _err("Could not parse aggregate pipeline.", _ms(t0))
                try:
                    pipeline = _loads_js_like(arr.group(1))
                except Exception as e:
                    return _err(f"Invalid aggregate pipeline JSON: {e}", _ms(t0))

            elif opword == "countDocuments":
                mode = "count"
                obj = re.search(r'countDocuments\s*\(\s*(\{(?:.|\s)*?\})\s*\)', txt)
                try:
                    flt = json.loads(obj.group(1)) if obj else {}
                except Exception as e:
                    return _err(f"Invalid count filter JSON: {e}", _ms(t0))
                body["filter"] = flt
            elif opword == "estimatedDocumentCount":
                mode = "estimated_count"
            elif opword == "find":
                mode = "find"
                mfind = re.search(r'find\s*\(\s*([^)]*)\)', txt)
                flt, proj = {}, None
                if mfind:
                    parts = [p.strip() for p in mfind.group(1).split(",", 1)]
                    if parts and parts[0]:
                        try: flt = json.loads(parts[0])
                        except Exception as e: return _err(f"Invalid find filter JSON: {e}", _ms(t0))
                    if len(parts) == 2 and parts[1]:
                        try: proj = json.loads(parts[1])
                        except Exception as e: return _err(f"Invalid projection JSON: {e}", _ms(t0))
                body["filter"], body["projection"] = flt, proj
        if mdb:
            selected_db = dbname
        else:
            selected_db = MONGO_DB
    else:
        selected_db = MONGO_DB

    try:
        db = mongo_client()[selected_db]
        coll = db[coll_name]

        if pipeline is not None and mode not in ("aggregate", "count", "estimated_count", "find"):
            mode = "aggregate"

        if mode == "aggregate":
            if not isinstance(pipeline, list):
                return _err("'pipeline' must be an array.", _ms(t0))
            if limit and not any(isinstance(stg, dict) and "$limit" in stg for stg in pipeline):
                pipeline = pipeline + [{"$limit": limit}]
            cursor = coll.aggregate(pipeline, allowDiskUse=True, maxTimeMS=API_DEFAULT_TIMEOUT_MS)
            docs = [_coerce(d) for i, d in zip(range(limit or API_MAX_ROWS), cursor)]
            return _ok({"mode": "aggregate", "docs": docs}, _ms(t0))

        if mode == "count":
            flt = body.get("filter") or {}
            n = coll.count_documents(flt, maxTimeMS=API_DEFAULT_TIMEOUT_MS)
            return _ok({"mode": "count", "rows": [{"count": n}]}, _ms(t0))

        if mode == "estimated_count":
            n = coll.estimated_document_count()
            return _ok({"mode": "estimated_count", "rows": [{"count": n}]}, _ms(t0))

        flt  = body.get("filter") or {}
        proj = body.get("projection")
        cursor = coll.find(flt, projection=proj, limit=limit, max_time_ms=API_DEFAULT_TIMEOUT_MS)
        docs = [_coerce(d) for d in cursor]
        return _ok({"mode": "find", "docs": docs}, _ms(t0))

    except Exception as e:
        return _err(f"MongoDB error: {type(e).__name__}: {e}", _ms(t0), status=500)


@app.post("/ops/clear-dbs")
def clear_dbs():
    t0 = time.time()
    summary = {}

    try:
        db = mongo_client()[MONGO_DB]
        res = db["transactions"].delete_many({})
        summary["mongo_deleted"] = getattr(res, "deleted_count", None)
    except Exception as e:
        summary["mongo_error"] = f"{type(e).__name__}: {e}"

    try:
        sess = cassandra_session()
        sess.execute("TRUNCATE eventdata.event_log;")
        summary["cassandra_truncated"] = "eventdata.event_log"
    except Exception as e:
        summary["cassandra_error"] = f"{type(e).__name__}: {e}"

    try:
        drv = neo4j_driver()
        def wipe(tx):
            res = tx.run("MATCH (n) DETACH DELETE n")
            return res.consume().counters.nodes_deleted
        with drv.session() as sess:
            deleted = sess.execute_write(wipe)
        summary["neo4j_nodes_deleted"] = deleted
    except Exception as e:
        summary["neo4j_error"] = f"{type(e).__name__}: {e}"

    return _ok(summary, _ms(t0))


@app.teardown_appcontext
def _close_drivers(exc):
    try:
        global _neo4j_driver
        if _neo4j_driver:
            _neo4j_driver.close()
            _neo4j_driver = None
    except Exception:
        pass

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8575)
