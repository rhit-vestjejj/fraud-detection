import { useEffect, useMemo, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8575";

/** ---------- Top process controls ---------- */
const PROC_NAMES = ["producer", "cassandra", "neo4j", "mongo"];

function useProcStatus(pollMs = 2000) {
  const [status, setStatus] = useState(() =>
    Object.fromEntries(PROC_NAMES.map((n) => [n, { running: false, pid: null }]))
  );

  async function refresh() {
    try {
      const r = await fetch(`${API_BASE}/procs`);
      const j = await r.json();
      if (r.ok && j.ok) setStatus(j.data);
    } catch (_) {}
  }

  async function start(name) {
    const endpoints = {
      producer: "/run/producer",
      cassandra: "/run/consumer/cassandra",
      neo4j: "/run/consumer/neo4j",
      mongo: "/run/consumer/mongo",
    };
    const r = await fetch(`${API_BASE}${endpoints[name]}`, { method: "POST" });
    const j = await r.json();
    await refresh();
    if (!r.ok || !j.ok) throw new Error(j.error || `Failed to start ${name}`);
    return j;
  }

  async function stop(name) {
    const r = await fetch(`${API_BASE}/stop/${name}`, { method: "POST" });
    const j = await r.json();
    await refresh();
    if (!r.ok || !j.ok) throw new Error(j.error || `Failed to stop ${name}`);
    return j;
  }

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, pollMs);
    return () => clearInterval(t);
  }, [pollMs]);

  return { status, start, stop, refresh };
}

/** ---------- App ---------- */
export default function App() {
  const { status, start, stop } = useProcStatus(2000);
  const [clearing, setClearing] = useState(false);

  async function clearDatabases() {
    setClearing(true);
    try {
      const res = await fetch(`${API_BASE}/ops/clear-dbs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });
      const j = await res.json();
      if (!res.ok || !j.ok) throw new Error(j.error || `HTTP ${res.status}`);
      alert("Databases cleared.");
    } catch (e) {
      alert(`Clear failed: ${e.message || e}`);
    } finally {
      setClearing(false);
    }
  }

  const controls = [
    { key: "producer", label: "Producer", color: "sky" },
    { key: "cassandra", label: "Cassandra", color: "indigo" },
    { key: "neo4j", label: "Neo4j", color: "emerald" },
    { key: "mongo", label: "MongoDB", color: "rose" },
  ];

  return (
    <div className="min-h-screen bg-gray-50 text-gray-900">
      {/* Header */}
      <header className="sticky top-0 z-20 backdrop-blur bg-white/70 border-b border-gray-200">
        <div className="max-w-7xl mx-auto px-4 py-3">
          <div className="flex items-center justify-between gap-2">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight">
              Credit Card Fraud – Database Query Console
            </h1>
            <button
              onClick={clearDatabases}
              disabled={clearing}
              className="px-3 py-1.5 rounded-lg border border-gray-300 hover:bg-gray-50 text-sm disabled:opacity-60"
              title="Clear Mongo, Cassandra, Neo4j"
            >
              {clearing ? "Clearing…" : "Clear databases"}
            </button>
          </div>

          <div className="mt-3 grid gap-2 sm:flex sm:flex-wrap">
            {controls.map(({ key, label, color }) => {
              const s = status[key] || { running: false, pid: null };
              const dot = s.running ? `bg-${color}-500` : "bg-gray-300";
              const startBtn = `px-2.5 py-1 rounded text-white bg-${color}-600 hover:bg-${color}-700 disabled:opacity-60`;
              const stopBtn =
                "px-2.5 py-1 rounded border border-gray-300 hover:bg-gray-50 disabled:opacity-60";
              return (
                <div
                  key={key}
                  className="flex items-center gap-2 rounded-xl border border-gray-200 bg-white px-3 py-2"
                >
                  <span className={`inline-block h-2.5 w-2.5 rounded-full ${dot}`}></span>
                  <span className="font-medium">{label}</span>
                  <span className="text-xs text-gray-500">
                    {s.running ? `running (pid ${s.pid})` : "stopped"}
                  </span>
                  <div className="flex items-center gap-2 ml-2">
                    <button
                      className={startBtn}
                      onClick={() => start(key).catch((e) => alert(e.message))}
                      disabled={s.running}
                      title="Start"
                    >
                      ▶ Start
                    </button>
                    <button
                      className={stopBtn}
                      onClick={() => stop(key).catch((e) => alert(e.message))}
                      disabled={!s.running}
                      title="Stop"
                    >
                      ■ Stop
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </header>

      {/* Query Panels */}
      <main className="max-w-7xl mx-auto p-4 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        <QueryPane
          dbId="neo4j"
          title="Neo4j"
          accent="emerald"
          placeholder={`// Cypher example
MATCH p=()-->() RETURN p LIMIT 25`}
        />
        <QueryPane
          dbId="cassandra"
          title="Cassandra"
          accent="indigo"
          placeholder={`-- CQL example
SELECT transaction_id, amount, is_fraud FROM eventdata.event_log
LIMIT 25;`}
        />
        <QueryPane
          dbId="mongodb"
          title="MongoDB"
          accent="rose"
          placeholder={`// Mongo shell example
db.transactions.find().limit(25);`}
        />
      </main>
    </div>
  );
}

/** ---------- Query Pane ---------- */
function QueryPane({ dbId, title, placeholder, accent }) {
  const storageKey = `frauddb.history.${dbId}`;
  const [query, setQuery] = useState(placeholder || "");
  const [isRunning, setIsRunning] = useState(false);
  const [history, setHistory] = useLocalStorage(storageKey, []);
  const [maxHistory] = useState(40);
  const taRef = useRef(null);
  useEffect(() => taRef.current?.focus(), []);

  async function onRun(e) {
    e?.preventDefault?.();
    const q = query.trim();
    if (!q) return;
    setIsRunning(true);
    const startedAt = Date.now();
    try {
      const result = await runQuery({ dbId, query: q });
      const elapsedMs = Date.now() - startedAt;
      const entry = makeEntry({ query: q, result, elapsedMs, ok: true });
      setHistory((prev) => [entry, ...prev].slice(0, maxHistory));
    } catch (err) {
      const elapsedMs = Date.now() - startedAt;
      const entry = makeEntry({ query: q, result: String(err?.message || err), elapsedMs, ok: false });
      setHistory((prev) => [entry, ...prev].slice(0, maxHistory));
    } finally {
      setIsRunning(false);
    }
  }

  function onKeyDown(e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") onRun(e);
    if (e.key === "Tab") {
      e.preventDefault();
      const el = e.target;
      const start = el.selectionStart;
      const end = el.selectionEnd;
      const before = el.value.substring(0, start);
      const after = el.value.substring(end);
      setQuery(before + "  " + after);
      requestAnimationFrame(() => (el.selectionStart = el.selectionEnd = start + 2));
    }
  }

  function clearHistory() {
    if (!history.length) return;
    if (confirm(`Clear ${history.length} entr${history.length === 1 ? "y" : "ies"} for ${title}?`)) {
      setHistory([]);
    }
  }

  const accentClasses = useMemo(() => accentToClasses(accent), [accent]);

  return (
    <section className="bg-white border border-gray-200 rounded-2xl shadow-sm overflow-hidden flex flex-col">
      <div className={`px-4 py-3 border-b ${accentClasses.headerBorder} flex items-center justify-between`}>
        <div className="flex items-center gap-2">
          <span className={`inline-block h-2.5 w-2.5 rounded-full ${accentClasses.dot}`}></span>
          <h2 className="font-semibold">{title}</h2>
        </div>
        <div className="flex items-center gap-2">
          <kbd className="px-1.5 py-0.5 border rounded text-xs text-gray-500">Ctrl/⌘ + Enter</kbd>
          <button
            onClick={clearHistory}
            className="px-2 py-1 rounded border border-gray-300 hover:bg-gray-50 text-xs"
            title="Clear history"
          >
            Clear
          </button>
        </div>
      </div>

      <form onSubmit={onRun} className="p-4 border-b border-gray-100">
        <textarea
          ref={taRef}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={onKeyDown}
          spellCheck={false}
          rows={6}
          placeholder={placeholder}
          className="w-full resize-y rounded-xl border border-gray-300 bg-white px-3 py-2 font-mono text-sm leading-5 focus:outline-none focus:ring-4 focus:ring-gray-200 focus:border-gray-400"
        />
        <div className="mt-3 flex items-center gap-2">
          <button
            type="submit"
            disabled={isRunning}
            className={`px-3 py-1.5 rounded-xl text-sm font-medium text-white ${accentClasses.button} disabled:opacity-60`}
          >
            {isRunning ? "Running…" : "Run"}
          </button>
          <button
            type="button"
            onClick={() => setQuery(placeholder || "")}
            className="px-3 py-1.5 rounded-xl text-sm border border-gray-300 hover:bg-gray-50"
          >
            Sample
          </button>
        </div>
      </form>

      <div className="flex-1 min-h-0 overflow-auto p-2">
        {history.length === 0 ? (
          <div className="text-center text-sm text-gray-500 py-10">No queries yet</div>
        ) : (
          <ul className="space-y-2">
            {history.map((h) => (
              <li key={h.id} className="border border-gray-200 rounded-xl bg-white shadow-sm p-3">
                <div className="text-xs text-gray-500 mb-1">
                  {new Date(h.ts).toLocaleTimeString()} • {h.elapsedMs} ms{" "}
                  {!h.ok && <span className="text-rose-600">• error</span>}
                </div>
                <pre className="font-mono text-[12px] mb-2 whitespace-pre-wrap break-words">{h.query}</pre>
                <ResultBlock value={h.result} ok={h.ok} />
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}

/** ---------- helpers ---------- */
function useLocalStorage(key, initial) {
  const [val, setVal] = useState(() => {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : initial;
    } catch {
      return initial;
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem(key, JSON.stringify(val));
    } catch {}
  }, [key, val]);
  return [val, setVal];
}

function makeEntry({ query, result, elapsedMs, ok }) {
  return { id: `${Date.now()}-${Math.random()}`, ts: Date.now(), query, result, elapsedMs, ok };
}

function ResultBlock({ value, ok }) {
  const [pretty, raw] = asPretty(value);
  return (
    <div className={`rounded-lg border ${ok ? "border-gray-200 bg-gray-50" : "border-rose-200 bg-rose-50"}`}>
      <pre className="p-2 text-[12px] font-mono whitespace-pre-wrap break-words">{pretty ?? raw}</pre>
    </div>
  );
}

function asPretty(v) {
  if (v == null) return [null, String(v)];
  if (typeof v === "string") {
    try {
      return [JSON.stringify(JSON.parse(v), null, 2), v];
    } catch {
      return [null, v];
    }
  }
  try {
    return [JSON.stringify(v, null, 2), String(v)];
  } catch {
    return [null, String(v)];
  }
}

function accentToClasses(accent) {
  const map = {
    emerald: { headerBorder: "border-emerald-200", dot: "bg-emerald-500", button: "bg-emerald-600 hover:bg-emerald-700" },
    indigo: { headerBorder: "border-indigo-200", dot: "bg-indigo-500", button: "bg-indigo-600 hover:bg-indigo-700" },
    rose: { headerBorder: "border-rose-200", dot: "bg-rose-500", button: "bg-rose-600 hover:bg-rose-700" },
  };
  return map[accent] || map.indigo;
}

/** ---------- backend calls ---------- */
async function runQuery({ dbId, query }) {
  const url = `${API_BASE}/query/${dbId}`;
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, limit: 200 }),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data.data;
}
