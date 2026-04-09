"""
backend.py  —  FastAPI backend for NL → SQL (Hybrid CodeT5 + Ollama)

DB auto-detection strategy (two layers):
  1. Watchdog  — instant trigger on file modified / created / renamed in dbfiles/.
                 Fires on_modified when SQLite Browser *saves* to a file (mtime changes).
  2. Atime poller (1 s) — catches "file opened in SQLite Browser" which only updates
                 atime and produces NO watchdog event on most OSes (Linux noatime,
                 Windows, macOS all behave differently).  The poller handles that gap.

Together they cover every case: open a different DB → poller picks it up within 1 s;
save/modify a DB → watchdog fires immediately.
uvicorn backend:app --reload --port 8000
"""

import sqlite3, re, os, json, asyncio, time, threading, shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel
import ollama

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    WATCHDOG_AVAILABLE = True
except ImportError:
    WATCHDOG_AVAILABLE = False
    print("[WARN] watchdog not installed — run: pip install watchdog")

try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch
    CODET5_AVAILABLE = True
except ImportError:
    CODET5_AVAILABLE = False

app = FastAPI(title="NL2SQL Hybrid API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE_DIR   = Path(__file__).resolve().parent
UPLOAD_DIR = Path("uploaded_dbs")
UPLOAD_DIR.mkdir(exist_ok=True)

WATCH_DIR = os.getenv("WATCH_DIR", r"C:\Users\HP\OneDrive\Documents\dbfiles")
SQLITE_EXTENSIONS = {".db", ".sqlite", ".sqlite3"}

session = {
    "db_path": None, "schema": None, "schema_text": None, "last_changed": 0.0,
}

# ── CodeT5 ─────────────────────────────────────────────────────────────────────
codet5_tokenizer = codet5_model = None
CODET5_MODEL_PATH = os.getenv("CODET5_MODEL_PATH", str(BASE_DIR / "model" / "final_model"))

def load_codet5():
    global codet5_tokenizer, codet5_model
    if not CODET5_AVAILABLE: return
    try:
        codet5_tokenizer = AutoTokenizer.from_pretrained(CODET5_MODEL_PATH)
        codet5_model     = AutoModelForSeq2SeqLM.from_pretrained(CODET5_MODEL_PATH)
        codet5_model.eval()
        print("[INFO] CodeT5 loaded.")
    except Exception as e:
        print(f"[WARN] CodeT5 load failed: {e}")

load_codet5()

# ── Schema helpers ─────────────────────────────────────────────────────────────
def extract_schema(db_path: str) -> dict:
    conn = sqlite3.connect(db_path)
    cur  = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
    tables = [r[0] for r in cur.fetchall()]
    schema = {}
    for t in tables:
        cur.execute(f"PRAGMA table_info('{t}');");       cols = cur.fetchall()
        cur.execute(f"PRAGMA foreign_key_list('{t}');"); fks  = cur.fetchall()
        cur.execute(f"SELECT COUNT(*) FROM '{t}';");     row_count = cur.fetchone()[0]
        try:
            cur.execute(f"SELECT * FROM '{t}' LIMIT 3;")
            col_names = [c[1] for c in cols]
            samples   = [dict(zip(col_names, r)) for r in cur.fetchall()]
        except: samples = []
        schema[t] = {
            "columns":      [{"name":c[1],"type":c[2],"notnull":bool(c[3]),"pk":bool(c[5])} for c in cols],
            "foreign_keys": [{"from_col":fk[3],"to_table":fk[2],"to_col":fk[4]} for fk in fks],
            "row_count": row_count, "sample_rows": samples,
        }
    conn.close()
    return schema

def schema_to_text(schema: dict) -> str:
    lines = ["DATABASE SCHEMA:", "="*60]
    for t, info in schema.items():
        lines.append(f"\nTable: {t}  ({info['row_count']} rows)\n  Columns:")
        for c in info["columns"]:
            lines.append(f"    - {c['name']} ({c['type']}){' [PK]' if c['pk'] else ''}{' NOT NULL' if c['notnull'] else ''}")
        if info["foreign_keys"]:
            lines.append("  Foreign Keys:")
            for fk in info["foreign_keys"]: lines.append(f"    - {fk['from_col']} → {fk['to_table']}.{fk['to_col']}")
    lines.append("="*60)
    return "\n".join(lines)

# ── Connect helper ─────────────────────────────────────────────────────────────
_connect_lock = threading.Lock()

def connect_to_db(db_path: str, source: str = "manual"):
    with _connect_lock:
        try:
            schema = extract_schema(db_path)
            session.update({"db_path": db_path, "schema": schema,
                            "schema_text": schema_to_text(schema), "last_changed": time.time()})
            print(f"[INFO] [{source}] Connected: {db_path}  ({len(schema)} tables)")
            return schema
        except Exception as e:
            print(f"[WARN] connect_to_db failed: {e}")
            return None

# ── Helper: find the SQLite file with the latest atime or mtime in folder ──────
def most_recent_sqlite(folder: str) -> Optional[str]:
    best, best_time = None, 0.0
    try:
        for e in Path(folder).iterdir():
            if e.is_file() and e.suffix.lower() in SQLITE_EXTENSIONS:
                st = e.stat()
                t  = max(st.st_atime, st.st_mtime)
                if t > best_time:
                    best_time, best = t, str(e)
    except Exception as ex:
        print(f"[WARN] most_recent_sqlite scan failed: {ex}")
    return best

# ── Layer 1: Watchdog — catches modify / create / rename events instantly ──────
class SQLiteEventHandler(FileSystemEventHandler):
    """Fires on mtime-changing events (save, create, atomic rename-on-save).
    Does NOT fire when a file is merely opened (atime only) — the poller covers that."""

    def _is_sqlite(self, path: str) -> bool:
        return Path(path).suffix.lower() in SQLITE_EXTENSIONS

    def on_modified(self, event):
        if not event.is_directory and self._is_sqlite(event.src_path):
            print(f"[WATCHDOG] Modified: {event.src_path}")
            # Small delay so the write is fully flushed before we read the schema
            threading.Timer(0.5, connect_to_db, args=[event.src_path, "watchdog-modify"]).start()

    def on_created(self, event):
        if not event.is_directory and self._is_sqlite(event.src_path):
            print(f"[WATCHDOG] Created: {event.src_path}")
            threading.Timer(1.0, connect_to_db, args=[event.src_path, "watchdog-create"]).start()

    def on_moved(self, event):
        # Catches atomic saves: write to tmp → rename to real filename
        if not event.is_directory and self._is_sqlite(event.dest_path):
            print(f"[WATCHDOG] Renamed/moved → {event.dest_path}")
            threading.Timer(0.5, connect_to_db, args=[event.dest_path, "watchdog-rename"]).start()

    def on_deleted(self, event):
        if not event.is_directory and self._is_sqlite(event.src_path):
            print(f"[WATCHDOG] Deleted: {event.src_path}")
            with _connect_lock:
                if session["db_path"] and Path(session["db_path"]) == Path(event.src_path):
                    session.update({"db_path": None, "schema": None,
                                    "schema_text": None, "last_changed": time.time()})
                    print("[WATCHDOG] Active DB deleted — session cleared")

# ── Layer 2: Atime poller — catches "file opened" (atime-only change) ─────────
# Opening a file in SQLite Browser updates atime but NOT mtime, so watchdog
# never fires for it.  We poll every second and reconnect whenever:
#   (a) a *different* file becomes the most-recently-touched one, OR
#   (b) the currently-active file's atime has advanced (reopened / re-accessed).
#
# _known_atimes stores the last-seen atime for every sqlite file in the folder.
_known_atimes: dict = {}

def _atime_poll_loop(folder: str, interval: float = 3.0):
    print(f"[POLLER]   Started atime-polling '{folder}' every {interval}s")
    while True:
        try:
            best, best_time = None, 0.0 

            for e in Path(folder).iterdir():
                if not (e.is_file() and e.suffix.lower() in SQLITE_EXTENSIONS):
                    continue
                st    = e.stat()
                atime = st.st_atime
                mtime = st.st_mtime
                t     = max(atime, mtime)
                key   = str(e)

                # Detect if this file's atime advanced since we last saw it
                prev_atime = _known_atimes.get(key, 0.0)
                if atime > prev_atime:
                    _known_atimes[key] = atime
                    # If this is already the active DB and its atime just bumped,
                    # SQLite Browser re-opened it — reconnect to refresh the schema.
                    if session.get("db_path") == key:
                        print(f"[POLLER]   Atime advanced on active DB → reconnecting {key}")
                        connect_to_db(key, "poller-reopen")

                if t > best_time:
                    best_time, best = t, key

            # Switch to whichever file now has the highest max(atime, mtime)
            if best and session.get("db_path") != best:
                print(f"[POLLER]   Switch detected → {best}")
                connect_to_db(best, "poller-open")

        except Exception as ex:
            print(f"[POLLER]   Error: {ex}")
        time.sleep(interval)

# ── SQL utils ──────────────────────────────────────────────────────────────────
def clean_sql(raw: str) -> str:
    fence = re.search(r"```(?:sql)?\s*(.*?)```", raw, re.DOTALL|re.IGNORECASE)
    if fence: raw = fence.group(1).strip()
    raw = re.sub(r"`+", "", raw).strip()
    m   = re.search(r"\b(SELECT|INSERT|UPDATE|DELETE|WITH)\b", raw, re.IGNORECASE)
    if m: raw = raw[m.start():]
    raw = (raw.split(";")[0].strip() + ";") if ";" in raw else (raw.strip() + ";")
    raw = " ".join(l for l in raw.splitlines() if not l.strip().startswith("--"))
    return re.sub(r"\s+", " ", raw).strip()

def execute_sql(db_path: str, sql: str):
    conn = sqlite3.connect(db_path); conn.row_factory = sqlite3.Row
    cur  = conn.cursor()
    try:
        cur.execute(sql); rows = cur.fetchall()
        cols = [d[0] for d in cur.description] if cur.description else []
        return cols, [dict(r) for r in rows]
    finally: conn.close()

def is_valid_result(cols, rows): return bool(cols and rows)

def schema_to_wikisql_text(schema: dict) -> str:
    return "\n".join(f"{t} : {' | '.join(c['name'] for c in info['columns'])}" for t, info in schema.items())

def codet5_generate(question: str, schema: dict) -> Optional[str]:
    if not codet5_model: return None
    prompt = f"question: {question} context: {schema_to_wikisql_text(schema)}"
    try:
        inputs = codet5_tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        with torch.no_grad():
            out = codet5_model.generate(**inputs, max_new_tokens=256, num_beams=4, early_stopping=True)
        return clean_sql(codet5_tokenizer.decode(out[0], skip_special_tokens=True))
    except Exception as e:
        print(f"[WARN] CodeT5: {e}"); return None

# ── Startup ────────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    # Initial connection: env override or most-recently-touched file in WATCH_DIR
    default = os.getenv("DEFAULT_DB_PATH", "")
    if default and Path(default).exists():
        connect_to_db(default, "DEFAULT_DB_PATH")
    else:
        recent = most_recent_sqlite(WATCH_DIR)
        if recent:
            connect_to_db(recent, "startup-scan")
        else:
            print(f"[INFO] No SQLite files found in WATCH_DIR={WATCH_DIR}. Waiting…")

    watch_path = Path(WATCH_DIR)
    if not watch_path.exists():
        print(f"[WARN] WATCH_DIR does not exist: {WATCH_DIR}")
        return

    # Layer 1: Watchdog observer (modify / create / rename / delete)
    if WATCHDOG_AVAILABLE:
        handler  = SQLiteEventHandler()
        observer = Observer()
        observer.schedule(handler, path=str(watch_path.resolve()), recursive=False)
        observer.daemon = True
        observer.start()
        print(f"[WATCHDOG] Watching '{watch_path.resolve()}' for file-system events")
    else:
        print("[WARN] Install watchdog for instant modify/create detection: pip install watchdog")

    # Layer 2: Atime poller (open-detection fallback, runs regardless of watchdog)
    t = threading.Thread(target=_atime_poll_loop, args=[str(watch_path)], daemon=True)
    t.start()

# ── API routes ─────────────────────────────────────────────────────────────────
@app.get("/")
def serve_ui():
    p = BASE_DIR / "index.html"
    if not p.exists(): raise HTTPException(404, "index.html not found")
    return FileResponse(p)

@app.get("/status")
def get_status():
    return {
        "connected":    session["db_path"] is not None,
        "db_path":      session["db_path"],
        "filename":     Path(session["db_path"]).name if session["db_path"] else None,
        "table_count":  len(session["schema"]) if session["schema"] else 0,
        "last_changed": session["last_changed"],
        "watch_dir":    WATCH_DIR,
    }

@app.get("/schema")
def get_schema():
    if not session["schema"]: raise HTTPException(400, "No database connected yet")
    return session["schema"]

@app.post("/upload")
async def upload_db(file: UploadFile = File(...)):
    if not file.filename.endswith((".db", ".sqlite", ".sqlite3")):
        raise HTTPException(400, "Only .db/.sqlite/.sqlite3 allowed")
    dest = UPLOAD_DIR / file.filename
    with open(dest, "wb") as f: shutil.copyfileobj(file.file, f)
    schema = connect_to_db(str(dest), "upload")
    if not schema: raise HTTPException(500, "Schema extraction failed")
    return {"filename": file.filename, "schema": schema}

class QueryRequest(BaseModel):
    question: str
    model: str = "deepseek-coder:1.3b"

SYSTEM_PROMPT = """You are an expert SQLite SQL query generator. Output ONLY the SQL query, nothing else.
DO NOT write any explanation, comments, notes, or prose.
DO NOT use markdown or code fences. DO NOT use -- comments.
Output a single valid SQLite SQL statement ending with a semicolon.

CRITICAL RULES:
1. For CREATE TABLE: Always use correct SQLite types: INTEGER for whole numbers, REAL for decimals, TEXT for strings/varchar/char, BLOB for binary. Include PRIMARY KEY, NOT NULL, DEFAULT constraints as appropriate.
2. For INSERT INTO: Use ONLY the exact column types from the schema. INTEGER columns must receive unquoted integer literals (e.g. 42), REAL columns must receive unquoted decimal literals (e.g. 3.14), TEXT columns must receive quoted string literals (e.g. 'hello'). Never quote a number for an INTEGER or REAL column.
3. For SELECT/queries: Generate correct JOIN conditions using foreign keys when needed.
4. Always use valid SQLite syntax."""

def build_prompt(schema_text, question):
    schema = session.get("schema") or {}
    # Build a detailed hint with column types for accurate INSERT/CREATE
    hint_lines = []
    for t, i in schema.items():
        col_defs = ", ".join(
            f"{c['name']} {c['type'] or 'TEXT'}{'[PK]' if c['pk'] else ''}{'[NN]' if c['notnull'] else ''}"
            for c in i["columns"]
        )
        hint_lines.append(f"  - {t}({col_defs})  [{i['row_count']} rows]")
    hint = "\n".join(hint_lines)

    # Provide sample rows to help the model understand real data shapes
    sample_lines = []
    for t, i in schema.items():
        if i.get("sample_rows"):
            sample_lines.append(f"  Sample from {t}: {i['sample_rows'][0]}")
    samples = ("\n\nSAMPLE DATA (for context on data types and values):\n" + "\n".join(sample_lines)) if sample_lines else ""

    return (
        f"{schema_text}\n\n"
        f"AVAILABLE TABLES WITH COLUMN TYPES:\n{hint}"
        f"{samples}\n\n"
        f"User Question: {question}\n\n"
        f"Generate a single valid SQLite SQL statement:"
    )

def get_query_type(sql: str) -> str:
    """Return the SQL statement type in uppercase."""
    m = re.match(r"\s*(\w+)", sql, re.IGNORECASE)
    return m.group(1).upper() if m else "UNKNOWN"

def execute_write_sql(db_path: str, sql: str):
    """Execute a write statement (INSERT/CREATE) and commit."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(sql)
        conn.commit()
    finally:
        conn.close()

@app.post("/generate")
async def generate_sql_stream(req: QueryRequest):
    if not session["schema_text"]:
        async def no_db():
            yield f"data: {json.dumps({'type':'fatal','message':'No database connected. Open a SQLite file from the dbfiles folder in SQLite Browser.'})}\n\n"
        return StreamingResponse(no_db(), media_type="text/event-stream")

    async def stream_sql():
        ct5 = await asyncio.get_event_loop().run_in_executor(None, codet5_generate, req.question, session["schema"])
        final_sql = None; columns = []; rows = []

        if ct5:
            qtype = get_query_type(ct5)
            try:
                if qtype == "SELECT":
                    columns, rows = execute_sql(session["db_path"], ct5)
                    if is_valid_result(columns, rows):
                        for tok in ct5:
                            yield f"data: {json.dumps({'type':'token','token':tok})}\n\n"
                        final_sql = ct5
                elif qtype in ("INSERT", "CREATE"):
                    execute_write_sql(session["db_path"], ct5)
                    # Refresh schema after write
                    connect_to_db(session["db_path"], "post-write")
                    for tok in ct5:
                        yield f"data: {json.dumps({'type':'token','token':tok})}\n\n"
                    final_sql = ct5
                    columns, rows = [], []
            except Exception:
                pass

        if final_sql is None:
            messages = [{"role":"system","content":SYSTEM_PROMPT},
                        {"role":"user","content":build_prompt(session["schema_text"], req.question)}]
            raw = ""
            try:
                for chunk in ollama.chat(model=req.model, messages=messages, stream=True,
                                         options={"temperature":0.1,"num_predict":512}):
                    tok = chunk["message"]["content"]; raw += tok
                    yield f"data: {json.dumps({'type':'token','token':tok})}\n\n"
                final_sql = clean_sql(raw)
                qtype = get_query_type(final_sql)

                if qtype in ("UPDATE", "DELETE"):
                    # Do NOT execute — warn the user
                    yield f"data: {json.dumps({'type':'result','sql':final_sql,'columns':[],'rows':[],'count':0,'warning':'UPDATE/DELETE queries are not executed automatically for safety. Copy the SQL and run it manually if intended.'})}\n\n"
                    return
                elif qtype in ("INSERT", "CREATE"):
                    try:
                        execute_write_sql(session["db_path"], final_sql)
                        # Refresh schema so sidebar reflects new tables/rows
                        connect_to_db(session["db_path"], "post-write")
                        columns, rows = [], []
                    except Exception as e:
                        yield f"data: {json.dumps({'type':'error','sql':final_sql,'message':str(e)})}\n\n"
                        return
                else:
                    try:
                        columns, rows = execute_sql(session["db_path"], final_sql)
                    except Exception as e:
                        yield f"data: {json.dumps({'type':'error','sql':final_sql,'message':str(e)})}\n\n"
                        return
            except Exception as e:
                yield f"data: {json.dumps({'type':'fatal','message':str(e)})}\n\n"; return

        yield f"data: {json.dumps({'type':'result','sql':final_sql,'columns':columns,'rows':rows,'count':len(rows)})}\n\n"

    return StreamingResponse(stream_sql(), media_type="text/event-stream")

@app.post("/execute")
async def execute_sql_endpoint(body: dict):
    sql = body.get("sql","").strip()
    if not sql: raise HTTPException(400, "No SQL provided")
    if not session["db_path"]: raise HTTPException(400, "No database connected")
    try:
        cols, data = execute_sql(session["db_path"], sql)
        return {"columns": cols, "rows": data, "count": len(data)}
    except Exception as e: raise HTTPException(400, str(e))