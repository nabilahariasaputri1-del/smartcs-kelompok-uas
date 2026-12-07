"""Lapisan database SQLite (stdlib sqlite3)."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from config import DB_PATH, DATA_DIR

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
  id TEXT PRIMARY KEY, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL REFERENCES sessions(id),
  role TEXT NOT NULL CHECK(role IN ('user','bot','agent')),
  text TEXT NOT NULL,
  sentiment TEXT, confidence REAL, p_negatif REAL, p_netral REAL, p_positif REAL,
  intent TEXT, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS tickets(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL REFERENCES sessions(id),
  reason TEXT NOT NULL, priority TEXT NOT NULL CHECK(priority IN ('rendah','sedang','tinggi')),
  status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open','in_progress','resolved')),
  summary TEXT, resolved_note TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS faq(
  id INTEGER PRIMARY KEY AUTOINCREMENT, intent TEXT UNIQUE NOT NULL,
  questions TEXT NOT NULL, answer TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS orders(
  order_id TEXT PRIMARY KEY, customer_alias TEXT, status TEXT NOT NULL,
  courier TEXT, tracking_no TEXT, eta TEXT, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS feedback(
  id INTEGER PRIMARY KEY AUTOINCREMENT, message_id INTEGER NOT NULL REFERENCES messages(id),
  rating INTEGER NOT NULL CHECK(rating IN (-1,1)), comment TEXT, created_at TEXT NOT NULL);
"""

SEED_ORDERS = [
    ("ORD-1001", "Pelanggan A", "Dikirim", "JNE", "JNE88120031", "2 hari lagi"),
    ("ORD-1002", "Pelanggan B", "Dikemas", "J&T", "-", "3-4 hari"),
    ("ORD-1003", "Pelanggan C", "Selesai", "SiCepat", "SCP7712290", "sudah diterima"),
    ("ORD-1004", "Pelanggan D", "Tertahan di gudang transit", "JNE", "JNE88120077", "tertunda, sedang dicek"),
    ("ORD-1005", "Pelanggan E", "Menunggu pembayaran", "-", "-", "-"),
]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def conn():
    c = sqlite3.connect(DB_PATH, timeout=10)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with conn() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)
        if c.execute("SELECT COUNT(*) FROM faq").fetchone()[0] == 0:
            for f in json.load(open(DATA_DIR / "faq_seed.json", encoding="utf-8")):
                c.execute("INSERT INTO faq(intent,questions,answer,updated_at) VALUES(?,?,?,?)",
                          (f["intent"], json.dumps(f["questions"], ensure_ascii=False), f["answer"], now()))
        if c.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0:
            c.executemany("INSERT INTO orders VALUES(?,?,?,?,?,?,?)", [(*o, now()) for o in SEED_ORDERS])


def rows(sql, args=()):
    with conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def one(sql, args=()):
    r = rows(sql, args)
    return r[0] if r else None


def execute(sql, args=()):
    with conn() as c:
        return c.execute(sql, args).lastrowid


def ensure_session(sid):
    with conn() as c:
        c.execute("INSERT OR IGNORE INTO sessions(id,created_at) VALUES(?,?)", (sid, now()))


def add_message(sid, role, text, sentiment=None, probs=None, intent=None):
    ensure_session(sid)
    p = probs or [None, None, None]
    conf = max(p) if probs else None
    return execute(
        "INSERT INTO messages(session_id,role,text,sentiment,confidence,p_negatif,p_netral,p_positif,intent,created_at)"
        " VALUES(?,?,?,?,?,?,?,?,?,?)", (sid, role, text, sentiment, conf, p[0], p[1], p[2], intent, now()))
