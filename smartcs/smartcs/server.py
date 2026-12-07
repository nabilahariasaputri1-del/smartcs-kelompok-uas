"""
REST API + static web UI (stdlib http.server, tanpa dependensi web framework).
Jalankan:  python server.py   ->  http://127.0.0.1:8000
"""
import hmac
import json
import mimetypes
import re
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import db
from chatbot import Chatbot, mask_pii
from config import ADMIN_KEY, HOST, MAX_MESSAGE_LEN, PORT, STATIC_DIR

BOT = None
SID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class Handler(BaseHTTPRequestHandler):
    server_version = "SmartCS/1.0"

    # ---------- helpers ----------
    def log_message(self, fmt, *a):
        pass

    def _send(self, code, obj, ctype="application/json; charset=utf-8", raw=False):
        body = obj if raw else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg):
        self._send(code, {"error": msg})

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 20_000:
            raise ValueError("payload terlalu besar")
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            raise ValueError("JSON tidak valid")

    def _admin(self):
        key = self.headers.get("X-Admin-Key", "")
        if not hmac.compare_digest(key.encode(), ADMIN_KEY.encode()):
            self._err(401, "Admin key salah/tidak ada (header X-Admin-Key)")
            return False
        return True

    # ---------- routing ----------
    def do_GET(self): self._route("GET")
    def do_POST(self): self._route("POST")
    def do_PATCH(self): self._route("PATCH")

    def _route(self, method):
        u = urlparse(self.path)
        path, q = u.path, parse_qs(u.query)
        try:
            if method == "GET" and not path.startswith("/api/"):
                return self._static(path)
            m = re.fullmatch
            if method == "GET" and path == "/api/health":
                return self._send(200, {"status": "ok", "model": BOT.sent.meta["metrics"]})
            if method == "POST" and path == "/api/sentiment":
                text = str(self._body().get("text", ""))[:MAX_MESSAGE_LEN]
                if not text.strip():
                    return self._err(400, "field 'text' wajib diisi")
                return self._send(200, BOT.sent.predict(mask_pii(text)))
            if method == "POST" and path == "/api/chat":
                b = self._body()
                msg = str(b.get("message", "")).strip()
                if not msg:
                    return self._err(400, "field 'message' wajib diisi")
                sid = b.get("session_id") or uuid.uuid4().hex
                if not SID_RE.match(sid):
                    return self._err(400, "session_id tidak valid")
                return self._send(200, BOT.handle(sid, msg))
            if method == "GET" and (g := m(r"/api/history/([\w-]{8,64})", path)):
                after = int(q.get("after", ["0"])[0])
                msgs = db.rows("SELECT id,role,text,sentiment,confidence,intent,created_at FROM messages "
                               "WHERE session_id=? AND id>? ORDER BY id", (g.group(1), after))
                return self._send(200, {"messages": msgs})
            if method == "POST" and path == "/api/feedback":
                b = self._body()
                if b.get("rating") not in (-1, 1) or not db.one("SELECT 1 FROM messages WHERE id=?", (b.get("message_id"),)):
                    return self._err(400, "message_id valid & rating (-1/1) wajib")
                db.execute("INSERT INTO feedback(message_id,rating,comment,created_at) VALUES(?,?,?,?)",
                           (b["message_id"], b["rating"], mask_pii(str(b.get("comment", ""))[:300]), db.now()))
                return self._send(201, {"ok": True})

            # ----- admin / agen -----
            if path.startswith("/api/") and method != "OPTIONS":
                if method == "GET" and path == "/api/tickets":
                    if not self._admin(): return
                    st = q.get("status", [None])[0]
                    sql = "SELECT * FROM tickets" + (" WHERE status=?" if st else "") + \
                          " ORDER BY CASE priority WHEN 'tinggi' THEN 0 WHEN 'sedang' THEN 1 ELSE 2 END, id DESC"
                    return self._send(200, {"tickets": db.rows(sql, (st,) if st else ())})
                if method == "GET" and (g := m(r"/api/tickets/(\d+)", path)):
                    if not self._admin(): return
                    t = db.one("SELECT * FROM tickets WHERE id=?", (g.group(1),))
                    if not t: return self._err(404, "tiket tidak ditemukan")
                    t["messages"] = db.rows("SELECT id,role,text,sentiment,confidence,intent,created_at FROM messages "
                                            "WHERE session_id=? ORDER BY id", (t["session_id"],))
                    return self._send(200, t)
                if method == "PATCH" and (g := m(r"/api/tickets/(\d+)", path)):
                    if not self._admin(): return
                    b = self._body()
                    if b.get("status") not in ("open", "in_progress", "resolved"):
                        return self._err(400, "status harus open/in_progress/resolved")
                    db.execute("UPDATE tickets SET status=?, resolved_note=COALESCE(?,resolved_note), updated_at=? WHERE id=?",
                               (b["status"], b.get("resolved_note"), db.now(), g.group(1)))
                    return self._send(200, {"ok": True})
                if method == "POST" and (g := m(r"/api/tickets/(\d+)/reply", path)):
                    if not self._admin(): return
                    t = db.one("SELECT * FROM tickets WHERE id=?", (g.group(1),))
                    text = str(self._body().get("text", "")).strip()
                    if not t or not text: return self._err(400, "tiket/teks tidak valid")
                    mid = db.add_message(t["session_id"], "agent", text[:MAX_MESSAGE_LEN])
                    db.execute("UPDATE tickets SET status='in_progress', updated_at=? WHERE id=? AND status='open'", (db.now(), t["id"]))
                    return self._send(201, {"message_id": mid})
                if method == "GET" and path == "/api/stats":
                    if not self._admin(): return
                    return self._send(200, self._stats())
                if method == "GET" and path == "/api/faq":
                    if not self._admin(): return
                    return self._send(200, {"faq": db.rows("SELECT intent,questions,answer,updated_at FROM faq ORDER BY intent")})
                if method == "POST" and path == "/api/faq":
                    if not self._admin(): return
                    b = self._body()
                    intent, qs, ans = str(b.get("intent", "")).strip(), b.get("questions"), str(b.get("answer", "")).strip()
                    if not re.fullmatch(r"[a-z0-9_]{2,40}", intent) or not isinstance(qs, list) or not qs or not ans:
                        return self._err(400, "intent (a-z0-9_), questions (list), answer wajib")
                    db.execute("INSERT INTO faq(intent,questions,answer,updated_at) VALUES(?,?,?,?) "
                               "ON CONFLICT(intent) DO UPDATE SET questions=excluded.questions, answer=excluded.answer, updated_at=excluded.updated_at",
                               (intent, json.dumps([str(x) for x in qs], ensure_ascii=False), ans, db.now()))
                    BOT.reload_faq()
                    return self._send(201, {"ok": True})
            return self._err(404, "endpoint tidak ditemukan")
        except ValueError as e:
            return self._err(400, str(e))
        except Exception as e:  # jangan bocorkan stacktrace ke klien
            print("ERROR:", repr(e))
            return self._err(500, "kesalahan internal server")

    def _static(self, path):
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        f = (STATIC_DIR / rel).resolve()
        if STATIC_DIR.resolve() not in f.parents and f != STATIC_DIR.resolve() or not f.is_file():
            return self._err(404, "tidak ditemukan")
        self._send(200, f.read_bytes(), mimetypes.guess_type(str(f))[0] or "application/octet-stream", raw=True)

    def _stats(self):
        users = db.rows("SELECT sentiment, COUNT(*) n, AVG(confidence) c FROM messages WHERE role='user' GROUP BY sentiment")
        tot = sum(r["n"] for r in users) or 1
        return {
            "total_sessions": db.one("SELECT COUNT(*) n FROM sessions")["n"],
            "total_user_messages": sum(r["n"] for r in users),
            "sentiment": {r["sentiment"]: {"count": r["n"], "pct": round(100 * r["n"] / tot, 1),
                                           "avg_confidence": round(r["c"] or 0, 3)} for r in users},
            "tickets": {r["status"]: r["n"] for r in db.rows("SELECT status, COUNT(*) n FROM tickets GROUP BY status")},
            "tickets_by_priority_open": {r["priority"]: r["n"] for r in db.rows(
                "SELECT priority, COUNT(*) n FROM tickets WHERE status!='resolved' GROUP BY priority")},
            "intents": {(r["intent"] or "tidak_terjawab"): r["n"] for r in db.rows(
                "SELECT intent, COUNT(*) n FROM messages WHERE role='user' GROUP BY intent")},
            "feedback": {("helpful" if r["rating"] == 1 else "not_helpful"): r["n"] for r in db.rows(
                "SELECT rating, COUNT(*) n FROM feedback GROUP BY rating")},
            "daily_sentiment": db.rows(
                "SELECT substr(created_at,1,10) day, sentiment, COUNT(*) n FROM messages WHERE role='user' "
                "GROUP BY day, sentiment ORDER BY day DESC LIMIT 21"),
        }


def main():
    global BOT
    BOT = Chatbot()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Smart CS Sentiment Chatbot berjalan di http://{HOST}:{PORT}  (Ctrl+C untuk berhenti)")
    if ADMIN_KEY == "admin123":
        print("PERINGATAN: ADMIN_KEY masih default 'admin123'. Set env ADMIN_KEY sebelum deploy.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nBerhenti.")


if __name__ == "__main__":
    main()
