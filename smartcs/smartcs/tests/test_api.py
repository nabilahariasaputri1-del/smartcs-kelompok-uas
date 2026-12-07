"""Smoke test end-to-end: jalankan server (DB sementara) lalu tembak semua endpoint.  python tests/test_api.py"""
import json, os, sys, tempfile, threading, urllib.request, urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "test.db")
os.environ["ADMIN_KEY"] = "testkey"
os.environ["PORT"] = "8765"

import server
from http.server import ThreadingHTTPServer
from chatbot import Chatbot

server.BOT = Chatbot()
srv = ThreadingHTTPServer(("127.0.0.1", 8765), server.Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
B = "http://127.0.0.1:8765"


def call(method, path, body=None, admin=False):
    req = urllib.request.Request(B + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", **({"X-Admin-Key": "testkey"} if admin else {})})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


ok = 0
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok += bool(cond)
    if not cond: sys.exit(1)

s, r = call("GET", "/api/health"); check("health", s == 200)
s, r = call("POST", "/api/sentiment", {"text": "pengirimannya cepat banget, packing rapi"}); check("sentimen positif", r["label"] == "positif", r)
s, r = call("POST", "/api/sentiment", {"text": "barangnya gak bagus, kecewa banget"}); check("sentimen negatif + slang", r["label"] == "negatif", r)
s, r = call("POST", "/api/sentiment", {"text": "pelayanannya tidak mengecewakan"}); check("negasi -> positif", r["label"] == "positif", r)
s, r = call("POST", "/api/sentiment", {"text": ""}); check("validasi teks kosong", s == 400)

sid = "sess_test_0001"
s, r = call("POST", "/api/chat", {"session_id": sid, "message": "Halo selamat siang"}); check("sapaan", r["intent"]["name"] == "sapaan" and not r["escalated"], r["reply"][:60])
s, r = call("POST", "/api/chat", {"session_id": sid, "message": "tolong cek pesanan ORD-1001 saya"}); check("lookup order dari DB", "Dikirim" in r["reply"], r["reply"][:100])
s, r = call("POST", "/api/chat", {"session_id": sid, "message": "cek ORD-9999"}); check("order tidak ada", "tidak ditemukan" in r["reply"])
s, r = call("POST", "/api/chat", {"session_id": sid, "message": "hubungi saya di 081234567890 atau a@b.com, pengiriman lama banget kecewa"}); 
h = call("GET", f"/api/history/{sid}")[1]["messages"]
check("PII dimasking di DB", all("081234567890" not in m["text"] and "a@b.com" not in m["text"] for m in h))
s, r = call("POST", "/api/chat", {"session_id": sid, "message": "barang saya rusak parah, penipu!! saya mau lapor"}); check("eskalasi tiket prioritas tinggi", r["escalated"] and r["ticket"]["priority"] == "tinggi", r["ticket"])
tid = r["ticket"]["id"]
s, r = call("GET", "/api/tickets"); check("admin tanpa key ditolak", s == 401)
s, r = call("GET", "/api/tickets", admin=True); check("daftar tiket", len(r["tickets"]) == 1)
s, r = call("POST", f"/api/tickets/{tid}/reply", {"text": "Halo, saya agen Rina, kami bantu proses penggantian."}, admin=True); check("agen balas", s == 201)
s, r = call("PATCH", f"/api/tickets/{tid}", {"status": "resolved", "resolved_note": "diganti baru"}, admin=True); check("resolve tiket", s == 200)
mid = [m for m in h if m["role"] == "bot"][-1]["id"]
s, r = call("POST", "/api/feedback", {"message_id": mid, "rating": 1}); check("feedback", s == 201)
s, r = call("POST", "/api/faq", {"intent": "garansi_resmi", "questions": ["berapa lama garansi resmi", "garansi produk berapa tahun"], "answer": "Garansi resmi 1 tahun."}, admin=True); check("tambah FAQ", s == 201)
s, r = call("POST", "/api/chat", {"session_id": sid, "message": "garansi produk berapa tahun ya"}); check("FAQ baru langsung aktif", r["intent"]["name"] == "garansi_resmi", r["reply"][:60])
s, r = call("GET", "/api/stats", admin=True); check("stats", r["total_user_messages"] >= 6, json.dumps(r["sentiment"])[:120])
s, r = call("POST", "/api/chat", {"message": "x", "session_id": "../etc"}); check("session_id invalid ditolak", s == 400)
print(f"\nSemua {ok} tes lulus.")
