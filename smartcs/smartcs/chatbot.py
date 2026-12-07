"""
Otak chatbot CS. Menggabungkan:
  1. Sentimen (NLP + ANN)                    -> mengenali emosi pelanggan
  2. Retrieval intent (TF-IDF cosine ke FAQ)  -> menjawab pertanyaan (knowledge base di DB)
  3. Rule-based escalation policy             -> memutuskan kapan tiket ke agen manusia dibuat
"""
import json
import re
import threading

import db
from config import MAX_MESSAGE_LEN
from nlp import Tfidf, tokenize
from sentiment import SentimentModel

PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email dihapus]"),
    (re.compile(r"(?:\+62|62|0)8[\d\s-]{8,14}\d"), "[telepon dihapus]"),
    (re.compile(r"\b\d{13,19}\b"), "[nomor dihapus]"),
]
URGENT = re.compile(r"\b(penipu|penipuan|menipu|ditipu|lapor|polisi|ojk|ylki|hukum|somasi|pengacara|viral|"
                    r"konsumen|tuntut|scam)\b", re.I)
HUMAN_REQ = re.compile(r"\b(agen|manusia|operator|petugas|orang asli|bicara dengan|hubungi saya|komplain|complain)\b", re.I)
ORDER_RE = re.compile(r"\bORD-\d{4}\b", re.I)
PRIO = {"rendah": 0, "sedang": 1, "tinggi": 2}
RETR_STOP = {"apa", "apakah", "bagaimana", "gimana", "bisa", "ada", "tolong", "ingin", "itu", "ini", "kok", "sih", "ya"}
TOPICAL = {"refund", "produk_rusak", "status_pesanan", "pembayaran", "pembatalan", "ongkir", "ubah_alamat"}
ORDER_PROBLEM = ("tertahan", "gagal", "hilang", "tertunda")

EMPATHY = {"negatif": "Mohon maaf atas ketidaknyamanan yang Anda alami 🙏 ",
           "positif": "Terima kasih, senang mendengarnya! 😊 ", "netral": ""}
FALLBACK = ("Maaf, saya belum menemukan jawaban yang tepat. Bisa dijelaskan dengan kalimat lain? "
            "Atau ketik \"hubungi agen\" untuk berbicara dengan petugas kami.")


def mask_pii(text: str) -> str:
    for pat, rep in PII_PATTERNS:
        text = pat.sub(rep, text)
    return text


class Chatbot:
    INTENT_THRESHOLD = 0.30
    NEG_CONF = 0.60

    def __init__(self):
        db.init_db()
        self.sent = SentimentModel()
        self._lock = threading.Lock()
        self.reload_faq()

    # ---------- knowledge base ----------
    def reload_faq(self):
        faqs = db.rows("SELECT intent, questions, answer FROM faq")
        docs, owners = [], []
        for f in faqs:
            for q in json.loads(f["questions"]):
                docs.append(self._tok(q)); owners.append(f["intent"])
        vec = Tfidf((1, 1), min_df=1, max_features=5000).fit(docs)
        with self._lock:
            self.faq = {f["intent"]: f["answer"] for f in faqs}
            self.vec, self.owners, self.M = vec, owners, vec.transform(docs)

    @staticmethod
    def _tok(t):
        return [w for w in tokenize(t, normalize=True, negation=False, stem=True) if w not in RETR_STOP]

    def retrieve(self, text):
        with self._lock:
            vec, M, owners, faq = self.vec, self.M, self.owners, self.faq
        sims = M @ vec.transform([self._tok(text)])[0]
        i = int(sims.argmax())
        score = float(sims[i])
        if score < self.INTENT_THRESHOLD:
            return None, score, None
        return owners[i], score, faq[owners[i]]

    # ---------- escalation policy (rule-based) ----------
    def escalation(self, text, sent, intent, sid, order_problem=False):
        reasons, prio = [], "rendah"
        bump = lambda p: p if PRIO[p] > PRIO[prio] else prio
        neg = sent["label"] == "negatif" and sent["confidence"] >= self.NEG_CONF
        prev = db.rows("SELECT sentiment FROM messages WHERE session_id=? AND role='user' ORDER BY id DESC LIMIT 3", (sid,))
        prev_neg = sum(1 for r in prev if r["sentiment"] == "negatif")
        if URGENT.search(text):
            reasons.append("kata kunci eskalasi/ancaman terdeteksi"); prio = bump("tinggi")
        if HUMAN_REQ.search(text):
            reasons.append("pelanggan meminta agen manusia"); prio = bump("sedang")
        if neg and prev_neg >= 1:
            reasons.append("sentimen negatif berulang")
            prio = bump("tinggi" if (prev_neg >= 2 or sent["confidence"] >= 0.85) else "sedang")
        if neg and intent in ("produk_rusak", "refund"):
            reasons.append("keluhan negatif terkait produk/dana"); prio = bump("sedang")
        if neg and order_problem:
            reasons.append("pesanan bermasalah (tertahan/tertunda) & pelanggan kesal"); prio = bump("sedang")
        if neg and intent is None:
            reasons.append("sentimen negatif & pertanyaan tidak terjawab bot"); prio = bump("sedang")
        return reasons, prio

    def _ticket(self, sid, reasons, prio, summary):
        open_t = db.one("SELECT * FROM tickets WHERE session_id=? AND status!='resolved' ORDER BY id DESC LIMIT 1", (sid,))
        if open_t:
            new_p = prio if PRIO[prio] > PRIO[open_t["priority"]] else open_t["priority"]
            db.execute("UPDATE tickets SET priority=?, reason=?, updated_at=? WHERE id=?",
                       (new_p, "; ".join(reasons), db.now(), open_t["id"]))
            return open_t["id"], new_p, False
        tid = db.execute("INSERT INTO tickets(session_id,reason,priority,summary,created_at,updated_at) VALUES(?,?,?,?,?,?)",
                         (sid, "; ".join(reasons), prio, summary[:200], db.now(), db.now()))
        return tid, prio, True

    # ---------- main ----------
    def handle(self, sid: str, message: str) -> dict:
        safe = mask_pii(message.strip()[:MAX_MESSAGE_LEN])
        sent = self.sent.predict(safe)
        intent, score, answer = self.retrieve(safe)
        # pelanggan jelas kesal + kecocokan FAQ lemah & bukan topik keluhan -> jangan beri jawaban kaleng yang salah
        if (sent["label"] == "negatif" and sent["confidence"] >= self.NEG_CONF
                and intent and score < 0.65 and intent not in TOPICAL):
            intent, answer = None, None

        order_ids = ORDER_RE.findall(safe)
        order_txt, order_problem = "", False
        if order_ids:
            oid = order_ids[0].upper()
            o = db.one("SELECT * FROM orders WHERE order_id=?", (oid,))
            if o:
                order_problem = any(k in o["status"].lower() for k in ORDER_PROBLEM)
                order_txt = (f"Status pesanan {oid}: **{o['status']}**"
                             + (f" via {o['courier']} (resi {o['tracking_no']})" if o["courier"] not in (None, "-") else "")
                             + (f", estimasi: {o['eta']}." if o["eta"] not in (None, "-") else "."))
            else:
                order_txt = f"Nomor pesanan {oid} tidak ditemukan. Mohon periksa kembali nomornya."
            if intent is None:
                intent = "status_pesanan"

        reasons, prio = self.escalation(safe, sent, intent, sid, order_problem)
        uid = db.add_message(sid, "user", safe, sent["label"],
                             [sent["probs"]["negatif"], sent["probs"]["netral"], sent["probs"]["positif"]], intent)

        ticket = None
        if reasons:
            tid, tprio, is_new = self._ticket(sid, reasons, prio, safe)
            ticket = {"id": tid, "priority": tprio, "new": is_new, "reasons": reasons}

        parts = []
        if intent not in ("sapaan", "terima_kasih"):
            parts.append(EMPATHY[sent["label"]].strip())
        if order_txt:
            parts.append(order_txt)
        if intent and (intent != "status_pesanan" or not order_ids):
            parts.append(self.faq[intent] if intent in self.faq else answer)
        if not intent and not order_txt:
            parts.append(FALLBACK if not ticket else "Maaf, saya belum bisa menjawab ini sendiri.")
        if ticket:
            parts.append(f"Percakapan ini sudah saya teruskan ke tim agen kami (tiket #{ticket['id']}, prioritas {ticket['priority']}). "
                         "Agen manusia akan menindaklanjuti; layanan agen tersedia 08.00-21.00 WIB.")
        reply = " ".join(p for p in parts if p)

        bid = db.add_message(sid, "bot", reply, intent=intent)
        return {"session_id": sid, "reply": reply, "user_message_id": uid, "bot_message_id": bid,
                "sentiment": sent, "uncertain": sent["confidence"] < 0.5,
                "intent": {"name": intent, "score": round(score, 3)},
                "escalated": bool(ticket), "ticket": ticket}
