"""
Komponen NLP (metode AI #1):
  - normalisasi teks Bahasa Indonesia (slang, huruf berulang, emoji, stopword)
  - stemming ringan berbasis aturan
  - penanganan negasi ("tidak bagus" -> not_bagus)
  - TF-IDF unigram + bigram (diimplementasikan dari nol)
"""
import math
import re
from collections import Counter

import numpy as np

SLANG = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak", "enggak": "tidak",
    "gk": "tidak", "tdk": "tidak", "tak": "tidak", "engga": "tidak",
    "bgt": "banget", "bngt": "banget", "bgd": "banget", "bgtt": "banget",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "udh": "sudah", "udah": "sudah",
    "sdh": "sudah", "blm": "belum", "krn": "karena", "karna": "karena", "utk": "untuk",
    "sy": "saya", "aq": "saya", "gue": "saya", "gw": "saya", "kmrn": "kemarin",
    "jg": "juga", "jgn": "jangan", "lbh": "lebih", "trs": "terus", "tp": "tapi",
    "namun": "tapi", "tetapi": "tapi", "sayangnya": "tapi", "cuma": "tapi",
    "bgs": "bagus", "bagu": "bagus", "mantul": "mantap", "mantab": "mantap",
    "kece": "keren", "okeh": "ok", "oke": "ok", "makasih": "terimakasih",
    "thanks": "terimakasih", "thx": "terimakasih", "trims": "terimakasih",
    "adm": "admin", "brg": "barang", "recomended": "recommended",
    "rekomen": "recommended", "rekomendasi": "recommended", "lemot": "lambat",
    "lelet": "lambat", "lola": "lambat", "ngaret": "lambat", "telat": "lambat",
    "zonk": "kecewa", "gercep": "cepat", "kapok": "kecewa", "parah": "buruk",
    "murahan": "jelek", "ribet": "sulit", "susah": "sulit", "rusak": "rusak",
    "pesenan": "pesanan", "pesen": "pesan", "pengen": "ingin", "mau": "ingin",
    "kak": "", "kakak": "", "min": "", "gan": "", "sis": "",
}

STEM_EXC = {
    "mengecewakan": "kecewa", "kekecewaan": "kecewa", "kecewa": "kecewa",
    "memuaskan": "puas", "kepuasan": "puas", "puas": "puas",
    "membantu": "bantu", "bantuan": "bantu", "dibantu": "bantu",
    "menipu": "tipu", "penipu": "tipu", "penipuan": "tipu", "ditipu": "tipu",
    "pengiriman": "kirim", "dikirim": "kirim", "kiriman": "kirim", "pengirimannya": "kirim",
    "pelayanan": "layan", "melayani": "layan", "pembayaran": "bayar", "dibayar": "bayar",
    "pembatalan": "batal", "dibatalkan": "batal", "pengembalian": "kembali",
    "merugikan": "rugi", "menyebalkan": "sebal", "menjengkelkan": "jengkel",
    "memudahkan": "mudah", "kemudahan": "mudah", "mudah": "mudah",
    "mempersulit": "sulit", "dipersulit": "sulit", "berbelit": "belit",
    "bermasalah": "masalah", "kemasan": "kemas", "packing": "kemas", "packingnya": "kemas",
    "terimakasih": "terimakasih", "responsif": "responsif", "murah": "murah",
    "terjangkau": "terjangkau", "terbaik": "terbaik", "berkualitas": "kualitas",
    "tepat": "tepat", "terlambat": "lambat", "kemahalan": "mahal", "mahal": "mahal",
}

PROTECT = {
    "diskon", "dimana", "terima", "berapa", "belum", "beli", "bisa", "bukan", "bagus",
    "banget", "pesan", "pesanan", "mungkin", "kemarin", "kenapa", "ketika", "kembali",
    "keren", "kurang", "terlalu", "terbaru", "terus", "dengan", "dalam", "bener", "benar",
    "memang", "menurut", "mengapa", "member", "memo", "menu", "berat", "bersih", "belanja",
    "dikit", "dapat", "dapet", "diganti", "ditolak", "terkirim", "tercepat", "peduli",
}

STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "pada", "ini", "itu", "adalah",
    "saya", "aku", "kami", "kita", "anda", "juga", "atau", "karena", "sih", "deh", "nih",
    "dong", "lah", "kok", "ya", "yaa", "lagi", "sudah", "akan", "oleh", "dia", "mereka",
    "nya", "pun", "si", "sang", "dalam", "agar", "supaya", "kalau", "jika", "bila", "maka",
    "saat", "ketika", "sebuah", "para", "itu", "tersebut", "kemarin", "hari", "jam", "toko",
}

NEGATORS = {"tidak", "bukan", "belum", "jangan", "kurang"}
CLAUSE_BREAK = {"|", "tapi"}

EMO_NEG = "😡🤬😤😠👎😞😢😭😒🤮💔😩😫"
EMO_POS = "😍😊👍🥰😁❤😄🙏🤩😘👏🔥💯"


def stem_word(w: str) -> str:
    if w in STEM_EXC:
        return STEM_EXC[w]
    if w in PROTECT or len(w) <= 4 or "_" in w:
        return w
    for suf in ("nya", "lah", "kah", "kan", "pun"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[: -len(suf)]
            break
    for pre in ("meng", "peng", "mem", "pem", "men", "pen", "me", "pe", "ber", "ter", "di"):
        if w.startswith(pre) and len(w) - len(pre) >= 4:
            w = w[len(pre):]
            break
    return w


def tokenize(text: str, normalize: bool = True, negation: bool = True, stem: bool = True):
    """Ubah teks mentah -> list token. Dengan normalize=False hanya lowercase + split (baseline)."""
    t = text.lower()
    if not normalize:
        return re.findall(r"[a-z0-9]+", t)

    t = re.sub(r"https?://\S+", " ", t)
    for ch in EMO_NEG:
        t = t.replace(ch, " emoji_neg ")
    for ch in EMO_POS:
        t = t.replace(ch, " emoji_pos ")
    t = re.sub(r"\b([a-z]+)2\b", r"\1", t)          # bagus2 -> bagus
    t = re.sub(r"[.,;!?\n]+", " | ", t)             # batas klausa
    t = re.sub(r"[^a-z0-9_|\s]", " ", t)
    t = re.sub(r"\b\d+\b", " ", t)

    tokens = []
    for w in t.split():
        if w == "|":
            tokens.append("|")
            continue
        w = re.sub(r"(.)\1{2,}", r"\1", w)          # bagusssss -> bagus
        w = SLANG.get(w, w)
        if not w:
            continue
        if stem:
            w = stem_word(w)
        if w in STOPWORDS:
            continue
        tokens.append(w)

    if negation:
        out, scope = [], 0
        for w in tokens:
            if w in CLAUSE_BREAK:
                scope = 0
                out.append(w)
            elif w in NEGATORS:
                scope = 2
                out.append(w)
            elif scope > 0:
                out.append("not_" + w)
                scope -= 1
            else:
                out.append(w)
        tokens = out
    return [w for w in tokens if w != "|"]


class Tfidf:
    """TF-IDF (sublinear tf, idf smooth, L2 norm) dengan n-gram — tanpa sklearn."""

    def __init__(self, ngram_range=(1, 1), min_df=2, max_features=4000):
        self.ngram_range = tuple(ngram_range)
        self.min_df = min_df
        self.max_features = max_features
        self.vocab, self.idf = {}, None

    def _grams(self, toks):
        lo, hi = self.ngram_range
        out = list(toks) if lo == 1 else []
        for n in range(max(2, lo), hi + 1):
            out += [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        return out

    def fit(self, docs):
        df = Counter()
        for d in docs:
            df.update(set(self._grams(d)))
        items = [(t, c) for t, c in df.items() if c >= self.min_df]
        items.sort(key=lambda x: (-x[1], x[0]))
        items = items[: self.max_features]
        self.vocab = {t: i for i, (t, _) in enumerate(items)}
        N = len(docs)
        self.idf = np.array([math.log((1 + N) / (1 + c)) + 1 for _, c in items], dtype=np.float32)
        return self

    def transform(self, docs):
        X = np.zeros((len(docs), len(self.vocab)), dtype=np.float32)
        for i, d in enumerate(docs):
            for t, c in Counter(self._grams(d)).items():
                j = self.vocab.get(t)
                if j is not None:
                    X[i, j] = (1 + math.log(c)) * self.idf[j]
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return X / norms

    def to_dict(self):
        return {"ngram_range": list(self.ngram_range), "min_df": self.min_df,
                "max_features": self.max_features, "vocab": self.vocab,
                "idf": self.idf.tolist()}

    @classmethod
    def from_dict(cls, d):
        v = cls(tuple(d["ngram_range"]), d["min_df"], d["max_features"])
        v.vocab = d["vocab"]
        v.idf = np.array(d["idf"], dtype=np.float32)
        return v
