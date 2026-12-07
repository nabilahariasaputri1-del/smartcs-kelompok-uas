"""
Generator dataset ulasan layanan/produk Bahasa Indonesia (SINTETIS, 3 kelas).
Dipakai agar proyek langsung jalan tanpa internet. UNTUK LAPORAN FINAL, GANTI/GABUNGKAN
dengan data nyata (lihat README bagian "Data nyata") — format: data/reviews.csv (text,label,split).

Pedoman anotasi: sentimen kalimat bertentangan ("A bagus tapi B jelek") ditentukan oleh
klausa TERAKHIR. Ada 3% label noise untuk mensimulasikan inkonsistensi anotator.
"""
import csv
import random
import zlib
from config import DATA_DIR

ASPECTS = {
    "produk": dict(
        nouns=["barangnya", "produknya", "kualitas produknya", "barang yang saya terima"],
        pos=["bagus", "sesuai deskripsi", "original", "awet", "mantap", "berkualitas", "persis seperti di foto", "memuaskan"],
        neg=["jelek", "rusak", "cacat", "tidak sesuai deskripsi", "palsu", "murahan", "mengecewakan", "ada yang pecah", "bekas"],
        neu=["sudah saya terima", "warna hitam", "ukuran M", "datang hari senin", "ada di dalam kardus"]),
    "pengiriman": dict(
        nouns=["pengirimannya", "kurirnya", "paketnya", "ekspedisinya"],
        pos=["cepat", "tiba lebih awal", "sampai tepat waktu", "ramah", "aman sampai tujuan", "gercep"],
        neg=["lambat", "lama banget", "telat", "nyasar", "sampai dalam keadaan rusak", "ngaret", "tidak kunjung sampai", "hilang"],
        neu=["lewat JNE", "dikirim dari Jakarta", "pakai nomor resi", "datang sore hari", "dititip ke satpam"]),
    "pelayanan": dict(
        nouns=["adminnya", "CS-nya", "pelayanannya", "customer service-nya", "penjualnya"],
        pos=["ramah", "responsif", "sangat membantu", "sabar", "fast respon", "solutif", "sopan"],
        neg=["cuek", "lambat balas", "tidak membantu", "kasar", "tidak responsif", "bikin emosi", "tidak solutif", "sombong"],
        neu=["membalas lewat chat", "buka jam 9", "menanyakan nomor pesanan", "meminta foto bukti"]),
    "harga": dict(
        nouns=["harganya", "harga produknya", "biayanya"],
        pos=["murah", "terjangkau", "sebanding dengan kualitas", "bersaing", "worth it", "miring"],
        neg=["mahal", "tidak sebanding", "kemahalan", "naik terus", "banyak biaya tersembunyi", "overprice"],
        neu=["seratus ribu", "sama dengan toko lain", "tertera di aplikasi", "ada diskon kemarin"]),
    "kemasan": dict(
        nouns=["packingnya", "kemasannya", "bungkusnya"],
        pos=["rapi", "aman", "tebal dan berlapis", "bagus banget", "cantik"],
        neg=["asal-asalan", "penyok", "sobek", "tipis", "berantakan", "bocor"],
        neu=["pakai kardus cokelat", "ada bubble wrap", "berwarna putih"]),
    "aplikasi": dict(
        nouns=["aplikasinya", "websitenya", "fitur pencariannya", "tampilan aplikasinya"],
        pos=["mudah dipakai", "lancar", "user friendly", "praktis", "enak dilihat", "simpel"],
        neg=["sering error", "lemot", "bikin pusing", "ribet", "sering force close", "penuh iklan", "bug terus"],
        neu=["baru diperbarui", "versi terbaru", "ada di playstore", "butuh koneksi internet"]),
    "pembayaran": dict(
        nouns=["pembayarannya", "proses bayarnya", "metode pembayarannya", "top up-nya"],
        pos=["mudah", "cepat terverifikasi", "lancar", "aman", "banyak pilihan"],
        neg=["gagal terus", "ribet", "saldo terpotong tapi pesanan tidak masuk", "lama verifikasi", "sering error", "tidak jelas"],
        neu=["lewat transfer bank", "pakai QRIS", "dengan e-wallet", "via virtual account"]),
    "refund": dict(
        nouns=["proses refundnya", "pengembalian dananya", "retur barangnya", "klaim garansinya"],
        pos=["cepat", "mudah", "tanpa ribet", "transparan", "diproses dengan baik"],
        neg=["berbelit-belit", "lama sekali", "dipersulit", "tidak jelas", "belum cair", "ditolak tanpa alasan"],
        neu=["sedang diproses", "diajukan kemarin", "butuh foto bukti", "maksimal 7 hari"]),
}
NEUTRAL_GENERIC = ["biasa aja", "lumayan lah", "standar saja", "ya segitu", "cukup lah", "so so"]
NEGATABLE_NEG = {"mengecewakan", "lambat", "lama", "mahal", "ribet", "jelek", "rusak", "lemot", "kasar", "cuek", "telat", "buruk", "sombong"}
NEGATABLE_POS = {"bagus", "cepat", "ramah", "murah", "mantap", "responsif", "rapi", "aman", "mudah", "lancar", "membantu"}

QUESTIONS = [
    "apakah masih ada stok warna lain", "bagaimana cara melacak pesanan saya", "jam operasional sampai jam berapa",
    "mau tanya ongkir ke Bandung berapa", "bisa ganti alamat pengiriman tidak", "nomor pesanan saya sudah saya kirim",
    "kapan promo berikutnya dimulai", "apakah bisa bayar di tempat", "tolong dicek status pesanan saya",
    "bagaimana cara mengajukan retur", "saya mau tanya prosedur garansi", "apakah ada voucher untuk pengguna baru",
    "halo selamat siang", "baik, saya tunggu kabar selanjutnya", "oke noted", "siap, terima info nya",
    "pesanan atas nama saya sudah dibayar kemarin", "bisa minta invoice nya", "ukuran apa saja yang tersedia",
    "apakah produk ini ready", "cara menghubungi kurir bagaimana", "alamat toko offline dimana",
    "saya ingin mengubah nomor telepon di akun", "bagaimana cara daftar akun baru", "apakah bisa kirim ke luar kota",
]
GEN_POS = ["terima kasih, sangat puas", "recommended seller", "pasti belanja lagi di sini", "top markotop", "mantul pokoknya",
           "puas banget", "pelayanan terbaik", "sukses terus ya", "senang belanja di sini", "luar biasa memuaskan"]
GEN_NEG = ["kecewa berat", "tidak akan belanja lagi", "penipu", "kapok belanja di sini", "zonk banget", "sangat mengecewakan",
           "buruk sekali", "parah banget", "jangan beli di sini", "pelayanan terburuk", "saya mau komplain", "bohong semua"]
PREFIX = {"pos": ["alhamdulillah ", "wah ", "puji tuhan "], "neg": ["astaga ", "duh ", "ya ampun ", "heran "],
          "neu": ["", ""], "any": ["", "", "", "", "jujur ", "menurut saya ", "overall ", "sumpah ", "buat saya ", "serius "]}
SUFFIX = {"pos": [" 👍", " 😍", "!!!", " :)"], "neg": [" 😡", " 😤", "!!!", " :("], "neu": ["", "?"],
          "any": ["", "", "", "", " banget", " sih", " deh", " nih", "...", " kak"]}
INTENS = ["", "", "", "sangat ", "banget ", "terlalu ", "benar-benar "]
REVSLANG = {"tidak": ["gak", "nggak", "ga", "tdk"], "banget": ["bgt"], "yang": ["yg"], "sudah": ["udah", "udh"],
            "dengan": ["dgn"], "saya": ["sy", "gue"], "tapi": ["tp"], "belum": ["blm"], "bagus": ["bgs"]}


def h(s):  # penentu phrase "test-only" (uji generalisasi ke frasa yang tak pernah dilihat saat latih)
    return zlib.crc32(s.encode()) % 100 < 15


def typo(w, rng):
    r = rng.random()
    if len(w) < 4:
        return w
    i = rng.randrange(1, len(w) - 1)
    if r < 0.35: return w[:i] + w[i + 1:]                 # hilang huruf
    if r < 0.65: return w[:i] + w[i] * 3 + w[i + 1:]      # huruf berulang
    return w[:i] + w[i + 1] + w[i] + w[i + 2:]            # tertukar


def noisy(text, rng):
    ws = text.split()
    out = []
    for w in ws:
        if w in REVSLANG and rng.random() < 0.5:
            w = rng.choice(REVSLANG[w])
        elif rng.random() < 0.06:
            w = typo(w, rng)
        out.append(w)
    t = " ".join(out)
    if rng.random() < 0.25:
        t = t.lower()
    elif rng.random() < 0.3:
        t = t.capitalize()
    return t


def clause(rng, label, aspect=None):
    """Satu klausa dengan sentimen `label`. Return (teks, [frasa kunci])."""
    asp = ASPECTS[aspect or rng.choice(list(ASPECTS))]
    noun = rng.choice(asp["nouns"])
    inten = rng.choice(INTENS)
    if label == "netral":
        if rng.random() < 0.3:
            q = rng.choice(QUESTIONS)
            return q, [q]
        if rng.random() < 0.25:
            p = rng.choice(NEUTRAL_GENERIC)
            return f"{noun} {p}", [p]
        p = rng.choice(asp["neu"])
        return f"{noun} {p}", [p]
    pool = asp["pos"] if label == "positif" else asp["neg"]
    opp = asp["neg"] if label == "positif" else asp["pos"]
    negatable = NEGATABLE_NEG if label == "positif" else NEGATABLE_POS
    r = rng.random()
    if r < 0.18:  # negasi: "tidak jelek" -> positif ; "tidak bagus" -> negatif
        cands = [w for w in opp if w in negatable]
        if cands:
            w = rng.choice(cands)
            neg_word = rng.choice(["tidak", "tidak", "kurang"]) if label == "negatif" else "tidak"
            if label == "positif" and neg_word == "kurang":
                neg_word = "tidak"
            return f"{noun} {neg_word} {w}", [w]
    if r < 0.30:
        g = rng.choice(GEN_POS if label == "positif" else GEN_NEG)
        return g, [g]
    p = rng.choice(pool)
    return f"{noun} {inten}{p}".replace("  ", " "), [p]


def make_sample(rng):
    label = rng.choice(["negatif", "netral", "positif"])
    keys = []
    r = rng.random()
    if r < 0.22 and label != "netral":  # kontras: klausa terakhir menentukan
        first_label = "negatif" if label == "positif" else "positif"
        a, b = rng.sample(list(ASPECTS), 2)
        t1, k1 = clause(rng, first_label, a)
        t2, k2 = clause(rng, label, b)
        text = f"{t1} {rng.choice(['tapi', 'namun', 'sayangnya', 'cuma', 'tp'])} {t2}"
        keys = k1 + k2
    elif r < 0.32 and label != "netral":  # dua klausa searah
        a, b = rng.sample(list(ASPECTS), 2)
        t1, k1 = clause(rng, label, a)
        t2, k2 = clause(rng, label, b)
        text = f"{t1} dan {t2}"
        keys = k1 + k2
    else:
        text, keys = clause(rng, label)
    key = "pos" if label == "positif" else "neg" if label == "negatif" else "neu"
    if rng.random() < 0.35:
        text = rng.choice(PREFIX[key]) + text
    if rng.random() < 0.45:
        text = text + rng.choice(SUFFIX[key])
    elif rng.random() < 0.4:
        text = text + rng.choice(SUFFIX["any"])
    text = noisy(text, rng)
    return text.strip(), label, keys


def main(n=6500, seed=7, noise=0.03):
    rng = random.Random(seed)
    seen, rows = set(), []
    labels = ["negatif", "netral", "positif"]
    while len(rows) < n:
        text, label, keys = make_sample(rng)
        k = text.lower()
        if k in seen:
            continue
        seen.add(k)
        if rng.random() < noise:
            label = rng.choice([l for l in labels if l != label])
        test_only = any(h(x) for x in keys)
        split = "test" if (test_only or rng.random() < 0.10) else "train"
        rows.append((text, label, split))
    rng.shuffle(rows)
    out = DATA_DIR / "reviews.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "split"])
        w.writerows(rows)
    from collections import Counter
    print(f"Dataset ditulis: {out} ({len(rows)} baris)")
    print("Distribusi label:", dict(Counter(r[1] for r in rows)))
    print("Distribusi split:", dict(Counter(r[2] for r in rows)))
    for r in rows[:12]:
        print("  ", r)


if __name__ == "__main__":
    main()
