# Smart CS — Chatbot Customer Service dengan AI Sentiment Analysis
UAS Kecerdasan Artifisial 2026 · Topik 06 *AI Sentiment Analysis* (NLP + Deep Learning)

Chatbot CS yang **membaca emosi pelanggan** (negatif / netral / positif, Bahasa Indonesia), menjawab FAQ dari
database, mengecek status pesanan, dan **mengeskalasi otomatis ke agen manusia** lewat sistem tiket saat pelanggan kesal.

## Quick start
```bash
pip install -r requirements.txt     # numpy (+ matplotlib untuk grafik)
python make_dataset.py              # (opsional) buat dataset sintetis -> data/reviews.csv
python train.py                     # latih + evaluasi baseline vs perbaikan -> models/ & reports/
python server.py                    # buka http://127.0.0.1:8000
python tests/test_api.py            # 19 tes end-to-end (DB sementara)
```
Env opsional: `ADMIN_KEY` (default `admin123`, **ganti!**), `PORT`, `HOST`, `DB_PATH`.
Dashboard agen: tab "Dashboard Agen" → masukkan admin key. Coba pesanan demo `ORD-1001` … `ORD-1005`.

## Arsitektur
```
Pelanggan ─► Web UI ─► REST API (server.py)
                          │
                          ▼
                   Chatbot (chatbot.py)
     ┌────────────────────┼─────────────────────────┐
     ▼                    ▼                         ▼
Sentimen (NLP+ANN)   Intent retrieval          Kebijakan eskalasi
nlp.py + nn.py       TF-IDF cosine → FAQ       (rule-based) → tiket
     └────────────────────┴───────────┬─────────────┘
                                      ▼
                        SQLite (db.py): sessions, messages,
                        tickets, faq, orders, feedback
```
**Metode AI:** (1) **NLP** — normalisasi slang/typo/emoji, stemming ringan, penanganan negasi, TF-IDF uni+bigram
(dari nol); (2) **Deep Learning** — MLP/ANN dari nol (ReLU, softmax, dropout, L2, Adam, early stopping);
(3) pendukung: retrieval intent TF-IDF cosine + **rule-based** policy eskalasi.

## API
| Method | Endpoint | Auth | Fungsi |
|---|---|---|---|
| GET | `/api/health` | – | status & metrik model |
| POST | `/api/sentiment` `{text}` | – | klasifikasi sentimen saja |
| POST | `/api/chat` `{session_id?, message}` | – | balasan bot + sentimen + intent + tiket |
| GET | `/api/history/<sid>?after=<id>` | – | riwayat/polling (termasuk balasan agen) |
| POST | `/api/feedback` `{message_id, rating:±1}` | – | 👍/👎 pada jawaban bot |
| GET | `/api/tickets[?status=]`, `/api/tickets/<id>` | admin | daftar/detail tiket |
| PATCH | `/api/tickets/<id>` `{status, resolved_note}` | admin | ubah status tiket |
| POST | `/api/tickets/<id>/reply` `{text}` | admin | agen membalas pelanggan |
| GET | `/api/stats` | admin | statistik sentimen, tiket, topik, feedback |
| GET/POST | `/api/faq` | admin | lihat / tambah-ubah knowledge base (langsung aktif) |

Admin: header `X-Admin-Key: <ADMIN_KEY>`. Contoh:
```bash
curl -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
     -d '{"message":"pengiriman lama banget, kecewa!"}'
```

## Database (SQLite, `data/smartcs.db` dibuat otomatis)
`sessions` · `messages` (teks ter-masking + label/probabilitas sentimen + intent) · `tickets` (prioritas, status) ·
`faq` (knowledge base, bisa diedit lewat API) · `orders` (data demo) · `feedback`.

## Pemetaan ke Tugas UAS
| Tugas | Luaran | Lokasi |
|---|---|---|
| 01 Problem & Solution Design | arsitektur, alur | bagian Arsitektur ini; *isi problem statement, kebutuhan user, indikator sukses di laporan* |
| 02 Dataset & Knowledge | dataset, data dictionary, preprocessing | `data/reviews.csv` (text,label,split), `make_dataset.py`, `nlp.py`, `data/faq_seed.json` |
| 03 AI Model Development | source code + model | `nlp.py`, `nn.py`, `train.py`, `sentiment.py`, `chatbot.py` |
| 04 Evaluation & Improvement | tabel, grafik, error analysis, baseline vs improved | `reports/` |
| 05 Responsible AI | risiko & mitigasi | bagian di bawah |
| 06 Demo | prototipe jalan | `python server.py` |

**Data dictionary** — `text`: ulasan/pesan pelanggan; `label`: negatif/netral/positif; `split`: train/test.
Preprocessing: lowercase → hapus URL/angka → emoji→token → `bagus2`→`bagus` → huruf berulang → kamus slang → stemming → stopword → penanda negasi (`tidak bagus`→`tidak not_bagus`) → TF-IDF 1–2 gram (maks 4000 fitur).
Split: test set berisi frasa yang **tidak pernah muncul di train** (uji generalisasi); val (15% dari train) untuk early stopping.

## Hasil evaluasi (test set 1.628 sampel; seed tetap → reproducible)
| Eksperimen | Fitur | Accuracy | Macro-F1 |
|---|---|---|---|
| E0 Baseline (lowercase, unigram, MLP 1 layer) | 539 | 0.7187 | 0.7201 |
| E1 + normalisasi slang/typo/emoji/stem | 406 | 0.7770 | 0.7696 |
| E2 + negasi + bigram | 1960 | 0.7924 | 0.7873 |
| **E3 Final** (2 hidden 128-64, dropout 0.3, L2) | 1960 | **0.8225** | **0.8235** |

Grafik & confusion matrix: `reports/*.png`; analisis kesalahan: `reports/error_analysis.csv`.

## ⚠️ Jujur soal data — WAJIB dibaca
Dataset bawaan **sintetis** (dibuat dari template karena dibuat tanpa akses internet). Skor val (~94%) jauh di atas
test (82%) karena test berisi frasa baru — itu gap generalisasi yang wajar dibahas. **Untuk laporan final**, ganti/gabungkan
dengan data nyata, mis. **SmSA (IndoNLU)**, ulasan Tokopedia/Shopee di Kaggle, atau ulasan Play Store hasil scraping yang sah.
Cukup simpan sebagai `data/reviews.csv` berkolom `text,label` (label: negatif/netral/positif; kolom `split` boleh kosong →
otomatis stratified 80/20), lalu `python train.py`. Angka di atas akan berubah — gunakan angka dari data nyata di laporan.

## Responsible AI (Tugas 05)
| Pertanyaan | Mitigasi di sistem |
|---|---|
| Data sah & etis? | Data sintetis bebas data pribadi; untuk data nyata gunakan dataset berlisensi terbuka / persetujuan pengguna |
| Bias & kesalahan merugikan? | Slang daerah, sarkasme, campur bahasa Inggris rawan salah; kesalahan terburuk = keluhan salah dikira netral → ada rule kata-kunci eskalasi + eskalasi sentimen berulang (tidak bergantung model saja); UI menandai keyakinan model < 50% |
| Privasi & keamanan? | Email/telepon/nomor panjang di-masking **sebelum** diproses & disimpan; query SQL berparameter; admin lewat key (`hmac.compare_digest`); validasi input & batas ukuran; error internal tidak dibocorkan |
| Keterbatasan? | Hanya 3 kelas; tidak paham sarkasme/konteks multi-kalimat panjang; data sintetis; intent hanya sebatas FAQ; server `http.server` untuk demo (produksi: gunicorn/uvicorn + HTTPS + auth sungguhan) |
| Pengawasan manusia? | Eskalasi otomatis → tiket → agen dapat membaca percakapan, membalas, dan menutup tiket; bot menyatakan dirinya AI; feedback 👍/👎 |

## Struktur
```
config.py  nlp.py  nn.py  metrics.py  make_dataset.py  train.py   # NLP + model + training
sentiment.py  chatbot.py  db.py  server.py                       # layanan, DB, API
static/index.html   data/{reviews.csv,faq_seed.json}   models/   reports/   tests/test_api.py
```
