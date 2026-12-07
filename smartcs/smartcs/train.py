"""
Training & evaluasi.  Jalankan:  python train.py
Eksperimen (semua diuji pada TEST SET yang sama):
  E0 Baseline : lowercase + unigram TF-IDF + MLP 1 hidden layer (64), tanpa regularisasi
  E1          : + normalisasi (slang, huruf berulang, emoji, stopword, stemming)
  E2          : + penanganan negasi + bigram
  E3 (FINAL)  : + 2 hidden layer (128-64) + dropout 0.3 + L2   -> disimpan sebagai model produksi
"""
import csv
import json
import random
import time

import numpy as np

from config import DATA_DIR, MODEL_DIR, REPORT_DIR, LABELS
from metrics import report
from nlp import Tfidf, tokenize
from nn import MLP

SEED = 42
EXPERIMENTS = [
    dict(name="E0 Baseline", normalize=False, negation=False, stem=False, ngram=(1, 1),
         hidden=[64], dropout=0.0, l2=0.0, lr=1e-3),
    dict(name="E1 +Normalisasi", normalize=True, negation=False, stem=True, ngram=(1, 1),
         hidden=[64], dropout=0.0, l2=0.0, lr=1e-3),
    dict(name="E2 +Negasi+Bigram", normalize=True, negation=True, stem=True, ngram=(1, 2),
         hidden=[64], dropout=0.0, l2=0.0, lr=1e-3),
    dict(name="E3 Final (2 layer+dropout+L2)", normalize=True, negation=True, stem=True, ngram=(1, 2),
         hidden=[128, 64], dropout=0.3, l2=1e-4, lr=1e-3),
]


def load_data():
    rows = list(csv.DictReader(open(DATA_DIR / "reviews.csv", encoding="utf-8")))
    lab = {l: i for i, l in enumerate(LABELS)}
    rows = [r for r in rows if r["label"] in lab and r["text"].strip()]
    has_split = all(r.get("split") in ("train", "test") for r in rows)
    rnd = random.Random(SEED)
    if not has_split:  # dataset nyata tanpa kolom split -> stratified 80/20
        by = {}
        for r in rows:
            by.setdefault(r["label"], []).append(r)
        for lst in by.values():
            rnd.shuffle(lst)
            for j, r in enumerate(lst):
                r["split"] = "test" if j < 0.2 * len(lst) else "train"
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    rnd.shuffle(train)
    nval = int(0.15 * len(train))
    val, train = train[:nval], train[nval:]
    f = lambda rs: ([r["text"] for r in rs], np.array([lab[r["label"]] for r in rs]))
    return f(train), f(val), f(test)


def run(exp, data, keep=False):
    (tr_t, ytr), (va_t, yva), (te_t, yte) = data
    tok = lambda ts: [tokenize(t, exp["normalize"], exp["negation"], exp["stem"]) for t in ts]
    t0 = time.time()
    vec = Tfidf(exp["ngram"], min_df=2, max_features=4000).fit(tok(tr_t))
    Xtr, Xva, Xte = (vec.transform(tok(x)) for x in (tr_t, va_t, te_t))
    net = MLP([Xtr.shape[1], *exp["hidden"], len(LABELS)], dropout=exp["dropout"], l2=exp["l2"], seed=SEED)
    print(f"\n== {exp['name']} | fitur={Xtr.shape[1]} | arsitektur={net.sizes}")
    hist = net.fit(Xtr, ytr, Xva, yva, epochs=80, lr=exp["lr"], batch=64, patience=8)
    pred = net.predict(Xte)
    rep = report(yte, pred, LABELS)
    rep["train_seconds"] = round(time.time() - t0, 1)
    rep["n_features"] = int(Xtr.shape[1])
    print(f"   TEST acc={rep['accuracy']:.4f} macroF1={rep['macro_f1']:.4f} ({rep['train_seconds']}s)")
    return (rep, hist, pred, net, vec) if keep else (rep, hist, pred)


def plots(results, hists, cms, errors_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["name"] for r in results]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(names)); w = 0.38
    ax.bar(x - w / 2, [r["accuracy"] for r in results], w, label="Accuracy", color="#7c5cff")
    ax.bar(x + w / 2, [r["macro_f1"] for r in results], w, label="Macro F1", color="#c6ff3d")
    for i, r in enumerate(results):
        ax.text(i - w / 2, r["accuracy"] + .005, f"{r['accuracy']:.3f}", ha="center", fontsize=8)
        ax.text(i + w / 2, r["macro_f1"] + .005, f"{r['macro_f1']:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=8)
    lo = min(min(r["accuracy"], r["macro_f1"]) for r in results)
    ax.set_ylim(max(0, lo - .08), 1.02); ax.legend(); ax.set_title("Baseline vs Perbaikan (Test Set)")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "experiment_comparison.png", dpi=140); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for ax, i, title in ((axs[0], 0, "Baseline"), (axs[1], len(cms) - 1, "Final")):
        cm = np.array(cms[i]); ax.imshow(cm, cmap="Purples")
        ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(LABELS); ax.set_yticklabels(LABELS)
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title(f"Confusion Matrix - {title}")
        for a in range(3):
            for b in range(3):
                ax.text(b, a, cm[a, b], ha="center", va="center", color="white" if cm[a, b] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=140); plt.close(fig)

    h = hists[-1]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(h["train_loss"], label="train loss"); ax.plot(h["val_loss"], label="val loss")
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy"); ax.legend(); ax.set_title("Kurva Training - Model Final")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "training_curve.png", dpi=140); plt.close(fig)


def main():
    MODEL_DIR.mkdir(exist_ok=True); REPORT_DIR.mkdir(exist_ok=True)
    if not (DATA_DIR / "reviews.csv").exists():
        import make_dataset; make_dataset.main()
    data = load_data()
    print(f"Data: train={len(data[0][0])} val={len(data[1][0])} test={len(data[2][0])}")
    results, hists, cms = [], [], []
    final = None
    for i, exp in enumerate(EXPERIMENTS):
        last = i == len(EXPERIMENTS) - 1
        out = run(exp, data, keep=last)
        rep, hist, pred = out[:3]
        if last:
            final = (exp, out[3], out[4], pred)
        rep["name"] = exp["name"]; rep["config"] = {k: v for k, v in exp.items() if k != "name"}
        results.append(rep); hists.append(hist); cms.append(rep["confusion_matrix"])

    exp, net, vec, pred = final
    net.save(MODEL_DIR / "sentiment_mlp.npz")
    json.dump(vec.to_dict(), open(MODEL_DIR / "vectorizer.json", "w"))
    json.dump(dict(labels=LABELS, normalize=exp["normalize"], negation=exp["negation"], stem=exp["stem"],
                   ngram=list(exp["ngram"]), hidden=exp["hidden"], metrics={k: results[-1][k] for k in ("accuracy", "macro_f1")}),
              open(MODEL_DIR / "meta.json", "w"), indent=2)
    json.dump(results, open(REPORT_DIR / "metrics.json", "w"), indent=2)

    # tabel markdown
    lines = ["| Eksperimen | Fitur | Accuracy | Macro-P | Macro-R | Macro-F1 |", "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['name']} | {r['n_features']} | {r['accuracy']:.4f} | {r['macro_precision']:.4f} | {r['macro_recall']:.4f} | {r['macro_f1']:.4f} |")
    lines += ["", "**Per-kelas (model final):**", "", "| Kelas | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for k, v in results[-1]["per_class"].items():
        lines.append(f"| {k} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {v['support']} |")
    (REPORT_DIR / "experiment_table.md").write_text("\n".join(lines), encoding="utf-8")

    # analisis kesalahan
    (te_t, yte) = data[2]
    errs = [(te_t[i], LABELS[yte[i]], LABELS[pred[i]]) for i in range(len(yte)) if yte[i] != pred[i]]
    with open(REPORT_DIR / "error_analysis.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["text", "actual", "predicted"]); w.writerows(errs)
    print(f"\nKesalahan model final: {len(errs)}/{len(yte)}. Contoh:")
    for e in errs[:8]:
        print("  ", e)
    try:
        plots(results, hists, cms, None)
    except Exception as e:  # matplotlib opsional
        print("Grafik dilewati:", e)
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
