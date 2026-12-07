import numpy as np


def confusion(y, p, k=3):
    cm = np.zeros((k, k), dtype=int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    return cm


def report(y, p, labels):
    cm = confusion(y, p, len(labels))
    per = {}
    for i, name in enumerate(labels):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        per[name] = dict(precision=round(pr, 4), recall=round(rc, 4), f1=round(f1, 4), support=int(cm[i].sum()))
    return dict(accuracy=round(float((np.asarray(y) == np.asarray(p)).mean()), 4),
                macro_precision=round(float(np.mean([v["precision"] for v in per.values()])), 4),
                macro_recall=round(float(np.mean([v["recall"] for v in per.values()])), 4),
                macro_f1=round(float(np.mean([v["f1"] for v in per.values()])), 4),
                per_class=per, confusion_matrix=cm.tolist())
