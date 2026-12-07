"""
Deep Learning (metode AI #2): Multi-Layer Perceptron (ANN) dari nol dengan numpy.
ReLU + Softmax, dropout, L2, optimizer Adam, mini-batch, early stopping.
"""
import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, sizes, dropout=0.0, l2=0.0, seed=42):
        self.sizes, self.dropout, self.l2 = list(sizes), dropout, l2
        self.rng = np.random.default_rng(seed)
        self.W = [(self.rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32)
                  for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b, dtype=np.float32) for b in sizes[1:]]

    # ---------- forward ----------
    def _forward(self, X, train=False):
        acts, masks, relus = [X], [], []
        a = X
        for i in range(len(self.W) - 1):
            z = a @ self.W[i] + self.b[i]
            r = z > 0
            a = z * r
            m = None
            if train and self.dropout > 0:
                m = ((self.rng.random(a.shape) >= self.dropout) / (1 - self.dropout)).astype(np.float32)
                a = a * m
            relus.append(r); masks.append(m); acts.append(a)
        logits = a @ self.W[-1] + self.b[-1]
        return logits, acts, masks, relus

    def predict_proba(self, X):
        return softmax(self._forward(X, train=False)[0])

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def loss(self, X, y):
        P = self.predict_proba(X)
        return float(-np.log(P[np.arange(len(y)), y] + 1e-9).mean())

    # ---------- training ----------
    def fit(self, Xtr, ytr, Xva, yva, epochs=60, lr=1e-3, batch=64, patience=8,
            class_weight=None, verbose=True):
        n, K = len(Xtr), self.sizes[-1]
        cw = np.ones(K, dtype=np.float32) if class_weight is None else np.asarray(class_weight, np.float32)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t, best, best_params, bad = 0, 1e9, None, 0
        hist = {"train_loss": [], "val_loss": [], "val_acc": []}
        L = len(self.W)

        for ep in range(1, epochs + 1):
            perm = self.rng.permutation(n)
            tot = 0.0
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                Xb, yb = Xtr[idx], ytr[idx]
                B = len(idx)
                logits, acts, masks, relus = self._forward(Xb, train=True)
                P = softmax(logits)
                sw = cw[yb]
                tot += float((-np.log(P[np.arange(B), yb] + 1e-9) * sw).sum())
                Y = np.zeros_like(P); Y[np.arange(B), yb] = 1
                delta = (P - Y) * sw[:, None] / B
                gW, gb = [None] * L, [None] * L
                for i in reversed(range(L)):
                    gW[i] = acts[i].T @ delta + self.l2 * self.W[i]
                    gb[i] = delta.sum(0)
                    if i > 0:
                        da = delta @ self.W[i].T
                        if masks[i - 1] is not None:
                            da = da * masks[i - 1]
                        delta = da * relus[i - 1]
                # Adam
                t += 1
                grads = gW + gb
                for k, (p, g) in enumerate(zip(params, grads)):
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g * g
                    mh = m[k] / (1 - 0.9 ** t)
                    vh = v[k] / (1 - 0.999 ** t)
                    p -= lr * mh / (np.sqrt(vh) + 1e-8)

            vl = self.loss(Xva, yva)
            va = float((self.predict(Xva) == yva).mean())
            hist["train_loss"].append(tot / n); hist["val_loss"].append(vl); hist["val_acc"].append(va)
            if verbose and (ep == 1 or ep % 5 == 0):
                print(f"    epoch {ep:3d} | train_loss {tot/n:.4f} | val_loss {vl:.4f} | val_acc {va:.4f}")
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_params = [p.copy() for p in params]
            else:
                bad += 1
                if bad >= patience:
                    if verbose:
                        print(f"    early stop di epoch {ep} (best val_loss {best:.4f})")
                    break
        if best_params is not None:
            for p, bp in zip(params, best_params):
                p[...] = bp
        return hist

    # ---------- io ----------
    def save(self, path):
        d = {f"W{i}": w for i, w in enumerate(self.W)}
        d.update({f"b{i}": b for i, b in enumerate(self.b)})
        np.savez(path, sizes=np.array(self.sizes), **d)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        net = cls(z["sizes"].tolist())
        net.W = [z[f"W{i}"] for i in range(len(net.W))]
        net.b = [z[f"b{i}"] for i in range(len(net.b))]
        return net
