"""RAVDESS speaker-independent SER: simulated PQC representation vs supervised LDA representation (both 8-d max, same SVM head)."""
import io, json, math, os, sys, time, zipfile
import numpy as np, requests
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip"
SEEDS, NQ, SR = [42, 43, 44], 8, 16000
t0 = time.time()

def download(path="ravdess.zip"):
    """Stream the zip with timeout and retry/backoff on 429/5xx."""
    if os.path.exists(path):
        return path
    for k in range(6):
        try:
            r = requests.get(URL, stream=True, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(str(r.status_code))
            r.raise_for_status()
            with open(path, "wb") as f:
                for ch in r.iter_content(1 << 20):
                    f.write(ch)
            return path
        except (requests.RequestException, OSError) as e:
            print("download retry", k, e); time.sleep(2 ** k * 3)
    sys.exit("download failed")

def mel_fb(nf=40, nfft=512):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    pts = 700 * (10 ** (np.linspace(0, mel(SR / 2), nf + 2) / 2595) - 1)
    b = np.floor((nfft + 1) * pts / SR).astype(int)
    fb = np.zeros((nf, nfft // 2 + 1))
    for i in range(nf):
        l, c, r = b[i], b[i + 1], b[i + 2]
        fb[i, l:c] = (np.arange(l, c) - l) / max(c - l, 1)
        fb[i, c:r] = (r - np.arange(c, r)) / max(r - c, 1)
    return fb
FB = mel_fb()

def features(x):
    """MFCC(13)+delta mean/std -> 52 features; low-energy frames dropped."""
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    x = np.pad(x, (0, max(0, 400 - len(x))))
    fr = np.lib.stride_tricks.sliding_window_view(x, 400)[::160] * np.hamming(400)
    en = 10 * np.log10((fr ** 2).sum(1) + 1e-10)
    mf = dct(np.log(np.abs(np.fft.rfft(fr, 512)) ** 2 @ FB.T + 1e-10), norm="ortho", axis=1)[:, :13]
    d = np.gradient(mf, axis=0)
    keep = en > en.max() - 35
    z = np.hstack([mf, d])[keep]
    return np.concatenate([z.mean(0), z.std(0)])

def load():
    X, y, a = [], [], []
    with zipfile.ZipFile(download()) as zf:
        for n in sorted(zf.namelist()):
            if not n.endswith(".wav"):
                continue
            p = os.path.basename(n)[:-4].split("-")
            sr, w = wavfile.read(io.BytesIO(zf.read(n)))
            w = w.astype(np.float64) / 32768
            w = w.mean(1) if w.ndim > 1 else w
            g = math.gcd(SR, sr)
            X.append(features(resample_poly(w, SR // g, sr // g)))
            y.append(int(p[2])); a.append(int(p[6]))
    return np.array(X), np.array(y), np.array(a)

# ---- numpy statevector simulation of the 8-qubit circuit ----
def gate1(s, U, q):
    s = s.reshape((-1,) + (2,) * NQ)
    return np.moveaxis(np.tensordot(U, s, axes=([1], [q + 1])), 0, q + 1).reshape(-1, 2 ** NQ)

def cnot(s, c, t):
    s = s.reshape((-1,) + (2,) * NQ).copy()
    sel = [slice(None)] * (NQ + 1); sel[c + 1] = 1
    s[tuple(sel)] = np.flip(s[tuple(sel)], axis=(t if t < c else t - 1) + 1)
    return s.reshape(-1, 2 ** NQ)

def ry(t): return np.array([[math.cos(t / 2), -math.sin(t / 2)], [math.sin(t / 2), math.cos(t / 2)]], complex)
def rz(t): return np.diag([np.exp(-1j * t / 2), np.exp(1j * t / 2)])

class QuantumMap(BaseEstimator, TransformerMixin):
    """PCA components -> RY angle encoding -> fixed random RY/RZ+CNOT-ring layers -> <Z_i> (8 values)."""
    def __init__(self, seed=42, layers=3):
        self.seed, self.layers = seed, layers
    def fit(self, X, y=None):
        self.lo_, self.hi_ = X.min(0), X.max(0)
        rng = np.random.default_rng(self.seed)
        M = np.eye(2 ** NQ, dtype=complex)  # rows = basis states; build circuit matrix once
        for _ in range(self.layers):
            for q in range(NQ):
                M = gate1(gate1(M, ry(rng.uniform(0, 2 * np.pi)), q), rz(rng.uniform(0, 2 * np.pi)), q)
            for q in range(NQ):
                M = cnot(M, q, (q + 1) % NQ)
        self.M_ = M
        bits = (np.arange(2 ** NQ)[:, None] >> (NQ - 1 - np.arange(NQ))) & 1
        self.Z_ = 1 - 2 * bits
        return self
    def transform(self, X):
        th = np.clip((X - self.lo_) / (self.hi_ - self.lo_ + 1e-12), 0, 1) * np.pi
        psi = np.ones((len(X), 1), complex)
        for q in range(NQ):
            v = np.stack([np.cos(th[:, q] / 2), np.sin(th[:, q] / 2)], 1)
            psi = (psi[:, :, None] * v[:, None, :]).reshape(len(X), -1)
        return (np.abs(psi @ self.M_) ** 2) @ self.Z_

def evaluate(pipe, Xtr, ytr, gtr, Xte, yte):
    """Speaker-grouped CV tuning on train only; test used once for prediction."""
    grid = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1, 1]}
    gs = GridSearchCV(pipe, grid, cv=GroupKFold(6), scoring="f1_macro", n_jobs=-1).fit(Xtr, ytr, groups=gtr)
    p = gs.predict(Xte)
    return [f1_score(yte, p, average="macro"), accuracy_score(yte, p), recall_score(yte, p, average=None).min()]

X, y, act = load()
print(f"features {X.shape} in {time.time() - t0:.0f}s")
if len(X) < 1000 or not np.isfinite(X).all():
    sys.exit("insufficient data")
tr, te = act <= 18, act >= 19  # speaker-independent split
Xtr, ytr, gtr, Xte, yte = X[tr], y[tr], act[tr], X[te], y[te]

res = {"baseline": [], "improved": []}
for s in SEEDS:
    base = make_pipeline(StandardScaler(), PCA(NQ, random_state=s), QuantumMap(seed=s), SVC(kernel="rbf", random_state=s))
    imp = make_pipeline(StandardScaler(), LDA(n_components=7), SVC(kernel="rbf", random_state=s))
    res["baseline"].append(evaluate(base, Xtr, ytr, gtr, Xte, yte))
    res["improved"].append(evaluate(imp, Xtr, ytr, gtr, Xte, yte))
    print(f"seed {s}: baseline {res['baseline'][-1]} improved {res['improved'][-1]}", flush=True)

m = {}
for k, v in res.items():
    v = np.array(v)
    m[f"{k}_score"], m[f"{k}_score_std"] = float(v[:, 0].mean()), float(v[:, 0].std())
    m[f"{k}_f1"] = m[f"{k}_score"]
    m[f"{k}_accuracy"], m[f"{k}_worst_class_recall"] = float(v[:, 1].mean()), float(v[:, 2].mean())
m["improvement"] = m["improved_score"] - m["baseline_score"]
if not all(np.isfinite(list(m.values()))):
    sys.exit("non-finite metrics")

os.makedirs("figures", exist_ok=True)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
names = ["macro-F1", "accuracy", "worst recall"]
ks = ["score", "accuracy", "worst_class_recall"]
plt.bar(np.arange(3) - 0.2, [m["baseline_" + k] for k in ks], 0.4, label="PQC (simulated) + SVM")
plt.bar(np.arange(3) + 0.2, [m["improved_" + k] for k in ks], 0.4, label="LDA + SVM")
plt.xticks(range(3), names); plt.legend(); plt.title("RAVDESS held-out actors 19-24")
plt.savefig("figures/comparison.png", dpi=120, bbox_inches="tight")

json.dump({
    "question": "Can a size-matched, supervised classical 8-dimensional representation beat a simulated parameterised-quantum-circuit representation of the same size at speaker-independent speech emotion recognition on RAVDESS?",
    "method": "MFCC+delta mean/std features (numpy/scipy), speaker split (actors 1-18 train, 19-24 test), 8 emotion classes; both representations feed the same speaker-grouped-CV-tuned RBF-SVM.",
    "dataset": {"name": "RAVDESS speech audio (Actors 01-24)", "source_url": URL, "n_rows": int(len(X)),
                "n_train": int(tr.sum()), "n_test": int(te.sum()), "same_as_paper": False, "baseline_is_papers_method": False},
    "metric_name": "macro-F1 on held-out actors", "higher_is_better": True,
    "baseline": "Standardize -> PCA to 8 -> RY angle encoding -> numpy-simulated 8-qubit circuit (3 fixed random RY/RZ + CNOT-ring layers, random per seed) -> 8 Pauli-Z expectations -> CV-tuned RBF-SVM.",
    "improved": "Standardize -> LDA (7 dims, the maximum for 8 classes, supervised) -> same CV-tuned RBF-SVM.",
    "metrics": m,
    "notes": "Split is by actor (not stratified by class; classes are near-balanced per actor), so the test set has only 6 speakers and estimates are noisy. LDA and SVM are deterministic, so improved std reflects no randomness; baseline varies with the PCA/circuit seed. The quantum circuit is a classical simulation with a random untrained circuit, not the paper's exact architecture. Silent frames are trimmed with a simple energy threshold. Hyper-parameters (C, gamma) tuned only by 6-fold actor-grouped CV on training actors.",
}, open("results.json", "w", encoding="utf-8"), indent=2)
print("done", json.dumps(m, indent=1), f"{time.time() - t0:.0f}s")
