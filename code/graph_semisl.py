"""
graph_semisl.py - SSL Wave 3 Track G: graph-based and classical semi-supervised learning on frozen SSL features.

Features: 512-d pooled ResNet-18 features of the Crop36 train (26,716) and test (6,699) crops, after re-estimating
the BN statistics on the train crops (labels unused) - the knn_bn protocol of final_eval.py (knn_diag.recompute_bn).
Labeled set: the crops of the labeled images of ~/SSL_Wave2/roots/<ratio> (semisl_cls.load_data, the same split as
the classification and detection runs). Test labels are used for the score only.

Methods (all on L2-normalised features unless noted; test nodes are part of the graph / EM as unlabeled nodes,
i.e. transductive, labels never read):
  knn        labeled-only kNN, k 10 (fewer if fewer labeled), cosine, uniform vote - the gate baseline
  lp         Label Propagation (Zhu & Ghahramani 2002), sklearn kernel knn, k 10, hard clamp, max_iter 1000
  ls         Label Spreading (Zhou et al. 2004), sklearn kernel knn, k 10, alpha 0.2, max_iter 1000
  gcn        2-layer GCN (Kipf & Welling 2017) on the symmetric k-10 cosine graph + self loops, D^-1/2 A D^-1/2,
             hidden 64, dropout 0.5, Adam 0.01, wd 5e-4 (first layer), 200 epochs, last epoch reported
  cotrain    Co-Training (Blum & Mitchell 1998), view 1 Barlow200, view 2 VICReg200 (PCA 128 each), logistic
             regression per view; 20 rounds, each view adds its 5 most confident crops per class from a pool of
             5,000 unlabeled train crops to the shared labeled set; test = argmax(p1 x p2). Backbone name "pair".
  tritrain   Tri-Training (Zhou & Li 2005), 3 logistic regressions on bootstrap samples (PCA 128), the paper's
             error / size update rule, error measured on the labeled set, <= 10 rounds, U = 5,000 train crops
  gmm        semi-supervised Gaussian mixture EM: one Gaussian per class, shared full covariance (PCA 64,
             ridge 1e-2 x mean variance), labeled responsibilities fixed, U = unlabeled train + test, 50 iterations
  skmeans    Seeded K-Means (Basu et al. 2002), spherical k-means with K = 36 centroids seeded by the labeled class
             means, all nodes, 50 iterations, cluster j = class j
[Unified] PCA (whitened for the logistic regressions), the 5,000-crop pools and LR (C 1.0, lbfgs, 500 iterations) keep the CPU time near 1 min per run.
Deterministic methods (knn, lp, ls, gmm, skmeans; cotrain / tritrain / gcn use the seed) are run once per
(backbone, ratio) and stored under seed "det".

    python graph_semisl.py extract                         # GPU ~1 min per backbone -> ~/SSL_Wave3/feats/<name>.npz
    python graph_semisl.py run --backbone vicreg200 --ratio p10 --seed 777 --tag g_gate_vicreg200_p10
    python graph_semisl.py sweep                           # Phase 1: 5 backbones + pair x p01 p05 p10 x 777 778 779
    python graph_semisl.py smoke                           # CPU, random features, all methods, ~30 s
Writes ~/SSL_Wave3/runs/<tag>/result.json (sweep: ~/SSL_Wave3/runs/g_sweep/*.json + summary.md); log line "DONE <tag>".
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HOME = Path.home()
OUT = HOME / "SSL_Wave3"
FEATS = OUT / "feats"
BACKBONES = {
    "random": None,
    "simclr200": HOME / "SSL_Wave1b/runs/ssl_simclr/backbone_e200.pth",
    "vicreg200": HOME / "SSL_Wave1b/runs/ssl_vicreg/backbone_e200.pth",
    "barlow200": HOME / "SSL_Wave1b/runs/ssl_barlow/backbone_e200.pth",
    "supervised": HOME / "SSL_Wave1/runs/ssl_supervised/backbone_final.pth",
}
METHODS = ("knn", "lp", "ls", "gcn", "tritrain", "gmm", "skmeans")
DETERMINISTIC = ("knn", "lp", "ls", "gmm", "skmeans")
NC = 36


def log_to(path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


# ------------------------------------------------------------------------------------------------ features
def extract(names, device):
    os.environ.setdefault("PHYSICAL_AI_ROOT", str(HOME / "SSL_Wave1"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))          # ssl_train.py / knn_diag.py (same folder)
    import torch
    import ssl_train as S
    from knn_diag import recompute_bn
    tr, te = np.load(S.DATA / "crop36_train.npz"), np.load(S.DATA / "crop36_test.npz")
    FEATS.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = BACKBONES[name]
        torch.manual_seed(777)                                      # random init = final_eval.py
        bb = S.resnet18().to(device)
        if path is not None:
            bb.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        recompute_bn(bb, tr["x"], device)
        ftr, fte = S.features(bb, tr["x"], device).numpy(), S.features(bb, te["x"], device).numpy()
        knn = S.knn_top1(torch.from_numpy(ftr), tr["y"], torch.from_numpy(fte), te["y"], device=device)
        np.savez(FEATS / f"{name}.npz", ftr=ftr.astype(np.float32), fte=fte.astype(np.float32),
                 ytr=tr["y"], yte=te["y"], knn_bn=knn)
        print(f"features {name}: train {ftr.shape}, test {fte.shape}, full-label kNN(BN) k20 {knn:.4f} "
              f"(final_eval knn_bn for comparison)", flush=True)


def labeled_index(ratio):
    sys.path.insert(0, str(Path(__file__).resolve().parent))          # semisl_cls.py (same folder)
    import semisl_cls as W2
    d = W2.load_data(ratio, "cpu", max_test=1)
    return d["lab"].numpy(), d["y"].numpy()


# ------------------------------------------------------------------------------------------------ methods
def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def scores(y, p):
    from sklearn.metrics import f1_score
    return {"top1": float((p == y).mean()), "macro_f1": float(f1_score(y, p, average="macro"))}


def knn_graph(x, k=10):
    """Symmetric 0/1 k-NN cosine graph (x L2-normalised) as scipy CSR, no self loops."""
    from scipy.sparse import csr_matrix
    from sklearn.neighbors import NearestNeighbors
    nn_ = NearestNeighbors(n_neighbors=k + 1).fit(x)
    _, idx = nn_.kneighbors(x)
    n = len(x)
    rows = np.repeat(np.arange(n), k)
    a = csr_matrix((np.ones(n * k, np.float32), (rows, idx[:, 1:].ravel())), shape=(n, n))
    a = ((a + a.T) > 0).astype(np.float32)
    return a


def m_knn(xl, yl, xte, k=10):
    from sklearn.neighbors import KNeighborsClassifier
    return KNeighborsClassifier(n_neighbors=min(k, len(yl)), metric="cosine").fit(xl, yl).predict(xte)


def m_lp_ls(x_all, y_all, n_tr, kind):
    from sklearn.semi_supervised import LabelPropagation, LabelSpreading
    if kind == "lp":
        m = LabelPropagation(kernel="knn", n_neighbors=10, max_iter=1000, n_jobs=8)
    else:
        m = LabelSpreading(kernel="knn", n_neighbors=10, alpha=0.2, max_iter=1000, n_jobs=8)
    m.fit(x_all, y_all)
    return m.transduction_[n_tr:]


def gcn_norm(a):
    from scipy.sparse import diags, identity
    a = a + identity(a.shape[0], dtype=np.float32, format="csr")
    dinv = np.asarray(a.sum(1)).ravel() ** -0.5
    return (diags(dinv) @ a @ diags(dinv)).tocoo()


def m_gcn(x_all, a_hat, lab_idx, y_lab, n_tr, seed, epochs=200):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    A = torch.sparse_coo_tensor(np.vstack([a_hat.row, a_hat.col]), a_hat.data, a_hat.shape).coalesce()
    X = torch.from_numpy(x_all).float()
    W1 = torch.nn.Linear(X.shape[1], 64)
    W2 = torch.nn.Linear(64, NC)
    opt = torch.optim.Adam([{"params": W1.parameters(), "weight_decay": 5e-4},
                            {"params": W2.parameters(), "weight_decay": 0.0}], lr=0.01)
    li, yl = torch.from_numpy(lab_idx).long(), torch.from_numpy(y_lab).long()
    for _ in range(epochs):
        W1.train(), W2.train()
        h = torch.relu(torch.sparse.mm(A, W1(F.dropout(X, 0.5, True))))
        out = torch.sparse.mm(A, W2(F.dropout(h, 0.5, True)))
        loss = F.cross_entropy(out[li], yl)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        h = torch.relu(torch.sparse.mm(A, W1(X)))
        out = torch.sparse.mm(A, W2(h))
    return out[n_tr:].argmax(1).numpy()


def lr_fit(x, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1.0, max_iter=500).fit(x, y)


def proba_full(m, x):
    p = np.zeros((len(x), NC))
    p[:, m.classes_] = m.predict_proba(x)
    return p


def m_cotrain(x1, x2, lab_idx, y_lab, unl_idx, te1, te2, seed, rounds=20, per_class=5, pool=5000):
    rng = np.random.default_rng(seed)
    L_idx, L_y = list(lab_idx), list(y_lab)
    used = set(lab_idx.tolist())
    unl = np.array([i for i in unl_idx if i not in used])
    added = 0
    for _ in range(rounds):
        m1, m2 = lr_fit(x1[L_idx], L_y), lr_fit(x2[L_idx], L_y)
        cand = rng.choice(unl, size=min(pool, len(unl)), replace=False)
        cand = np.array([i for i in cand if i not in used])
        if len(cand) == 0:
            break
        for m, x in ((m1, x1), (m2, x2)):
            p = proba_full(m, x[cand])
            for c in range(NC):
                order = np.argsort(-p[:, c])
                take = [cand[j] for j in order if p[j].argmax() == c and cand[j] not in used][:per_class]
                for i in take:
                    used.add(i)
                    L_idx.append(i)
                    L_y.append(c)
                    added += 1
    m1, m2 = lr_fit(x1[L_idx], L_y), lr_fit(x2[L_idx], L_y)
    return (proba_full(m1, te1) * proba_full(m2, te2)).argmax(1), added


def m_tritrain(x, lab_idx, y_lab, unl_idx, xte, seed, rounds=10, pool=5000):
    rng = np.random.default_rng(seed)
    xl, yl = x[lab_idx], y_lab
    U = x[rng.choice(unl_idx, size=min(pool, len(unl_idx)), replace=False)]
    hs = []
    for _ in range(3):
        b = rng.integers(0, len(yl), len(yl))
        hs.append(lr_fit(xl[b], yl[b]))
    e_prev, l_prev = [0.5] * 3, [0] * 3
    n_rounds = 0
    for _ in range(rounds):
        upd, new_sets, e_now = [False] * 3, [None] * 3, [0.0] * 3
        pl = [h.predict(xl) for h in hs]
        pu = [h.predict(U) for h in hs]
        for i in range(3):
            j, k = [t for t in range(3) if t != i]
            agree = pl[j] == pl[k]
            e = float(((pl[j] != yl) & agree).sum() / max(agree.sum(), 1))
            e_now[i] = e
            if e < e_prev[i]:
                sel = np.nonzero(pu[j] == pu[k])[0]
                if l_prev[i] == 0:
                    l_prev[i] = int(np.floor(e / (e_prev[i] - e) + 1))
                if l_prev[i] < len(sel):
                    if e * len(sel) < e_prev[i] * l_prev[i]:
                        upd[i] = True
                    elif l_prev[i] > e / (e_prev[i] - e):
                        n_keep = int(np.ceil(e_prev[i] * l_prev[i] / max(e, 1e-12) - 1))
                        sel = rng.choice(sel, size=min(n_keep, len(sel)), replace=False)
                        upd[i] = True
                if upd[i]:
                    new_sets[i] = (sel, pu[j][sel])
        if not any(upd):
            break
        n_rounds += 1
        for i in range(3):
            if upd[i]:
                sel, lab = new_sets[i]
                hs[i] = lr_fit(np.vstack([xl, U[sel]]), np.concatenate([yl, lab]))
                e_prev[i], l_prev[i] = e_now[i], len(sel)
    votes = np.stack([h.predict(xte) for h in hs])
    pred = np.array([np.bincount(v, minlength=NC).argmax() for v in votes.T])
    return pred, n_rounds


def m_gmm(z_all, lab_idx, y_lab, n_tr, iters=50):
    n, dim = z_all.shape
    R = np.zeros((n, NC))
    is_lab = np.zeros(n, bool)
    is_lab[lab_idx] = True
    R[lab_idx, y_lab] = 1.0
    zl = z_all[lab_idx]
    mu = np.stack([zl[y_lab == c].mean(0) if (y_lab == c).any() else zl.mean(0) for c in range(NC)])
    cov = np.cov((zl - mu[y_lab]).T) if len(zl) > dim else np.diag(z_all.var(0))
    pi = np.full(NC, 1.0 / NC)
    zz = z_all.T @ z_all
    for _ in range(iters):
        ridge = 1e-2 * np.trace(cov) / dim
        Lc = np.linalg.cholesky(np.linalg.inv(cov + ridge * np.eye(dim)))     # P = Lc Lc^T
        y, m = z_all @ Lc, mu @ Lc
        maha = (y ** 2).sum(1, keepdims=True) - 2 * y @ m.T + (m ** 2).sum(1)[None]
        ll = -0.5 * maha + np.log(pi + 1e-12)
        ll -= ll.max(1, keepdims=True)
        post = np.exp(ll)
        post /= post.sum(1, keepdims=True)
        R[~is_lab] = post[~is_lab]
        nk = R.sum(0) + 1e-9
        pi = nk / nk.sum()
        mu = (R.T @ z_all) / nk[:, None]
        cov = (zz - (mu * nk[:, None]).T @ mu) / n                           # sum_i sum_c r_ic (z_i - mu_c)(.)^T / n
    return R[n_tr:].argmax(1)


def m_skmeans(x_all, lab_idx, y_lab, n_tr, iters=50):
    xl = x_all[lab_idx]
    C = np.stack([xl[y_lab == c].mean(0) if (y_lab == c).any() else x_all.mean(0) for c in range(NC)])
    C = l2n(C)
    for _ in range(iters):
        a = (x_all @ C.T).argmax(1)
        C_new = np.stack([x_all[a == c].mean(0) if (a == c).any() else C[c] for c in range(NC)])
        C = l2n(C_new)
    return (x_all[n_tr:] @ C.T).argmax(1)


# ------------------------------------------------------------------------------------------------ one run
def run_one(backbone, ratio, seeds, methods, log, feats=None, lab=None):
    """Returns {seed_or_det: {method: scores}}. feats / lab can be injected (smoke)."""
    from sklearn.decomposition import PCA
    if lab is None:
        lab_idx, ytr_chk = labeled_index(ratio)
    else:
        lab_idx, ytr_chk = lab
    out = {}
    if backbone == "pair":
        f1, f2 = feats if feats is not None else (np.load(FEATS / "barlow200.npz"), np.load(FEATS / "vicreg200.npz"))
        ytr, yte = f1["ytr"], f1["yte"]
        assert np.array_equal(ytr, ytr_chk), "feature order != semisl_cls crop order"
        unl_idx = np.setdiff1d(np.arange(len(ytr)), lab_idx)
        views = []
        for f in (f1, f2):
            p = PCA(128, whiten=True, random_state=0).fit(l2n(np.vstack([f["ftr"], f["fte"]])))
            views.append((p.transform(l2n(f["ftr"])), p.transform(l2n(f["fte"]))))
        for s in seeds:
            t0 = time.time()
            pred, added = m_cotrain(views[0][0], views[1][0], lab_idx, ytr[lab_idx], unl_idx, views[0][1],
                                    views[1][1], s)
            out[str(s)] = {"cotrain": {**scores(yte, pred), "added": added, "sec": round(time.time() - t0, 1)}}
            log(f"  {backbone} {ratio} seed {s} cotrain top1 {out[str(s)]['cotrain']['top1']:.4f} (+{added})")
        return out
    f = feats if feats is not None else np.load(FEATS / f"{backbone}.npz")
    ytr, yte = f["ytr"], f["yte"]
    assert np.array_equal(ytr, ytr_chk), "feature order != semisl_cls crop order"
    xtr, xte = l2n(f["ftr"]), l2n(f["fte"])
    x_all = np.vstack([xtr, xte])
    n_tr = len(xtr)
    y_all = np.full(len(x_all), -1)
    y_all[lab_idx] = ytr[lab_idx]
    unl_idx = np.setdiff1d(np.arange(n_tr), lab_idx)
    det = {}
    for m in methods:
        if m not in DETERMINISTIC:
            continue
        t0 = time.time()
        if m == "knn":
            pred = m_knn(xtr[lab_idx], ytr[lab_idx], xte)
        elif m in ("lp", "ls"):
            pred = m_lp_ls(x_all, y_all, n_tr, m)
        elif m == "gmm":
            z = PCA(64, random_state=0).fit_transform(x_all)
            pred = m_gmm(z, lab_idx, ytr[lab_idx], n_tr)
        else:
            pred = m_skmeans(x_all, lab_idx, ytr[lab_idx], n_tr)
        det[m] = {**scores(yte, pred), "sec": round(time.time() - t0, 1)}
        log(f"  {backbone} {ratio} det {m} top1 {det[m]['top1']:.4f} F1 {det[m]['macro_f1']:.4f} ({det[m]['sec']} s)")
    out["det"] = det
    need_graph = "gcn" in methods
    a_hat = gcn_norm(knn_graph(x_all)) if need_graph else None
    z128 = PCA(128, whiten=True, random_state=0).fit(x_all) if "tritrain" in methods else None
    for s in seeds:
        res = {}
        if "gcn" in methods:
            t0 = time.time()
            pred = m_gcn(x_all, a_hat, lab_idx, ytr[lab_idx], n_tr, s)
            res["gcn"] = {**scores(yte, pred), "sec": round(time.time() - t0, 1)}
        if "tritrain" in methods:
            t0 = time.time()
            ztr, zte = z128.transform(xtr), z128.transform(xte)
            pred, nr = m_tritrain(ztr, lab_idx, ytr[lab_idx], unl_idx, zte, s)
            res["tritrain"] = {**scores(yte, pred), "rounds": nr, "sec": round(time.time() - t0, 1)}
        out[str(s)] = res
        log(f"  {backbone} {ratio} seed {s} " + " ".join(f"{k} {v['top1']:.4f}" for k, v in res.items()))
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extract", "run", "sweep", "smoke"])
    ap.add_argument("--backbone", default="vicreg200")
    ap.add_argument("--backbones", default="random,simclr200,vicreg200,barlow200,supervised")
    ap.add_argument("--ratio", default="p10")
    ap.add_argument("--ratios", default="p01,p05,p10")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--seeds", default="777,778,779")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    methods = [m for m in a.methods.split(",") if m]

    if a.cmd == "extract":
        import torch
        extract(a.backbones.split(","), a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        print("DONE extract", flush=True)
        return

    if a.cmd == "smoke":
        tag = a.tag or "smoke_graph"
        log = log_to(OUT / "logs" / f"{tag}.log")
        rng = np.random.default_rng(0)
        n_tr, n_te = 1200, 300
        cent = rng.normal(size=(NC, 512))
        ytr, yte = rng.integers(0, NC, n_tr), rng.integers(0, NC, n_te)
        mk = lambda y: (cent[y] + 0.8 * rng.normal(size=(len(y), 512))).astype(np.float32)  # noqa: E731
        f = {"ftr": mk(ytr), "fte": mk(yte), "ytr": ytr, "yte": yte}
        lab_idx = np.concatenate([np.nonzero(ytr == c)[0][:2] for c in range(NC)])
        r = run_one("smoke", "p10", [777], methods, log, feats=f, lab=(lab_idx, ytr))
        r2 = run_one("pair", "p10", [777], methods, log, feats=(f, f), lab=(lab_idx, ytr))
        res = {"tag": tag, "results": r, "pair": r2}
        (OUT / "runs" / tag).mkdir(parents=True, exist_ok=True)
        (OUT / "runs" / tag / "result.json").write_text(json.dumps(res, indent=1))
        log(f"DONE {tag}")
        return

    if a.cmd == "run":
        tag = a.tag or f"g_{a.backbone}_{a.ratio}_s{a.seed}"
        log = log_to(OUT / "logs" / f"{tag}.log")
        log(f"start {tag}: backbone {a.backbone}, ratio {a.ratio}, seed {a.seed}, methods {methods}")
        r = run_one(a.backbone, a.ratio, [a.seed], methods, log)
        res = {"tag": tag, "backbone": a.backbone, "ratio": a.ratio, "seed": a.seed, "results": r}
        (OUT / "runs" / tag).mkdir(parents=True, exist_ok=True)
        (OUT / "runs" / tag / "result.json").write_text(json.dumps(res, indent=1))
        log(f"DONE {tag}")
        return

    # sweep (Phase 1): resumable, one json per (backbone, ratio)
    tag = a.tag or "g_sweep"
    sd = OUT / "runs" / tag
    sd.mkdir(parents=True, exist_ok=True)
    log = log_to(OUT / "logs" / f"{tag}.log")
    seeds = [int(s) for s in a.seeds.split(",")]
    bbs = a.backbones.split(",") + ["pair"]
    log(f"start {tag}: backbones {bbs}, ratios {a.ratios}, seeds {seeds}, methods {methods}")
    for bb in bbs:
        for ratio in a.ratios.split(","):
            p = sd / f"{bb}_{ratio}.json"
            if p.is_file():
                log(f"skip {bb} {ratio} (done)")
                continue
            t0 = time.time()
            r = run_one(bb, ratio, seeds, methods, log)
            p.write_text(json.dumps({"backbone": bb, "ratio": ratio, "seeds": seeds, "results": r}, indent=1))
            log(f"{bb} {ratio} done in {(time.time() - t0) / 60:.1f} min")
    rows = ["| backbone | ratio | method | top-1 (mean of seeds or det) | seed range |", "| --- | --- | --- | --- | --- |"]
    for p in sorted(sd.glob("*.json")):
        j = json.loads(p.read_text())
        per = {}
        for k, v in j["results"].items():
            for m, s in v.items():
                per.setdefault(m, []).append(s["top1"])
        for m, v in sorted(per.items()):
            rows.append(f"| {j['backbone']} | {j['ratio']} | {m} | {np.mean(v):.4f} | {max(v) - min(v):.4f} |")
    (sd / "summary.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    log(f"DONE {tag}")


if __name__ == "__main__":
    main()
