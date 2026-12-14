import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh
from scipy.stats import chi2, kendalltau, spearmanr
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score


def concordance_index(times, events, scores):
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    r = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(t) & np.isfinite(r) & (t > 0) & (e >= 0)
    t, e, r = t[valid], e[valid], r[valid]
    if len(t) < 2 or e.sum() == 0:
        return float("nan")
    order = np.argsort(t)
    t, e, r = t[order], e[order], r[order]
    conc, tot = 0.0, 0.0
    for i in range(len(t)):
        if e[i] != 1:
            continue
        mask = t > t[i]
        if not np.any(mask):
            continue
        diff = r[i] - r[mask]
        tot += float(mask.sum())
        conc += float((diff > 0).sum()) + 0.5 * float((diff == 0).sum())
    return conc / tot if tot > 0 else float("nan")


def eval_survival_stats(t, e, scores):
    t = np.asarray(t, dtype=np.float64)
    e = np.asarray(e, dtype=np.int32)
    r = np.asarray(scores, dtype=np.float64)
    v = np.isfinite(t) & (t > 0) & (e >= 0) & np.isfinite(r)
    t, e, r = t[v], e[v], r[v]
    cidx = concordance_index(t, e, r)
    if len(t) < 10 or e.sum() < 4 or np.std(r) < 1e-10:
        return {
            "cindex": round(float(cidx), 4) if np.isfinite(cidx) else None,
            "hr": None,
            "hr_ci95": None,
            "logrank_p": None,
        }

    z = (r - r.mean()) / (r.std() + 1e-12)
    order = np.argsort(-t, kind="mergesort")
    to, zo, eo = t[order], z[order], e[order]
    end_idx = np.empty(len(to), dtype=np.int64)
    end_idx[-1] = len(to) - 1
    for i in range(len(to) - 2, -1, -1):
        end_idx[i] = end_idx[i + 1] if to[i] == to[i + 1] else i
    em = eo == 1

    def nll_grad(b_arr):
        b = float(b_arr[0])
        eta = np.clip(b * zo, -25.0, 25.0)
        ee = np.exp(eta)
        rs = np.cumsum(ee)[end_idx]
        rs_z = np.cumsum(ee * zo)[end_idx]
        nll = -np.sum(eta[em] - np.log(rs[em] + 1e-12))
        grad = -np.sum(zo[em] - rs_z[em] / (rs[em] + 1e-12))
        return float(nll), np.array([float(grad)], dtype=np.float64)

    res = minimize(nll_grad, np.array([0.0]), jac=True, method="BFGS")
    b_hat = float(res.x[0])
    eta = np.clip(b_hat * zo, -25.0, 25.0)
    ee = np.exp(eta)
    rs = np.cumsum(ee)[end_idx]
    rs_z = np.cumsum(ee * zo)[end_idx]
    rs_z2 = np.cumsum(ee * zo * zo)[end_idx]
    info = float(np.sum(rs_z2[em] / (rs[em] + 1e-12) - (rs_z[em] / (rs[em] + 1e-12)) ** 2))
    se_b = float(1.0 / np.sqrt(max(info, 1e-8)))
    hr = float(np.exp(np.clip(b_hat, -5.0, 5.0)))
    hr_lo = float(np.exp(np.clip(b_hat - 1.96 * se_b, -5.0, 5.0)))
    hr_hi = float(np.exp(np.clip(b_hat + 1.96 * se_b, -5.0, 5.0)))

    grp = (z >= np.median(z)).astype(np.int32)
    ev_times = np.unique(t[e == 1])
    O1, E1, V1 = 0.0, 0.0, 0.0
    for ti in ev_times:
        at_risk = t >= ti
        n_tot = float(at_risk.sum())
        n1 = float((at_risk & (grp == 1)).sum())
        d_tot = float(((t == ti) & (e == 1)).sum())
        d1 = float(((t == ti) & (e == 1) & (grp == 1)).sum())
        if n_tot > 1.0 and d_tot > 0.0:
            O1 += d1
            E1 += d_tot * (n1 / n_tot)
            V1 += (n1 * (n_tot - n1) * d_tot * (n_tot - d_tot)) / (n_tot * n_tot * (n_tot - 1.0))
    lr_stat = ((O1 - E1) ** 2) / max(V1, 1e-12)
    lr_p = float(chi2.sf(lr_stat, df=1))
    return {
        "cindex": round(float(cidx), 4) if np.isfinite(cidx) else None,
        "hr": round(hr, 3),
        "hr_ci95": [round(hr_lo, 3), round(hr_hi, 3)],
        "logrank_p": lr_p,
    }


def eval_classification_metrics(y_true, probs, classes):
    y_raw = np.asarray(y_true)
    pr_all = np.asarray(probs, dtype=np.float64)
    cls_to_i = {c: i for i, c in enumerate(classes)}
    valid = np.array([v in cls_to_i for v in y_raw], dtype=bool)
    if pr_all.ndim == 2 and len(pr_all) == len(valid):
        valid &= np.all(np.isfinite(pr_all), axis=1)
    if not np.any(valid):
        out = {
            "accuracy": None,
            "macro_f1": None,
            "weighted_f1": None,
            "macro_auroc": None,
        }
        if len(classes) == 2:
            out["auprc"] = None
        return out
    yt = np.array([cls_to_i[v] for v in y_raw[valid]], dtype=np.int64)
    pr = pr_all[valid]
    yh = pr.argmax(axis=1)
    acc = float(accuracy_score(yt, yh))
    mf1 = float(f1_score(yt, yh, average="macro", zero_division=0))
    wf1 = float(f1_score(yt, yh, average="weighted", zero_division=0))
    C = len(classes)
    try:
        if C == 2:
            auroc = float(roc_auc_score(yt, pr[:, 1]))
            auprc = float(average_precision_score(yt, pr[:, 1]))
        else:
            auroc = float(roc_auc_score(yt, pr, multi_class="ovr", average="macro"))
            auprc = float("nan")
    except Exception:
        auroc, auprc = float("nan"), float("nan")
    out = {
        "accuracy": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "weighted_f1": round(wf1, 4),
        "macro_auroc": round(auroc, 4) if np.isfinite(auroc) else None,
    }
    if C == 2 and np.isfinite(auprc):
        out["auprc"] = round(auprc, 4)
    return out


def eval_unsupervised_distance(D, y_true, k_nn=8):
    y = np.asarray(y_true, dtype=np.float64)
    valid = np.isfinite(y)
    Dv = np.asarray(D, dtype=np.float64)[np.ix_(valid, valid)]
    yv = y[valid]
    n = len(yv)
    if n < 10:
        return float("nan"), float("nan")
    pos = Dv[Dv > 0]
    sigma = float(np.median(pos)) if len(pos) > 0 else 1.0
    sigma = max(sigma, 1e-6)
    W = np.exp(-(Dv**2) / (2.0 * sigma * sigma))
    np.fill_diagonal(W, 0.0)
    d = W.sum(axis=1) + 1e-12
    d_inv_s = 1.0 / np.sqrt(d)
    S = W * np.outer(d_inv_s, d_inv_s)
    try:
        vals, vecs = eigsh(S, k=min(3, n - 2), which="LA")
        order = np.argsort(vals)[::-1]
        dc1 = vecs[:, order[1]] * d_inv_s
        dc1_rho = abs(float(spearmanr(dc1, yv).statistic))
    except Exception:
        dc1_rho = float("nan")

    k = min(k_nn, n - 2)
    y_hat = np.zeros(n, dtype=np.float64)
    for i in range(n):
        di = Dv[i].copy()
        di[i] = np.inf
        nbr = np.argsort(di)[:k]
        w = np.exp(-(di[nbr] ** 2) / (2.0 * sigma * sigma)) + 1e-12
        y_hat[i] = float(np.sum(w * yv[nbr]) / np.sum(w))
    knn_rho = float(spearmanr(y_hat, yv).statistic)
    return dc1_rho, knn_rho


def safe_kendall(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    v = np.isfinite(x) & np.isfinite(y)
    if v.sum() < 5:
        return None
    val = float(kendalltau(x[v], y[v]).statistic)
    return round(val, 4) if np.isfinite(val) else None
