import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)

from .metrics import concordance_index


def _finite_row_mask(blocks):
    n = len(blocks[0])
    mask = np.ones(n, dtype=bool)
    for X in blocks:
        arr = np.asarray(X, dtype=np.float64)
        mask &= np.all(np.isfinite(arr), axis=1)
    return mask


def _bma_simplex_posterior(vertex_scores, vertex_folds, simplex, n_splits, beta=2.5):
    if len(simplex) == 1:
        return simplex[0]
    best_i = int(np.argmax(vertex_scores))
    s_best = float(vertex_scores[best_i])
    f_best = np.asarray(vertex_folds[best_i], dtype=np.float64)
    logits = np.zeros(len(simplex), dtype=np.float64)
    for c in range(len(simplex)):
        if c == best_i:
            logits[c] = 0.0
            continue
        fc = np.asarray(vertex_folds[c], dtype=np.float64)
        vm = np.isfinite(f_best) & np.isfinite(fc)
        if vm.sum() >= 2:
            se = float(np.std(f_best[vm] - fc[vm], ddof=1) / np.sqrt(max(2, n_splits)))
        else:
            se = 0.025
        z = (float(vertex_scores[c]) - s_best) / max(se, 0.015)
        logits[c] = beta * max(z, -12.0)
    logits -= logits.max()
    w = np.exp(logits)
    w /= w.sum() + 1e-12
    pi_star = sum(w[c] * simplex[c] for c in range(len(simplex)))
    pi_star = np.maximum(pi_star, 0.0)
    return pi_star / (pi_star.sum() + 1e-12)


def _canonical_simplex(n_blocks):
    if n_blocks == 1:
        return [np.array([1.0], dtype=np.float64)]
    if n_blocks == 2:
        return [
            np.array([1.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0], dtype=np.float64),
            np.array([0.5, 0.5], dtype=np.float64),
        ]
    if n_blocks == 3:
        return [
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            np.array([0.5, 0.5, 0.0], dtype=np.float64),
            np.array([0.5, 0.0, 0.5], dtype=np.float64),
            np.array([0.0, 0.5, 0.5], dtype=np.float64),
            np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64),
        ]
    raise ValueError(f"Unsupported n_blocks={n_blocks}")


def _factor_kernel(K):
    eigv, eigvec = np.linalg.eigh(0.5 * (K + K.T))
    keep = eigv > 1e-7 * max(float(eigv[-1]), 1e-8)
    ev = np.maximum(eigv[keep], 1e-10)
    Q = eigvec[:, keep]
    s = np.sqrt(ev)
    U = Q * s[None, :]
    return Q, ev, s, U


def _trace_norm_gram(X_tr, X_te=None):
    X_tr = np.nan_to_num(np.asarray(X_tr, dtype=np.float64), 0.0)
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc_tr = X_tr - mu
    tr_sc = float(np.mean(np.sum(Xc_tr * Xc_tr, axis=1)) + 1e-8)
    K_tr = (Xc_tr @ Xc_tr.T) / tr_sc
    if X_te is None:
        return mu, tr_sc, Xc_tr, K_tr
    X_te = np.nan_to_num(np.asarray(X_te, dtype=np.float64), 0.0)
    K_te = ((X_te - mu) @ Xc_tr.T) / tr_sc
    return mu, tr_sc, Xc_tr, K_tr, K_te


def _breslow_tie_bounds(t_desc):
    n = len(t_desc)
    start_idx = np.zeros(n, dtype=np.int64)
    end_idx = np.empty(n, dtype=np.int64)
    if n == 0:
        return start_idx, end_idx
    for i in range(1, n):
        start_idx[i] = start_idx[i - 1] if t_desc[i] == t_desc[i - 1] else i
    end_idx[-1] = n - 1
    for i in range(n - 2, -1, -1):
        end_idx[i] = end_idx[i + 1] if t_desc[i] == t_desc[i + 1] else i
    return start_idx, end_idx


def _solve_rkhs_cox(Q, s, U, t, e, lam, y_anc=None, gamma=0.0):
    order = np.argsort(-t, kind="mergesort")
    to, Uo, eo = t[order], U[order], e[order]
    start_idx, end_idx = _breslow_tie_bounds(to)
    yo = y_anc[order] if y_anc is not None else None
    em = eo == 1
    ne = max(int(em.sum()), 1)
    am = np.isfinite(yo) if (gamma > 0.0 and yo is not None) else None
    has_anc = (am is not None) and (int(am.sum()) >= 10)

    def lg(u):
        eta = np.clip(Uo @ u, -30.0, 30.0)
        ee = np.exp(eta)
        rs = np.cumsum(ee)[end_idx]
        loss = -np.sum(eta[em] - np.log(rs[em] + 1e-12)) / ne
        inv_rs = np.where(em, 1.0 / (rs + 1e-12), 0.0)
        cum_inv = (np.cumsum(inv_rs[::-1])[::-1])[start_idx]
        grad = (Uo.T @ (ee * cum_inv - em.astype(np.float64))) / ne
        if has_anc:
            diff = eta[am] - yo[am]
            loss += 0.5 * gamma * float(np.mean(diff * diff))
            grad += (gamma / float(am.sum())) * (Uo[am].T @ diff)
        loss += 0.5 * lam * float(np.sum(u * u))
        grad += lam * u
        return float(loss), grad

    u = minimize(
        lg,
        np.zeros(U.shape[1], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 100, "ftol": 1e-9},
    ).x
    return Q @ (u / s)


def _solve_rkhs_multiclass(Q, s, U, y_idx, n_classes, lam, class_weights):
    n, r = U.shape
    C = int(n_classes)
    sw = class_weights[y_idx].astype(np.float64)
    sw = sw / (sw.mean() + 1e-12)
    Y_oh = np.zeros((n, C), dtype=np.float64)
    Y_oh[np.arange(n), y_idx] = 1.0

    def lg(theta):
        W = theta[: r * C].reshape(r, C)
        b = theta[r * C :]
        logits = U @ W + b[None, :]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / (exp_l.sum(axis=1, keepdims=True) + 1e-12)
        nll = -np.sum(sw * np.log(np.clip(probs[np.arange(n), y_idx], 1e-12, 1.0))) / float(n)
        loss = float(nll) + 0.5 * lam * float(np.sum(W * W))
        diff = (probs - Y_oh) * (sw[:, None] / float(n))
        grad_W = U.T @ diff + lam * W
        grad_b = diff.sum(axis=0)
        return loss, np.concatenate([grad_W.ravel(), grad_b])

    theta = minimize(
        lg,
        np.zeros(r * C + C, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 120, "ftol": 1e-9},
    ).x
    W = theta[: r * C].reshape(r, C)
    b = theta[r * C :]
    A = Q @ (W / s[:, None])
    return A, b


def _geom_gram(X_tr, X_te=None, ktype="lin", gsc=1.0):
    X_tr = np.nan_to_num(np.asarray(X_tr, dtype=np.float64), 0.0)
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - mu
    tr_sc = float(np.mean(np.sum(Xc * Xc, axis=1)) + 1e-8)

    if ktype == "lin":
        K_tr = (Xc @ Xc.T) / tr_sc
        state = ("lin", mu, tr_sc, Xc)
        if X_te is None:
            return state, K_tr
        X_te = np.nan_to_num(np.asarray(X_te, dtype=np.float64), 0.0)
        return state, K_tr, ((X_te - mu) @ Xc.T) / tr_sc

    Xs_tr = Xc / np.sqrt(tr_sc)
    D2_tr = cdist(Xs_tr, Xs_tr, "sqeuclidean")
    tri = D2_tr[np.triu_indices(len(Xs_tr), k=1)]
    bw = max(float(np.median(tri)) if len(tri) > 0 else 1.0, 1e-4) * float(gsc)
    Kr_tr = np.exp(-D2_tr / bw)
    row_m = Kr_tr.mean(axis=1, keepdims=True)
    col_m = Kr_tr.mean(axis=0, keepdims=True)
    tot_m = float(Kr_tr.mean())
    Kr_c = Kr_tr - row_m - col_m + tot_m
    r_sc = float(np.mean(np.diag(Kr_c)) + 1e-8)
    K_tr = Kr_c / r_sc
    state = ("rbf", mu, tr_sc, Xs_tr, bw, col_m, tot_m, r_sc)
    if X_te is None:
        return state, K_tr
    X_te = np.nan_to_num(np.asarray(X_te, dtype=np.float64), 0.0)
    Xs_te = (X_te - mu) / np.sqrt(tr_sc)
    Kr_te = np.exp(-cdist(Xs_te, Xs_tr, "sqeuclidean") / bw)
    K_te = (Kr_te - Kr_te.mean(axis=1, keepdims=True) - col_m + tot_m) / r_sc
    return state, K_tr, K_te


def _eval_geom_gram_test(X_te, state):
    X_te = np.nan_to_num(np.asarray(X_te, dtype=np.float64), 0.0)
    if state[0] == "lin":
        _, mu, tr_sc, Xc = state
        return ((X_te - mu) @ Xc.T) / tr_sc
    _, mu, tr_sc, Xs_tr, bw, col_m, tot_m, r_sc = state
    Xs_te = (X_te - mu) / np.sqrt(tr_sc)
    Kr_te = np.exp(-cdist(Xs_te, Xs_tr, "sqeuclidean") / bw)
    return (Kr_te - Kr_te.mean(axis=1, keepdims=True) - col_m + tot_m) / r_sc


def _geom_simplex(n_blocks):
    if n_blocks == 1:
        return [np.array([1.0], dtype=np.float64)]
    if n_blocks == 2:
        return [np.array([w, 1.0 - w], dtype=np.float64) for w in [1.0, 0.75, 0.50, 0.25, 0.0]]
    if n_blocks == 3:
        pts = [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.5, 0.5, 0.0),
            (0.5, 0.0, 0.5),
            (0.0, 0.5, 0.5),
            (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            (0.75, 0.25, 0.0),
            (0.25, 0.75, 0.0),
            (0.70, 0.20, 0.10),
            (0.20, 0.70, 0.10),
        ]
        return [np.array(p, dtype=np.float64) for p in pts]
    raise ValueError(f"Unsupported n_blocks={n_blocks}")


def _bma_posterior(vertex_scores, vertex_folds, simplex, n_splits, beta=3.5, se_floor=0.010):
    if len(simplex) == 1:
        return simplex[0]
    best_i = int(np.argmax(vertex_scores))
    s_best = float(vertex_scores[best_i])
    f_best = np.asarray(vertex_folds[best_i], dtype=np.float64)
    logits = np.zeros(len(simplex), dtype=np.float64)
    for c in range(len(simplex)):
        if c == best_i:
            continue
        fc = np.asarray(vertex_folds[c], dtype=np.float64)
        vm = np.isfinite(f_best) & np.isfinite(fc)
        se = (
            float(np.std(f_best[vm] - fc[vm], ddof=1) / np.sqrt(max(2, n_splits)))
            if vm.sum() >= 2
            else 0.025
        )
        logits[c] = beta * max((float(vertex_scores[c]) - s_best) / max(se, se_floor), -12.0)
    logits -= logits.max()
    w = np.exp(logits)
    w /= w.sum() + 1e-12
    pi = np.maximum(sum(w[c] * simplex[c] for c in range(len(simplex))), 0.0)
    return pi / (pi.sum() + 1e-12)


def _eb_hyperparam_weights(scores, fold_scores_list, n_splits, beta=2.5):
    arr = np.asarray(scores, dtype=np.float64)
    best_i = int(np.argmax(arr))
    s_best = float(arr[best_i])
    f_best = np.asarray(fold_scores_list[best_i], dtype=np.float64)
    logits = np.zeros(len(arr), dtype=np.float64)
    for j in range(len(arr)):
        if j == best_i:
            continue
        fj = np.asarray(fold_scores_list[j], dtype=np.float64)
        vm = np.isfinite(f_best) & np.isfinite(fj)
        se = (
            float(np.std(f_best[vm] - fj[vm], ddof=1) / np.sqrt(max(2, n_splits)))
            if vm.sum() >= 2
            else 0.02
        )
        logits[j] = beta * max((float(arr[j]) - s_best) / max(se, 0.01), -10.0)
    logits -= logits.max()
    w = np.exp(logits)
    return w / (w.sum() + 1e-12)


class EcoTrajKernelCox:

    _ORDER_KTYPE = {
        1: "lin", "1": "lin", "phi_1": "lin", "order_1": "lin",
        2: "rbf", "2": "rbf", "phi_2": "rbf", "order_2": "rbf",
        3: "rbf", "3": "rbf", "phi_3": "rbf", "order_3": "rbf",
    }

    def __init__(
        self,
        use_anchor=False,
        seed=42,
        use_eb_lam_avg=True,
        use_geodesic_rbf=True,
        order_types=None,
        order_ids=None,
    ):
        self.use_anchor = bool(use_anchor)
        self.seed = int(seed)
        self.use_eb_lam_avg = bool(use_eb_lam_avg)
        self.use_geodesic_rbf = bool(use_geodesic_rbf)
        self.order_types = order_types
        self.order_ids = order_ids

    def _resolve_ktypes(self, n_b, n_tr, block_keys=None):
        if (not self.use_geodesic_rbf) or (n_tr < 100):
            return ["lin"] * n_b
        if self.order_types is not None:
            return list(self.order_types)
        keys = block_keys if block_keys is not None else self.order_ids
        if keys is not None:
            return [self._ORDER_KTYPE[k] for k in keys]
        if n_b == 3:
            return ["lin", "rbf", "rbf"]
        if n_b == 2:
            return ["rbf", "rbf"]
        return ["lin"]

    def fit(self, blocks, t, e, y_anchor=None):
        if isinstance(blocks, dict):
            self._block_keys = list(blocks.keys())
            block_seq = [blocks[k] for k in self._block_keys]
        else:
            self._block_keys = None
            block_seq = list(blocks)
        feat_valid = _finite_row_mask(block_seq)
        blocks = [np.nan_to_num(np.asarray(X, dtype=np.float64), 0.0) for X in block_seq]
        t, e = np.asarray(t, dtype=np.float64), np.asarray(e, dtype=np.int32)
        valid = np.isfinite(t) & (t > 0) & (e >= 0) & feat_valid
        Xv = [X[valid] for X in blocks]
        tv, ev = t[valid], e[valid]
        yr_raw = None
        yav = None
        if self.use_anchor and y_anchor is not None:
            yr = np.asarray(y_anchor, dtype=np.float64)[valid]
            am = np.isfinite(yr)
            if am.sum() >= 25:
                yr_raw = yr
                yav = np.full_like(yr, np.nan)
                yav[am] = (yr[am] - yr[am].mean()) / (yr[am].std() + 1e-6)

        def _fold_anchor(tr_idx):
            if yr_raw is None:
                return None
            yr_tr = yr_raw[tr_idx]
            am_tr = np.isfinite(yr_tr)
            if am_tr.sum() < 10:
                return None
            ya_tr = np.full_like(yr_tr, np.nan)
            ya_tr[am_tr] = (yr_tr[am_tr] - yr_tr[am_tr].mean()) / (yr_tr[am_tr].std() + 1e-6)
            return ya_tr

        n_b = len(Xv)
        self._ktypes = self._resolve_ktypes(n_b, len(tv), block_keys=self._block_keys)
        is_small = len(tv) < 100
        simplex = _canonical_simplex(n_b) if is_small else _geom_simplex(n_b)
        n_splits = min(5, max(2, int(ev.sum() // 3)))
        n_rep = 3 if len(tv) <= 180 else (2 if len(tv) <= 350 else 1)
        cv = (
            RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_rep, random_state=self.seed)
            if n_rep > 1
            else StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        )
        rep_folds = [[] for _ in range(n_rep)]
        for ks, (tr_i, va_i) in enumerate(cv.split(Xv[0], ev)):
            K_trs, K_vas = [], []
            for Xm, kt in zip(Xv, self._ktypes):
                _, Kt, Kv = _geom_gram(Xm[tr_i], Xm[va_i], ktype=kt, gsc=1.0)
                K_trs.append(Kt)
                K_vas.append(Kv)
            rep_folds[ks // n_splits].append((tr_i, va_i, K_trs, K_vas))

        lams = [0.01, 0.05, 0.25, 1.25, 6.0, 30.0]
        gammas = [0.0, 0.4, 1.5] if (self.use_anchor and yav is not None) else [0.0]

        def _eval_pi(pi_vec, return_grid=False):
            fold_factors = []
            for folds in rep_folds:
                ff = []
                for tr_i, va_i, K_trs, K_vas in folds:
                    Kt = sum(pi_vec[m] * K_trs[m] for m in range(n_b) if pi_vec[m] > 1e-6)
                    Kv = sum(pi_vec[m] * K_vas[m] for m in range(n_b) if pi_vec[m] > 1e-6)
                    Q, _, s, U = _factor_kernel(Kt)
                    ff.append((tr_i, va_i, Q, s, U, Kt, Kv))
                fold_factors.append(ff)

            best_sc, best_lg, best_fs = -1.0, (0.25, 0.0), []
            g_cfgs, g_scs, g_fss = [], [], []
            for lam in lams:
                for gamma in gammas:
                    c_reps, fs = [], []
                    for ff in fold_factors:
                        oof = np.zeros(len(tv), dtype=np.float64)
                        for tr_i, va_i, Q, s, U, Kt, Kv in ff:
                            a = _solve_rkhs_cox(
                                Q,
                                s,
                                U,
                                tv[tr_i],
                                ev[tr_i],
                                lam,
                                _fold_anchor(tr_i),
                                gamma,
                            )
                            r = Kv @ a
                            fs.append(concordance_index(tv[va_i], ev[va_i], r))
                            tr_r = Kt @ a
                            oof[va_i] = (r - tr_r.mean()) / (tr_r.std() + 1e-6)
                        c = concordance_index(tv, ev, oof)
                        if np.isfinite(c):
                            c_reps.append(c)
                    sc = float(np.mean(c_reps)) if c_reps else -1.0
                    g_cfgs.append((lam, gamma))
                    g_scs.append(sc)
                    g_fss.append(fs)
                    if sc > best_sc:
                        best_sc, best_lg, best_fs = sc, (lam, gamma), fs
            if return_grid:
                return best_sc, best_lg, best_fs, g_cfgs, g_scs, g_fss
            return best_sc, best_lg, best_fs

        v_scores, v_folds = [], []
        for pi_c in simplex:
            sc, _, fs = _eval_pi(pi_c)
            v_scores.append(sc)
            v_folds.append(fs)

        if is_small:
            self.order_weights_ = _bma_simplex_posterior(v_scores, v_folds, simplex, n_splits, beta=2.5)
        else:
            self.order_weights_ = _bma_posterior(
                v_scores, v_folds, simplex, n_splits, beta=3.5, se_floor=0.010
            )
        best_sc, (lam_star, gamma_star), _, g_cfgs, g_scs, g_fss = _eval_pi(
            self.order_weights_, return_grid=True
        )
        self.best_cfg_ = {
            "pi": [round(float(x), 3) for x in self.order_weights_],
            "ktypes": self._ktypes,
            "lam": lam_star,
            "gamma": gamma_star,
            "inner_c": round(best_sc, 4),
        }

        self._states = []
        K_full = np.zeros((len(tv), len(tv)), dtype=np.float64)
        for m, (Xm, kt) in enumerate(zip(Xv, self._ktypes)):
            st, Km = _geom_gram(Xm, None, ktype=kt, gsc=1.0)
            self._states.append(st)
            if self.order_weights_[m] > 1e-6:
                K_full += self.order_weights_[m] * Km
        Q, _, s, U = _factor_kernel(K_full)

        if self.use_eb_lam_avg and (not is_small) and len(g_cfgs) > 1:
            hw = _eb_hyperparam_weights(g_scs, g_fss, n_splits, beta=2.5)
            alpha_mix = np.zeros(len(tv), dtype=np.float64)
            for w_j, (lam_j, gam_j) in zip(hw, g_cfgs):
                if w_j < 0.03:
                    continue
                a_j = _solve_rkhs_cox(Q, s, U, tv, ev, lam_j, yav, gam_j)
                r_j = K_full @ a_j
                alpha_mix += w_j * (a_j / float(r_j.std() + 1e-6))
            self.alpha_ = alpha_mix
        else:
            self.alpha_ = _solve_rkhs_cox(Q, s, U, tv, ev, lam_star, yav, gamma_star)

        r_tr = K_full @ self.alpha_
        self.mu_r_, self.sd_r_ = float(r_tr.mean()), float(r_tr.std() + 1e-6)
        return self

    def predict(self, blocks):
        if isinstance(blocks, dict):
            keys = self._block_keys if self._block_keys is not None else list(blocks.keys())
            blocks = [blocks[k] for k in keys]
        bad = ~_finite_row_mask(blocks)
        K_te = None
        for m, (X, st) in enumerate(zip(blocks, self._states)):
            if self.order_weights_[m] <= 1e-6:
                continue
            Km = _eval_geom_gram_test(X, st)
            w = self.order_weights_[m]
            K_te = w * Km if K_te is None else K_te + w * Km
        r = K_te @ self.alpha_
        out = ((r - self.mu_r_) / self.sd_r_).astype(np.float32)
        if np.any(bad):
            out[bad] = np.nan
        return out


class EcoTrajKernelRegressor:

    def __init__(self, seed=42):
        self.seed = int(seed)

    def fit(self, blocks, y, groups=None):
        feat_valid = _finite_row_mask(blocks)
        blocks = [np.nan_to_num(np.asarray(X, dtype=np.float64), 0.0) for X in blocks]
        y = np.asarray(y, dtype=np.float64)
        valid = np.isfinite(y) & feat_valid
        Xv = [X[valid] for X in blocks]
        yv = y[valid]
        gv = np.asarray(groups)[valid] if groups is not None else None

        n_b = len(Xv)
        simplex = _canonical_simplex(n_b)
        if gv is not None:
            n_uniq_g = len(np.unique(gv))
            if n_uniq_g < 2:
                raise ValueError(f"Grouped cross-validation requires at least 2 unique groups, got {n_uniq_g}.")
            n_splits, n_rep = min(5, n_uniq_g), 1
            splits = list(GroupKFold(n_splits=n_splits).split(Xv[0], yv, gv))
        else:
            n_splits = min(5, max(2, len(yv) // 5))
            n_rep = 3 if len(yv) <= 180 else 1
            cv = (
                RepeatedKFold(n_splits=n_splits, n_repeats=n_rep, random_state=self.seed)
                if n_rep > 1
                else KFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            )
            splits = list(cv.split(Xv[0]))

        rep_folds = [[] for _ in range(n_rep)]
        for ks, (tr_i, va_i) in enumerate(splits):
            K_trs, K_vas = [], []
            for Xm in Xv:
                _, _, _, Kt, Kv = _trace_norm_gram(Xm[tr_i], Xm[va_i])
                K_trs.append(Kt)
                K_vas.append(Kv)
            rep_folds[ks // n_splits].append((tr_i, va_i, K_trs, K_vas))

        lams = [0.002, 0.01, 0.05, 0.25, 1.25, 6.0]

        def _eval_pi(pi_vec):
            fold_factors = []
            for folds in rep_folds:
                ff = []
                for tr_i, va_i, K_trs, K_vas in folds:
                    Kt = sum(pi_vec[m] * K_trs[m] for m in range(n_b))
                    Kv = sum(pi_vec[m] * K_vas[m] for m in range(n_b))
                    Q, ev, _, _ = _factor_kernel(Kt)
                    Qty = Q.T @ (yv[tr_i] - yv[tr_i].mean())
                    ff.append((tr_i, va_i, Q, ev, Qty, Kt, Kv))
                fold_factors.append(ff)

            best_sc, best_lam, best_fs = -2.0, 0.05, []
            for lam in lams:
                r_reps, fs = [], []
                for ff in fold_factors:
                    oof = np.zeros(len(yv), dtype=np.float64)
                    for tr_i, va_i, Q, ev, Qty, Kt, Kv in ff:
                        a = Q @ (Qty / (ev + float(len(tr_i)) * lam))
                        p = Kv @ a
                        tr_p = Kt @ a
                        oof[va_i] = (p - tr_p.mean()) / (tr_p.std() + 1e-6)
                        rf = spearmanr(p, yv[va_i]).statistic
                        fs.append(float(rf) if np.isfinite(rf) else np.nan)
                    r = spearmanr(oof, yv).statistic
                    if np.isfinite(r):
                        r_reps.append(r)
                sc = float(np.mean(r_reps)) if r_reps else -2.0
                if sc > best_sc:
                    best_sc, best_lam, best_fs = sc, lam, fs
            return best_sc, best_lam, best_fs

        v_scores, v_folds = [], []
        for pi_c in simplex:
            sc, _, fs = _eval_pi(pi_c)
            v_scores.append(sc)
            v_folds.append(fs)

        self.order_weights_ = _bma_simplex_posterior(v_scores, v_folds, simplex, n_splits, beta=2.5)
        best_sc, lam_star, _ = _eval_pi(self.order_weights_)
        self.best_cfg_ = {
            "pi": [round(float(x), 3) for x in self.order_weights_],
            "lam": lam_star,
            "inner_rho": round(best_sc, 4),
        }

        self._scalers = []
        K_full = np.zeros((len(yv), len(yv)), dtype=np.float64)
        for m, Xm in enumerate(Xv):
            mu, tr_sc, Xc, Km = _trace_norm_gram(Xm)
            self._scalers.append((mu, tr_sc, Xc))
            K_full += self.order_weights_[m] * Km
        Q, ev, _, _ = _factor_kernel(K_full)
        self.alpha_ = Q @ ((Q.T @ (yv - yv.mean())) / (ev + float(len(yv)) * lam_star))
        p_tr = K_full @ self.alpha_
        self.mu_p_, self.sd_p_ = float(p_tr.mean()), float(p_tr.std() + 1e-6)
        return self

    def predict(self, blocks):
        bad = ~_finite_row_mask(blocks)
        K_te = None
        for m, (X, (mu, tr_sc, Xc)) in enumerate(zip(blocks, self._scalers)):
            Xm = np.nan_to_num(np.asarray(X, dtype=np.float64), 0.0)
            Km = ((Xm - mu) @ Xc.T) / tr_sc
            K_te = self.order_weights_[m] * Km if K_te is None else K_te + self.order_weights_[m] * Km
        out = (((K_te @ self.alpha_) - self.mu_p_) / self.sd_p_).astype(np.float32)
        if np.any(bad):
            out[bad] = np.nan
        return out


class EcoTrajKernelClassifier:

    def __init__(self, balance_power=0.5, seed=42):
        self.balance_power = float(balance_power)
        self.seed = int(seed)

    def fit(self, blocks, y, groups=None):
        feat_valid = _finite_row_mask(blocks)
        blocks = [np.nan_to_num(np.asarray(X, dtype=np.float64), 0.0) for X in blocks]
        y_raw = np.asarray(y)
        valid = np.array(
            [
                (v is not None)
                and (not (isinstance(v, (float, np.floating)) and np.isnan(v)))
                and (str(v).strip().lower() not in ("nan", "none", "", "[]"))
                for v in y_raw
            ],
            dtype=bool,
        ) & feat_valid
        Xv = [X[valid] for X in blocks]
        yv_raw = y_raw[valid]
        self.classes_, yv = np.unique(yv_raw, return_inverse=True)
        C = len(self.classes_)
        gv = np.asarray(groups)[valid] if groups is not None else None

        counts = np.bincount(yv, minlength=C).astype(np.float64)
        cw = (float(len(yv)) / (float(C) * np.maximum(counts, 1.0))) ** self.balance_power

        n_b = len(Xv)
        simplex = _canonical_simplex(n_b)
        if gv is not None:
            n_uniq_g = len(np.unique(gv))
            if n_uniq_g < 2:
                raise ValueError(f"Grouped cross-validation requires at least 2 unique groups, got {n_uniq_g}.")
            n_splits, n_rep = min(5, n_uniq_g), 1
            splits = list(GroupKFold(n_splits=n_splits).split(Xv[0], yv, gv))
        else:
            n_splits = min(5, max(2, int(counts.min())))
            n_rep = 2 if len(yv) <= 180 else 1
            cv = (
                RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_rep, random_state=self.seed)
                if n_rep > 1
                else StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            )
            splits = list(cv.split(Xv[0], yv))

        rep_folds = [[] for _ in range(n_rep)]
        for ks, (tr_i, va_i) in enumerate(splits):
            K_trs, K_vas = [], []
            for Xm in Xv:
                _, _, _, Kt, Kv = _trace_norm_gram(Xm[tr_i], Xm[va_i])
                K_trs.append(Kt)
                K_vas.append(Kv)
            rep_folds[ks // n_splits].append((tr_i, va_i, K_trs, K_vas))

        lams = [0.005, 0.025, 0.12, 0.6, 3.0, 15.0]

        def _eval_pi(pi_vec):
            fold_factors = []
            for folds in rep_folds:
                ff = []
                for tr_i, va_i, K_trs, K_vas in folds:
                    Kt = sum(pi_vec[m] * K_trs[m] for m in range(n_b))
                    Kv = sum(pi_vec[m] * K_vas[m] for m in range(n_b))
                    Q, _, s, U = _factor_kernel(Kt)
                    c_tr = np.bincount(yv[tr_i], minlength=C).astype(np.float64)
                    cw_tr = (
                        float(len(tr_i)) / (float(C) * np.maximum(c_tr, 1.0))
                    ) ** self.balance_power
                    ff.append((tr_i, va_i, Q, s, U, Kv, cw_tr))
                fold_factors.append(ff)

            best_sc, best_lam, best_fs = -1.0, 0.12, []
            for lam in lams:
                reps, fs = [], []
                for ff in fold_factors:
                    oof_p = np.zeros((len(yv), C), dtype=np.float64)
                    for tr_i, va_i, Q, s, U, Kv, cw_tr in ff:
                        A, b = _solve_rkhs_multiclass(Q, s, U, yv[tr_i], C, lam, cw_tr)
                        lg_va = Kv @ A + b[None, :]
                        lg_va -= lg_va.max(axis=1, keepdims=True)
                        pr_va = np.exp(lg_va)
                        pr_va /= pr_va.sum(axis=1, keepdims=True) + 1e-12
                        oof_p[va_i] = pr_va
                        yh_va = pr_va.argmax(axis=1)
                        fs.append(
                            float(
                                0.5 * accuracy_score(yv[va_i], yh_va)
                                + 0.5 * f1_score(yv[va_i], yh_va, average="macro", zero_division=0)
                            )
                        )
                    yh = oof_p.argmax(axis=1)
                    reps.append(
                        float(
                            0.5 * accuracy_score(yv, yh)
                            + 0.5 * f1_score(yv, yh, average="macro", zero_division=0)
                        )
                    )
                sc = float(np.mean(reps))
                if sc > best_sc:
                    best_sc, best_lam, best_fs = sc, lam, fs
            return best_sc, best_lam, best_fs

        v_scores, v_folds = [], []
        for pi_c in simplex:
            sc, _, fs = _eval_pi(pi_c)
            v_scores.append(sc)
            v_folds.append(fs)
        self.order_weights_ = _bma_simplex_posterior(v_scores, v_folds, simplex, n_splits, beta=2.5)
        best_sc, lam_star, _ = _eval_pi(self.order_weights_)
        self.best_cfg_ = {
            "pi": [round(float(x), 3) for x in self.order_weights_],
            "lam": lam_star,
            "inner_acc_f1": round(best_sc, 4),
        }

        self._scalers = []
        K_full = np.zeros((len(yv), len(yv)), dtype=np.float64)
        for m, Xm in enumerate(Xv):
            mu, tr_sc, Xc, Km = _trace_norm_gram(Xm)
            self._scalers.append((mu, tr_sc, Xc))
            K_full += self.order_weights_[m] * Km
        Q, _, s, U = _factor_kernel(K_full)
        self.A_, self.b_ = _solve_rkhs_multiclass(Q, s, U, yv, C, lam_star, cw)
        return self

    def predict_proba(self, blocks):
        bad = ~_finite_row_mask(blocks)
        K_te = None
        for m, (X, (mu, tr_sc, Xc)) in enumerate(zip(blocks, self._scalers)):
            Xm = np.nan_to_num(np.asarray(X, dtype=np.float64), 0.0)
            Km = ((Xm - mu) @ Xc.T) / tr_sc
            K_te = self.order_weights_[m] * Km if K_te is None else K_te + self.order_weights_[m] * Km
        logits = K_te @ self.A_ + self.b_[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        pr = np.exp(logits)
        out = (pr / (pr.sum(axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        if np.any(bad):
            out[bad, :] = np.nan
        return out

    def predict(self, blocks):
        probs = self.predict_proba(blocks)
        bad = ~np.all(np.isfinite(probs), axis=1)
        if not np.any(bad):
            return self.classes_[probs.argmax(axis=1)]
        safe_probs = np.where(np.isfinite(probs), probs, -np.inf)
        preds = self.classes_[safe_probs.argmax(axis=1)]
        if np.issubdtype(preds.dtype, np.floating):
            preds = preds.copy()
            preds[bad] = np.nan
            return preds
        out = preds.astype(object)
        out[bad] = None
        return out
