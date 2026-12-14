import numpy as np
import torch
from scipy.spatial import cKDTree


def _norm_fovs(fovs, scaler_params=None, inductive_patient_norm=False, marker_free=False):
    if marker_free:
        return [
            (np.asarray(x, dtype=np.float32), np.asarray(x, dtype=np.float32), c)
            for x, c, _ in fovs
            if len(x) > 0
        ]
    valid = [(np.nan_to_num(np.asarray(x, dtype=np.float32), 0.0), c) for x, c, _ in fovs if len(x) > 0]
    if not valid:
        return []
    if inductive_patient_norm:
        all_x = np.vstack([x for x, _ in valid])
        lo = np.quantile(all_x, 0.01, axis=0).astype(np.float32)
        hi = np.quantile(all_x, 0.99, axis=0).astype(np.float32)
        xc = np.clip(all_x, lo, hi)
        mu = xc.mean(axis=0).astype(np.float32)
        sd = (xc.std(axis=0) + 1e-4).astype(np.float32)
    else:
        lo, hi, mu, sd = scaler_params
    return [
        (np.clip((np.clip(x, lo, hi) - mu) / sd, -5.0, 5.0).astype(np.float32), x, c) for x, c in valid
    ]


def _fit_cell_scaler(train_patients, max_cells=120000, seed=42):
    rng = np.random.default_rng(seed)
    all_fovs = [x for p in train_patients for x, _, _ in p["fovs"] if len(x) > 0]
    tot = sum(len(x) for x in all_fovs)
    keep_p = min(1.0, max_cells / max(1, tot))
    chunks = []
    for x in all_fovs:
        if keep_p < 1.0:
            sel = rng.random(len(x)) < keep_p
            if sel.sum() > 0:
                chunks.append(x[sel])
        else:
            chunks.append(x)
    if not chunks:
        raise ValueError("Cannot fit cell scaler: training patients contain no cells.")
    X = np.vstack(chunks).astype(np.float32)
    X = np.where(np.isfinite(X), X, np.nan)
    all_missing = np.where(~np.isfinite(X).any(axis=0))[0]
    if len(all_missing) > 0:
        raise ValueError(f"Channel(s) {all_missing.tolist()} contain no finite values.")
    lo = np.nanquantile(X, 0.01, axis=0).astype(np.float32)
    hi = np.nanquantile(X, 0.99, axis=0).astype(np.float32)
    Xc = np.clip(X, lo, hi)
    mu = np.nanmean(Xc, axis=0).astype(np.float32)
    sd = (np.nanstd(Xc, axis=0) + 1e-4).astype(np.float32)
    return lo, hi, mu, sd


def _sp_agg_np(X, idx, w):
    return (X[idx] * w[:, :, None]).sum(axis=1)


def _sp_agg_torch(X, idx, w):
    return (X[idx] * w.unsqueeze(-1)).sum(dim=1)


def _build_fov_graph_fast(
    coords, sigma_micro=25.0, sigma_meso=75.0, k_micro=12, k_meso=28, device=None
):
    n = len(coords)
    if n < 3:
        z_i = np.zeros((n, 1), dtype=np.int64)
        z_w = np.ones((n, 1), dtype=np.float32)
        return z_i, z_w, z_i, z_w
    k2 = min(k_meso, n - 1)
    k1 = min(k_micro, k2)

    use_gpu = (device is not None) and (device.type == "cuda") and (n <= 3000)
    if use_gpu:
        with torch.no_grad():
            c_t = torch.from_numpy(np.ascontiguousarray(coords, dtype=np.float32)).to(device)
            D = torch.cdist(c_t, c_t, p=2.0)
            D.fill_diagonal_(-1.0)
            dists, idx = torch.topk(D, k=k2 + 1, dim=1, largest=False, sorted=True)
            d2 = torch.clamp(dists[:, 1 : k2 + 1], min=0.0)
            idx2 = idx[:, 1 : k2 + 1]
            d1 = d2[:, :k1]
            idx1 = idx2[:, :k1]
            w1 = torch.exp(-0.5 * (d1 / sigma_micro) ** 2)
            w1 = w1 / (w1.sum(dim=1, keepdim=True) + 1e-8)
            w2 = torch.exp(-0.5 * (d2 / sigma_meso) ** 2)
            w2 = w2 / (w2.sum(dim=1, keepdim=True) + 1e-8)
            return (
                idx1.cpu().numpy().astype(np.int64),
                w1.cpu().numpy().astype(np.float32),
                idx2.cpu().numpy().astype(np.int64),
                w2.cpu().numpy().astype(np.float32),
            )

    tree = cKDTree(coords)
    dists, idx = tree.query(coords, k=k2 + 1, workers=-1)
    if dists.ndim == 1:
        dists, idx = dists[:, None], idx[:, None]
    self_mask = idx == np.arange(n)[:, None]
    if not np.all(self_mask[:, 0]):
        d2 = np.empty((n, k2), dtype=dists.dtype)
        idx2 = np.empty((n, k2), dtype=idx.dtype)
        for i in range(n):
            keep = idx[i] != i
            d2[i] = dists[i][keep][:k2]
            idx2[i] = idx[i][keep][:k2]
    else:
        d2, idx2 = dists[:, 1 : k2 + 1], idx[:, 1 : k2 + 1]
    d1, idx1 = d2[:, :k1], idx2[:, :k1]
    w1 = np.exp(-0.5 * (d1 / sigma_micro) ** 2).astype(np.float32)
    w1 /= w1.sum(axis=1, keepdims=True) + 1e-8
    w2 = np.exp(-0.5 * (d2 / sigma_meso) ** 2).astype(np.float32)
    w2 /= w2.sum(axis=1, keepdims=True) + 1e-8
    return idx1.astype(np.int64), w1, idx2.astype(np.int64), w2


def _pack_fov_list(fov_tuples, device):
    has_tgt = len(fov_tuples[0]) == 6
    xs, i1s, w1s, i2s, w2s, tgts, fids = [], [], [], [], [], [], []
    k1_max = max(t[1].shape[1] for t in fov_tuples)
    k2_max = max(t[3].shape[1] for t in fov_tuples)
    off = 0
    for fi, item in enumerate(fov_tuples):
        x, i1, w1, i2, w2 = item[:5]
        n = len(x)
        if i1.shape[1] < k1_max:
            pad = k1_max - i1.shape[1]
            i1 = np.pad(i1, ((0, 0), (0, pad)), mode="edge")
            w1 = np.pad(w1, ((0, 0), (0, pad)), mode="constant")
        if i2.shape[1] < k2_max:
            pad = k2_max - i2.shape[1]
            i2 = np.pad(i2, ((0, 0), (0, pad)), mode="edge")
            w2 = np.pad(w2, ((0, 0), (0, pad)), mode="constant")
        xs.append(x)
        i1s.append(i1 + off)
        w1s.append(w1)
        i2s.append(i2 + off)
        w2s.append(w2)
        fids.append(np.full(n, fi, dtype=np.int64))
        if has_tgt:
            tgts.append(item[5])
        off += n

    xt = torch.from_numpy(np.vstack(xs)).to(device, non_blocking=True)
    i1t = torch.from_numpy(np.vstack(i1s)).to(device, non_blocking=True)
    w1t = torch.from_numpy(np.vstack(w1s)).to(device, non_blocking=True)
    i2t = torch.from_numpy(np.vstack(i2s)).to(device, non_blocking=True)
    w2t = torch.from_numpy(np.vstack(w2s)).to(device, non_blocking=True)
    fidt = torch.from_numpy(np.concatenate(fids)).to(device, non_blocking=True)
    if has_tgt:
        tgtt = torch.from_numpy(np.vstack(tgts)).to(device, non_blocking=True)
        return xt, i1t, w1t, i2t, w2t, fidt, tgtt
    return xt, i1t, w1t, i2t, w2t, fidt
