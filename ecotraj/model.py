import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from .graph import (
    _norm_fovs,
    _fit_cell_scaler,
    _sp_agg_np,
    _sp_agg_torch,
    _build_fov_graph_fast,
    _pack_fov_list,
)
from .solvers import _trace_norm_gram


class _LowRankOrthProjector:

    def __init__(self, max_rank=16, ridge_frac=0.05, seed=42):
        self.max_rank = int(max_rank)
        self.ridge_frac = float(ridge_frac)
        self.seed = int(seed)

    def fit_transform(self, Z1_tr, Z2_tr):
        n_tr, p1 = Z1_tr.shape
        r = min(self.max_rank, p1, max(2, n_tr // 8))
        self.pca = PCA(n_components=r, random_state=self.seed).fit(Z1_tr)
        U_tr = self.pca.transform(Z1_tr)
        self.u_sd = U_tr.std(axis=0, keepdims=True) + 1e-6
        U_std = U_tr / self.u_sd
        self.reg = Ridge(alpha=self.ridge_frac * float(n_tr)).fit(U_std, Z2_tr)
        Z2_orth = Z2_tr - self.reg.predict(U_std)
        self.frob = float(np.sqrt(np.mean(np.sum(Z2_orth**2, axis=1))) + 1e-6)
        return np.clip(Z2_orth / self.frob, -6.0, 6.0).astype(np.float32)

    def transform(self, Z1, Z2):
        U_std = self.pca.transform(Z1) / self.u_sd
        Z2_orth = Z2 - self.reg.predict(U_std)
        return np.clip(Z2_orth / self.frob, -6.0, 6.0).astype(np.float32)


def _cross_cov_orth(z_a, z_b):
    za = z_a - z_a.mean(dim=0, keepdim=True)
    zb = z_b - z_b.mean(dim=0, keepdim=True)
    za = za / (za.std(dim=0, keepdim=True) + 1e-5)
    zb = zb / (zb.std(dim=0, keepdim=True) + 1e-5)
    C = (za.T @ zb) / max(1, len(za))
    return (C**2).mean()


def _hilbert_scale(X_tr, X_te=None):
    X_tr = np.nan_to_num(np.asarray(X_tr, dtype=np.float32), 0.0)
    mu = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    Xc = X_tr - mu
    frob = float(np.sqrt(np.mean(np.sum(Xc * Xc, axis=1))) + 1e-6)
    Z_tr = np.clip(Xc / frob, -6.0, 6.0).astype(np.float32)
    if X_te is None:
        return mu, frob, Z_tr
    X_te = np.nan_to_num(np.asarray(X_te, dtype=np.float32), 0.0)
    Z_te = np.clip((X_te - mu) / frob, -6.0, 6.0).astype(np.float32)
    return mu, frob, Z_tr, Z_te


def ecotraj_unsupervised_distance(blocks, weights=None, max_rank=14):
    n_b = len(blocks)
    if weights is None:
        weights = [1.0 / n_b] * n_b
    K_tot = None
    for m, X in enumerate(blocks):
        _, _, _, Km = _trace_norm_gram(X)
        K_tot = weights[m] * Km if K_tot is None else K_tot + weights[m] * Km
    eigv, eigvec = np.linalg.eigh(0.5 * (K_tot + K_tot.T))
    idx = np.argsort(eigv)[::-1]
    r = min(max_rank, len(eigv) - 1, max(2, int((eigv > 1e-6 * max(float(eigv.max()), 1e-8)).sum())))
    emb = eigvec[:, idx[:r]] * np.sqrt(np.maximum(eigv[idx[:r]], 1e-10))[None, :]
    return cdist(emb, emb, metric="cosine").astype(np.float32)


class EcoGraphAE(nn.Module):

    def __init__(self, d_in, d_int, d_eco, hidden=96, marker_free=False):
        super().__init__()
        self.marker_free = bool(marker_free)

        self.register_buffer("W_int", torch.zeros(d_in, d_int))
        self.register_buffer("b_int", torch.zeros(d_int))
        self.register_buffer("W_nic", torch.zeros(2 * d_in, d_eco))
        self.register_buffer("b_nic", torch.zeros(d_eco))
        self.register_buffer("W_nbr_exp", torch.zeros(d_in, d_in))
        self.register_buffer("b_nbr_exp", torch.zeros(d_in))

        self.alpha_eco = nn.Parameter(torch.tensor(1.0))
        self.node_proj = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.g1_m1 = nn.Linear(hidden, hidden)
        self.g1_m2 = nn.Linear(hidden, hidden)
        self.g1_gr = nn.Linear(hidden, hidden)
        self.g1_ln = nn.LayerNorm(hidden)
        self.g2_self = nn.Linear(hidden, hidden)
        self.g2_nbr = nn.Linear(hidden, hidden)
        self.g2_ln = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(0.1)
        self.eco_res = nn.Linear(hidden, d_eco)
        self.eco_dec = nn.Sequential(
            nn.Linear(d_eco, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3 * d_in),
        )

    def encode_packed(
        self, x, idx1, w1, idx2, w2, fov_ids=None, n_fovs=1, mask_prob=0.0, stain_jitter=False
    ):
        z_int = x if self.marker_free else (x @ self.W_int + self.b_int)
        xin_sp = x
        if self.training and stain_jitter and (not self.marker_free):
            if fov_ids is not None and n_fovs > 1:
                gain = torch.empty((n_fovs, x.shape[1]), device=x.device).uniform_(0.85, 1.15)[fov_ids]
            else:
                gain = torch.empty((1, x.shape[1]), device=x.device).uniform_(0.85, 1.15)
            xin_sp = x * gain
        if self.training and mask_prob > 0.0:
            keep = (torch.rand_like(x) > mask_prob).float()
            xin_sp = xin_sp * keep

        n1_x = _sp_agg_torch(xin_sp, idx1, w1)
        n2_x = _sp_agg_torch(xin_sp, idx2, w2)
        res1_x = n1_x - (xin_sp @ self.W_nbr_exp + self.b_nbr_exp)
        h_lin = torch.cat([res1_x, n1_x - n2_x], dim=-1) @ self.W_nic + self.b_nic

        h0 = self.node_proj(xin_sp)
        m1 = _sp_agg_torch(h0, idx1, w1)
        m2 = _sp_agg_torch(h0, idx2, w2)
        h1 = self.drop(F.silu(self.g1_ln(self.g1_m1(m1) + self.g1_m2(m2) + self.g1_gr(m1 - m2))))
        h1_nbr = _sp_agg_torch(h1, idx1, w1)
        h2 = self.drop(F.silu(self.g2_ln(self.g2_self(h1) + self.g2_nbr(h1_nbr))))
        h_eco = h_lin + self.alpha_eco * self.eco_res(h2)
        return z_int, h_eco

    def decode(self, h_eco):
        return self.eco_dec(h_eco)


class EcoTrajFeaturizer:

    def __init__(
        self,
        n_int_archetypes=256,
        n_niche_archetypes=64,
        d_int=20,
        d_eco=20,
        sigma_micro=25.0,
        sigma_meso=75.0,
        gnn_epochs=20,
        marker_free=False,
        inductive_patient_norm=False,
        seed=42,
        device=None,
    ):
        self.M_int = int(n_int_archetypes)
        self.K_nic = int(n_niche_archetypes)
        self.d_int = int(d_int)
        self.d_eco = int(d_eco)
        self.sigma_micro = float(sigma_micro)
        self.sigma_meso = float(sigma_meso)
        self.gnn_epochs = int(gnn_epochs)
        self.marker_free = bool(marker_free)
        self.inductive_patient_norm = bool(inductive_patient_norm)
        self.seed = int(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def _prepare_graphs(self, patients, scaler_params=None):
        out = []
        for p in patients:
            fov_items = []
            for xn, xraw, coords in _norm_fovs(
                p["fovs"], scaler_params, self.inductive_patient_norm, self.marker_free
            ):
                idx1, w1, idx2, w2 = _build_fov_graph_fast(
                    coords, self.sigma_micro, self.sigma_meso, device=self.device
                )
                fov_items.append((xn, xraw, idx1, w1, idx2, w2))
            out.append(fov_items)
        return out

    def _batch_encode_fovs(self, flat_fovs, max_cells_chunk=16000):
        results = [None] * len(flat_fovs)
        chunk, chunk_ids, n_cur = [], [], 0

        def _flush():
            if not chunk:
                return
            pack_in = [(f[0], f[2], f[3], f[4], f[5]) for f in chunk]
            xt, i1t, w1t, i2t, w2t, _ = _pack_fov_list(pack_in, self.device)
            with torch.no_grad():
                zi, he = self.gnn.encode_packed(
                    xt, i1t, w1t, i2t, w2t, mask_prob=0.0, stain_jitter=False
                )
            zi_np = zi.cpu().numpy().astype(np.float32)
            he_np = he.cpu().numpy().astype(np.float32)
            off = 0
            for idx_out, fov in zip(chunk_ids, chunk):
                n = len(fov[0])
                results[idx_out] = (zi_np[off : off + n], he_np[off : off + n])
                off += n

        for fi, fov in enumerate(flat_fovs):
            n = len(fov[0])
            if n == 0:
                continue
            if chunk and (n_cur + n > max_cells_chunk):
                _flush()
                chunk, chunk_ids, n_cur = [], [], 0
            chunk.append(fov)
            chunk_ids.append(fi)
            n_cur += n
        _flush()
        return results

    def _gpu_cosine_knn_hist(self, Z_np, lm_norm_t, k=5, chunk=32768):
        n = len(Z_np)
        m = lm_norm_t.shape[0]
        k_eff = min(k, m)
        hist = torch.zeros(m, device=self.device, dtype=torch.float64)
        with torch.no_grad():
            dists, idxs = [], []
            for s0 in range(0, n, chunk):
                zt = torch.from_numpy(Z_np[s0 : s0 + chunk]).to(self.device, non_blocking=True)
                zn = F.normalize(zt, p=2, dim=1, eps=1e-8)
                sim = zn @ lm_norm_t.T
                top_sim, top_idx = torch.topk(sim, k=k_eff, dim=1, largest=True)
                dists.append(torch.clamp(1.0 - top_sim, min=0.0))
                idxs.append(top_idx)
            dist_all = torch.cat(dists, dim=0)
            idx_all = torch.cat(idxs, dim=0)
            med = torch.median(dist_all) + 1e-6
            w = torch.exp(-dist_all / med)
            w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
            hist.scatter_add_(0, idx_all.reshape(-1), w.reshape(-1).to(torch.float64))
        return hist.cpu().numpy()

    def fit(self, train_patients, precomputed_graphs=None):
        self._fit_impl(train_patients, precomputed_graphs=precomputed_graphs, return_tr=False)
        return self

    def fit_transform(self, train_patients, precomputed_graphs=None):
        return self._fit_impl(train_patients, precomputed_graphs=precomputed_graphs, return_tr=True)

    def _fit_impl(self, train_patients, precomputed_graphs=None, return_tr=False):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        rng = np.random.default_rng(self.seed)

        self.scaler_params = (
            None if self.marker_free else _fit_cell_scaler(train_patients, seed=self.seed)
        )
        graphs = (
            precomputed_graphs
            if precomputed_graphs is not None
            else self._prepare_graphs(train_patients, self.scaler_params)
        )
        all_fovs = [item for pg in graphs for item in pg]
        self.d_in = all_fovs[0][0].shape[1]
        d_int = self.d_in if self.marker_free else min(self.d_int, self.d_in)
        d_eco = min(self.d_eco, 2 * self.d_in)

        self.moran_in_bio_space = self.d_in <= 48
        self.d_moran = self.d_in if self.moran_in_bio_space else min(14, d_int)

        tot_cells = sum(len(x) for x, *_ in all_fovs)
        keep_p = min(1.0, 90000 / max(1, tot_cells))
        xs_s, n1_s, n2_s = [], [], []
        for x, _, idx1, w1, idx2, w2 in all_fovs:
            n1 = _sp_agg_np(x, idx1, w1)
            n2 = _sp_agg_np(x, idx2, w2)
            if keep_p < 1.0:
                sel = rng.random(len(x)) < keep_p
                if sel.sum() > 0:
                    xs_s.append(x[sel])
                    n1_s.append(n1[sel])
                    n2_s.append(n2[sel])
            else:
                xs_s.append(x)
                n1_s.append(n1)
                n2_s.append(n2)
        Xs = np.vstack(xs_s).astype(np.float32)
        N1s = np.vstack(n1_s).astype(np.float32)
        N2s = np.vstack(n2_s).astype(np.float32)

        nbr_reg = Ridge(alpha=10.0).fit(Xs, N1s)
        res1_s = N1s - nbr_reg.predict(Xs).astype(np.float32)
        lin_nic_s = np.hstack([res1_s, N1s - N2s]).astype(np.float32)
        pca_nic = PCA(n_components=d_eco, random_state=self.seed + 1).fit(lin_nic_s)

        self.gnn = EcoGraphAE(
            d_in=self.d_in,
            d_int=d_int,
            d_eco=d_eco,
            hidden=96,
            marker_free=self.marker_free,
        ).to(self.device)

        with torch.no_grad():
            self.gnn.W_nbr_exp.copy_(torch.from_numpy(nbr_reg.coef_.T.astype(np.float32)))
            self.gnn.b_nbr_exp.copy_(torch.from_numpy(nbr_reg.intercept_.astype(np.float32)))
            self.gnn.W_nic.copy_(torch.from_numpy(pca_nic.components_.T.astype(np.float32)))
            self.gnn.b_nic.copy_(
                torch.from_numpy((-pca_nic.mean_ @ pca_nic.components_.T).astype(np.float32))
            )
            if not self.marker_free:
                pca_int = PCA(n_components=d_int, random_state=self.seed).fit(Xs)
                self.gnn.W_int.copy_(torch.from_numpy(pca_int.components_.T.astype(np.float32)))
                self.gnn.b_int.copy_(
                    torch.from_numpy((-pca_int.mean_ @ pca_int.components_.T).astype(np.float32))
                )

        max_fovs = min(len(all_fovs), 360)
        sel_idx = (
            rng.choice(len(all_fovs), size=max_fovs, replace=False)
            if len(all_fovs) > max_fovs
            else np.arange(len(all_fovs))
        )
        W_ne, b_ne = self.gnn.W_nbr_exp, self.gnn.b_nbr_exp
        fov_items_tr = []
        for fi in sel_idx:
            x, _, idx1, w1, idx2, w2 = all_fovs[fi]
            if len(x) < 3:
                continue
            xt = torch.from_numpy(x).to(self.device)
            i1, w1t = torch.from_numpy(idx1).to(self.device), torch.from_numpy(w1).to(self.device)
            i2, w2t = torch.from_numpy(idx2).to(self.device), torch.from_numpy(w2).to(self.device)
            with torch.no_grad():
                n1 = _sp_agg_torch(xt, i1, w1t)
                n2 = _sp_agg_torch(xt, i2, w2t)
                r1 = n1 - (xt @ W_ne + b_ne)
                r2hop = _sp_agg_torch(r1, i1, w1t)
                tgt_eco = torch.cat([r1, n1 - n2, r2hop], dim=-1).cpu().numpy().astype(np.float32)
            fov_items_tr.append((x, idx1, w1, idx2, w2, tgt_eco))

        opt = torch.optim.AdamW(self.gnn.parameters(), lr=2.5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.gnn_epochs)
        self.gnn.train()
        use_jitter = not self.marker_free
        batch_fovs = 12
        for _ in range(self.gnn_epochs):
            order = rng.permutation(len(fov_items_tr))
            for b0 in range(0, len(order), batch_fovs):
                bi = order[b0 : b0 + batch_fovs]
                batch_list = [fov_items_tr[int(k_i)] for k_i in bi]
                xt, i1t, w1t, i2t, w2t, fidt, tgtt = _pack_fov_list(batch_list, self.device)
                opt.zero_grad(set_to_none=True)
                zi, he = self.gnn.encode_packed(
                    xt,
                    i1t,
                    w1t,
                    i2t,
                    w2t,
                    fov_ids=fidt,
                    n_fovs=len(batch_list),
                    mask_prob=0.15,
                    stain_jitter=use_jitter,
                )
                eh = self.gnn.decode(he)
                loss = F.mse_loss(eh, tgtt)
                if len(he) > 4096:
                    s = torch.randperm(len(he), device=self.device)[:4096]
                    l_orth = _cross_cov_orth(zi[s].detach(), he[s])
                else:
                    l_orth = _cross_cov_orth(zi.detach(), he)
                loss = loss + 0.50 * l_orth
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.gnn.parameters(), 2.0)
                opt.step()
            sched.step()
        self.gnn.eval()
        del fov_items_tr

        tr_encoded_flat = self._batch_encode_fovs(all_fovs)
        zi_pool, he_pool = [], []
        for enc in tr_encoded_flat:
            if enc is None:
                continue
            zi, he = enc
            if keep_p < 1.0:
                sel = rng.random(len(he)) < keep_p
                if sel.sum() > 0:
                    if not self.marker_free:
                        zi_pool.append(zi[sel])
                    he_pool.append(he[sel])
            else:
                if not self.marker_free:
                    zi_pool.append(zi)
                he_pool.append(he)

        if not self.marker_free:
            Zi_all = np.vstack(zi_pool).astype(np.float32)
            km_i = MiniBatchKMeans(
                n_clusters=min(self.M_int, max(16, len(Zi_all) // 4)),
                random_state=self.seed,
                batch_size=4096,
                n_init=5,
            ).fit(Zi_all)
            self.lm_int = km_i.cluster_centers_.astype(np.float32)
            self._lm_int_norm_t = F.normalize(
                torch.from_numpy(self.lm_int).to(self.device), p=2, dim=1, eps=1e-8
            )

        He_all = np.vstack(he_pool).astype(np.float32)
        self.he_mu = He_all.mean(0, keepdims=True)
        self.he_sd = He_all.std(0, keepdims=True) + 1e-5
        He_s = (He_all - self.he_mu) / self.he_sd
        km_n = MiniBatchKMeans(
            n_clusters=min(self.K_nic, max(8, len(He_s) // 8)),
            random_state=self.seed + 1,
            batch_size=4096,
            n_init=5,
        ).fit(He_s)
        self.lm_nic = km_n.cluster_centers_.astype(np.float32)
        self._lm_nic_norm_t = F.normalize(
            torch.from_numpy(self.lm_nic).to(self.device), p=2, dim=1, eps=1e-8
        )

        raw_tr = self._extract_patient_raw(graphs, pre_encoded_flat=tr_encoded_flat)
        valid_tr = raw_tr["valid_mask"]
        if not np.any(valid_tr):
            raise ValueError("No scorable training patients (every patient has < 5 valid cells).")

        if self.marker_free:
            phi_1_tr = raw_tr["props_clr"]
        else:
            Li_v = np.maximum(raw_tr["lm_int"][valid_tr], 0.0) + 1e-6
            self.freq_int = Li_v.sum(0, keepdims=True) / Li_v.sum()
            phi_1_tr = self._chi_sq(np.maximum(raw_tr["lm_int"], 0.0) + 1e-6, self.freq_int)
        self.mu_1, self.frob_1, Z1_v = _hilbert_scale(phi_1_tr[valid_tr])
        self.mu_2, self.frob_2, Z2_v = _hilbert_scale(raw_tr["moran"][valid_tr])

        Ln_v = np.maximum(raw_tr["lm_nic"][valid_tr], 0.0) + 1e-6
        self.freq_nic = Ln_v.sum(0, keepdims=True) / Ln_v.sum()
        gnn_raw_tr = np.hstack(
            [self._chi_sq(np.maximum(raw_tr["lm_nic"], 0.0) + 1e-6, self.freq_nic), raw_tr["he_mean"]]
        ).astype(np.float32)
        self.mu_3, self.frob_3, Z3_raw_v = _hilbert_scale(gnn_raw_tr[valid_tr])
        orth_rank = min(16, max(4, len(Z1_v) // 20))
        self.orth_gnn = _LowRankOrthProjector(max_rank=orth_rank, ridge_frac=0.10, seed=self.seed)
        Z3_v = self.orth_gnn.fit_transform(Z1_v, Z3_raw_v)

        if return_tr:
            if np.all(valid_tr):
                Z1_tr, Z2_tr, Z3_tr, Z3_raw_tr = Z1_v, Z2_v, Z3_v, Z3_raw_v
                moran_tr = raw_tr["moran"]
            else:
                n_p = len(valid_tr)
                Z1_tr = np.full((n_p, Z1_v.shape[1]), np.nan, dtype=np.float32)
                Z2_tr = np.full((n_p, Z2_v.shape[1]), np.nan, dtype=np.float32)
                Z3_tr = np.full((n_p, Z3_v.shape[1]), np.nan, dtype=np.float32)
                Z3_raw_tr = np.full((n_p, Z3_raw_v.shape[1]), np.nan, dtype=np.float32)
                moran_tr = raw_tr["moran"].copy()
                Z1_tr[valid_tr] = Z1_v
                Z2_tr[valid_tr] = Z2_v
                Z3_tr[valid_tr] = Z3_v
                Z3_raw_tr[valid_tr] = Z3_raw_v
                moran_tr[~valid_tr] = np.nan
            return {
                "phi_1": Z1_tr,
                "phi_2": Z2_tr,
                "phi_3": Z3_tr,
                "phi_3_unorth": Z3_raw_tr,
                "moran_raw": moran_tr,
                "valid_mask": valid_tr,
            }
        return None

    @staticmethod
    def _chi_sq(L, col_freq):
        E = L.sum(axis=1, keepdims=True) @ col_freq
        return ((L - E) / np.sqrt(E + 1e-12)).astype(np.float32)

    def _extract_patient_raw_gpu_stream(self, graphs, max_cells_chunk=32000):
        n_p = len(graphs)
        dm = self.d_moran
        iu_m = np.triu_indices(dm)
        n_m = len(iu_m[0])

        lm_i = None if self.marker_free else np.zeros((n_p, len(self.lm_int)), dtype=np.float64)
        lm_n = np.zeros((n_p, len(self.lm_nic)), dtype=np.float64)
        he_mean = np.zeros((n_p, self.he_mu.shape[1]), dtype=np.float32)
        props_clr = np.zeros((n_p, self.d_in), dtype=np.float32) if self.marker_free else None
        moran = np.zeros((n_p, 2 * n_m), dtype=np.float32)
        valid_mask = np.zeros(n_p, dtype=bool)

        he_mu_t = torch.from_numpy(self.he_mu.astype(np.float32)).to(self.device)
        he_sd_t = torch.from_numpy(self.he_sd.astype(np.float32)).to(self.device)
        k_i = 0 if self.marker_free else min(5, self._lm_int_norm_t.shape[0])
        k_n = min(5, self._lm_nic_norm_t.shape[0])

        p_chunk, n_cur = [], 0

        def _flush_patients():
            if not p_chunk:
                return
            pack_in = []
            xraw_list = []
            p_slices = []
            c_off = 0
            for pi in p_chunk:
                p_start = c_off
                for x, xraw, idx1, w1, idx2, w2 in graphs[pi]:
                    if len(x) < 5:
                        continue
                    pack_in.append((x, idx1, w1, idx2, w2))
                    if self.moran_in_bio_space and self.inductive_patient_norm:
                        xraw_list.append(xraw.astype(np.float32, copy=False))
                    c_off += len(x)
                p_slices.append((pi, p_start, c_off))

            if not pack_in:
                return

            xt, i1t, w1t, i2t, w2t, _ = _pack_fov_list(pack_in, self.device)
            with torch.no_grad():
                zi, he = self.gnn.encode_packed(
                    xt, i1t, w1t, i2t, w2t, mask_prob=0.0, stain_jitter=False
                )

                if self.moran_in_bio_space:
                    Zm_raw = (
                        torch.from_numpy(np.vstack(xraw_list)).to(self.device, non_blocking=True)
                        if self.inductive_patient_norm
                        else xt
                    )
                else:
                    Zm_raw = zi[:, :dm]
                Zm = Zm_raw.to(torch.float64).clone()
                for _, s0, s1 in p_slices:
                    if s1 > s0:
                        Zm[s0:s1] -= Zm[s0:s1].mean(dim=0, keepdim=True)
                Zm1 = _sp_agg_torch(Zm, i1t, w1t.to(torch.float64))
                Zm2 = _sp_agg_torch(Zm, i2t, w2t.to(torch.float64))

                if not self.marker_free:
                    zn_i = F.normalize(zi, p=2, dim=1, eps=1e-8)
                    top_sim_i, top_idx_i = torch.topk(
                        zn_i @ self._lm_int_norm_t.T, k=k_i, dim=1, largest=True
                    )
                    dist_i = torch.clamp(1.0 - top_sim_i, min=0.0)

                He_s = (he - he_mu_t) / he_sd_t
                zn_n = F.normalize(He_s, p=2, dim=1, eps=1e-8)
                top_sim_n, top_idx_n = torch.topk(
                    zn_n @ self._lm_nic_norm_t.T, k=k_n, dim=1, largest=True
                )
                dist_n = torch.clamp(1.0 - top_sim_n, min=0.0)

                for pi, s0, s1 in p_slices:
                    nt = s1 - s0
                    if nt <= 0:
                        continue
                    valid_mask[pi] = True
                    nt_f = float(nt)
                    if self.marker_free:
                        a_sum = xt[s0:s1].sum(dim=0).to(torch.float64)
                        a_p = (a_sum + 0.5) / (nt_f + 0.5 * self.d_in)
                        la = torch.log(torch.clamp(a_p, min=1e-6, max=1.0))
                        props_clr[pi] = (la - la.mean()).cpu().numpy().astype(np.float32)

                    Zp = Zm[s0:s1]
                    Zp1 = Zm1[s0:s1]
                    Zp2 = Zm2[s0:s1]
                    S0 = (Zp.T @ Zp) / nt_f
                    T1 = (Zp.T @ Zp1) / nt_f
                    C1 = 0.5 * (T1 + T1.T)
                    T2 = (Zp.T @ Zp2) / nt_f
                    C2 = 0.5 * (T2 + T2.T)
                    if self.moran_in_bio_space:
                        dv = torch.clamp(torch.diag(S0), min=0.0)
                        sd = torch.sqrt(dv + 0.05 * (dv.mean() + 1e-6))
                        den = torch.outer(sd, sd)
                        M1 = torch.clamp(C1 / den, -1.0, 1.0).cpu().numpy()
                        M2 = torch.clamp(C2 / den, -1.0, 1.0).cpu().numpy()
                    else:
                        S0_np, C1_np, C2_np = S0.cpu().numpy(), C1.cpu().numpy(), C2.cpu().numpy()
                        tr_reg = 0.05 * (float(np.trace(S0_np)) / dm + 1e-6)
                        eigv, eigvec = np.linalg.eigh(0.5 * (S0_np + S0_np.T) + tr_reg * np.eye(dm))
                        inv_sqrt = (eigvec * (1.0 / np.sqrt(np.maximum(eigv, 1e-8)))) @ eigvec.T
                        M1 = np.clip(inv_sqrt @ C1_np @ inv_sqrt, -1.0, 1.0)
                        M2 = np.clip(inv_sqrt @ C2_np @ inv_sqrt, -1.0, 1.0)
                    moran[pi] = np.concatenate([M1[iu_m], (M1 - M2)[iu_m]]).astype(np.float32)

                    if not self.marker_free:
                        di = dist_i[s0:s1]
                        wi = torch.exp(-di / (torch.median(di) + 1e-6))
                        wi = wi / (wi.sum(dim=1, keepdim=True) + 1e-8)
                        hi = torch.zeros(
                            self._lm_int_norm_t.shape[0], device=self.device, dtype=torch.float64
                        )
                        hi.scatter_add_(
                            0, top_idx_i[s0:s1].reshape(-1), wi.reshape(-1).to(torch.float64)
                        )
                        lm_i[pi] = hi.cpu().numpy()

                    he_mean[pi] = He_s[s0:s1].mean(dim=0).cpu().numpy().astype(np.float32)
                    dn = dist_n[s0:s1]
                    wn = torch.exp(-dn / (torch.median(dn) + 1e-6))
                    wn = wn / (wn.sum(dim=1, keepdim=True) + 1e-8)
                    hn = torch.zeros(
                        self._lm_nic_norm_t.shape[0], device=self.device, dtype=torch.float64
                    )
                    hn.scatter_add_(0, top_idx_n[s0:s1].reshape(-1), wn.reshape(-1).to(torch.float64))
                    lm_n[pi] = hn.cpu().numpy()

        for pi, fov_items in enumerate(graphs):
            n_p_cells = sum(len(x) for x, *_ in fov_items if len(x) >= 5)
            if p_chunk and (n_cur + n_p_cells > max_cells_chunk):
                _flush_patients()
                p_chunk, n_cur = [], 0
            p_chunk.append(pi)
            n_cur += n_p_cells
        _flush_patients()
        return {
            "lm_int": lm_i,
            "lm_nic": lm_n,
            "he_mean": he_mean,
            "props_clr": props_clr,
            "moran": moran,
            "valid_mask": valid_mask,
        }

    def _extract_patient_raw(self, graphs, pre_encoded_flat=None):
        if pre_encoded_flat is None and self.device.type == "cuda":
            return self._extract_patient_raw_gpu_stream(graphs)
        n_p = len(graphs)
        dm = self.d_moran
        iu_m = np.triu_indices(dm)
        n_m = len(iu_m[0])

        flat_fovs = [item for pg in graphs for item in pg]
        encoded_flat = (
            pre_encoded_flat if pre_encoded_flat is not None else self._batch_encode_fovs(flat_fovs)
        )

        lm_i = None if self.marker_free else np.zeros((n_p, len(self.lm_int)), dtype=np.float64)
        lm_n = np.zeros((n_p, len(self.lm_nic)), dtype=np.float64)
        he_mean = np.zeros((n_p, self.he_mu.shape[1]), dtype=np.float32)
        props_clr = np.zeros((n_p, self.d_in), dtype=np.float32) if self.marker_free else None
        moran = np.zeros((n_p, 2 * n_m), dtype=np.float32)
        valid_mask = np.zeros(n_p, dtype=bool)

        f_ptr = 0
        for pi, fov_items in enumerate(graphs):
            z_sum = np.zeros(dm, dtype=np.float64)
            m_fovs = []
            a_sum = np.zeros(self.d_in, dtype=np.float64) if self.marker_free else None
            n_tot = 0.0
            zis, hes = [], []

            for x, xraw, idx1, w1, idx2, w2 in fov_items:
                enc = encoded_flat[f_ptr]
                f_ptr += 1
                if enc is None or len(x) < 5:
                    continue
                zi, he = enc
                n_c = len(x)
                n_tot += n_c
                if self.marker_free:
                    a_sum += x.sum(axis=0)
                else:
                    zis.append(zi)
                hes.append(he)

                if self.moran_in_bio_space:
                    Zm = (xraw if self.inductive_patient_norm else x).astype(np.float32)
                else:
                    Zm = zi[:, :dm].astype(np.float32)
                Zm64 = Zm.astype(np.float64)
                z_sum += Zm64.sum(axis=0)
                m_fovs.append((Zm64, idx1, w1, idx2, w2))

            if n_tot <= 0:
                continue
            valid_mask[pi] = True

            if self.marker_free:
                a_p = (a_sum + 0.5) / (n_tot + 0.5 * self.d_in)
                la = np.log(np.clip(a_p, 1e-6, 1.0))
                props_clr[pi] = (la - la.mean()).astype(np.float32)

            zb = z_sum / n_tot
            S0 = np.zeros((dm, dm), dtype=np.float64)
            C1 = np.zeros((dm, dm), dtype=np.float64)
            C2 = np.zeros((dm, dm), dtype=np.float64)
            for Zm64, idx1, w1, idx2, w2 in m_fovs:
                Zc = Zm64 - zb
                Zc1 = _sp_agg_np(Zc, idx1, w1.astype(np.float64))
                Zc2 = _sp_agg_np(Zc, idx2, w2.astype(np.float64))
                S0 += Zc.T @ Zc
                C1 += 0.5 * (Zc.T @ Zc1 + Zc1.T @ Zc)
                C2 += 0.5 * (Zc.T @ Zc2 + Zc2.T @ Zc)
            S0 /= n_tot
            C1 /= n_tot
            C2 /= n_tot
            if self.moran_in_bio_space:
                diag_v = np.maximum(np.diag(S0), 0.0)
                sd = np.sqrt(diag_v + 0.05 * (float(np.mean(diag_v)) + 1e-6))
                den = np.outer(sd, sd)
                M1 = np.clip(C1 / den, -1.0, 1.0)
                M2 = np.clip(C2 / den, -1.0, 1.0)
            else:
                tr_reg = 0.05 * (float(np.trace(S0)) / dm + 1e-6)
                eigv, eigvec = np.linalg.eigh(0.5 * (S0 + S0.T) + tr_reg * np.eye(dm))
                inv_sqrt = (eigvec * (1.0 / np.sqrt(np.maximum(eigv, 1e-8)))) @ eigvec.T
                M1 = np.clip(inv_sqrt @ C1 @ inv_sqrt, -1.0, 1.0)
                M2 = np.clip(inv_sqrt @ C2 @ inv_sqrt, -1.0, 1.0)
            moran[pi] = np.concatenate([M1[iu_m], (M1 - M2)[iu_m]]).astype(np.float32)

            if (not self.marker_free) and zis:
                lm_i[pi] = self._gpu_cosine_knn_hist(np.vstack(zis), self._lm_int_norm_t, k=5)

            if hes:
                He = (np.vstack(hes) - self.he_mu) / self.he_sd
                he_mean[pi] = He.mean(axis=0)
                lm_n[pi] = self._gpu_cosine_knn_hist(He, self._lm_nic_norm_t, k=5)

        return {
            "lm_int": lm_i,
            "lm_nic": lm_n,
            "he_mean": he_mean,
            "props_clr": props_clr,
            "moran": moran,
            "valid_mask": valid_mask,
        }

    def transform(self, patients, precomputed_graphs=None):
        graphs = (
            precomputed_graphs
            if precomputed_graphs is not None
            else self._prepare_graphs(patients, self.scaler_params)
        )
        raw = self._extract_patient_raw(graphs)
        valid_mask = raw["valid_mask"]
        if self.marker_free:
            phi_1 = raw["props_clr"]
        else:
            phi_1 = self._chi_sq(np.maximum(raw["lm_int"], 0.0) + 1e-6, self.freq_int)
        Z1 = np.clip((phi_1 - self.mu_1) / self.frob_1, -6.0, 6.0).astype(np.float32)
        Z2 = np.clip((raw["moran"] - self.mu_2) / self.frob_2, -6.0, 6.0).astype(np.float32)

        gnn_raw = np.hstack(
            [self._chi_sq(np.maximum(raw["lm_nic"], 0.0) + 1e-6, self.freq_nic), raw["he_mean"]]
        ).astype(np.float32)
        Z3_raw = np.clip((gnn_raw - self.mu_3) / self.frob_3, -6.0, 6.0).astype(np.float32)
        Z3 = self.orth_gnn.transform(Z1, Z3_raw)
        moran_raw = raw["moran"]
        if not np.all(valid_mask):
            Z1 = Z1.copy()
            Z2 = Z2.copy()
            Z3 = Z3.copy()
            Z3_raw = Z3_raw.copy()
            moran_raw = moran_raw.copy()
            Z1[~valid_mask] = np.nan
            Z2[~valid_mask] = np.nan
            Z3[~valid_mask] = np.nan
            Z3_raw[~valid_mask] = np.nan
            moran_raw[~valid_mask] = np.nan
        return {
            "phi_1": Z1,
            "phi_2": Z2,
            "phi_3": Z3,
            "phi_3_unorth": Z3_raw,
            "moran_raw": moran_raw,
            "valid_mask": valid_mask,
        }
