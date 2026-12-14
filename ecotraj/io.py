import numpy as np


def align_shared_markers(cohort_a, cohort_b):

    def canonical_indices(markers):
        indices = {}
        for i, marker in enumerate(markers):
            key = "PANCK" if marker.startswith("PANCK") else marker
            if not key.startswith("DNAIRIDIUM"):
                indices.setdefault(key, i)
        return indices

    alias_a = canonical_indices(cohort_a["markers"])
    alias_b = canonical_indices(cohort_b["markers"])
    shared_keys = sorted(set(alias_a) & set(alias_b))
    idx_a = [alias_a[k] for k in shared_keys]
    idx_b = [alias_b[k] for k in shared_keys]

    def _slice(cohort, idxs):
        pts = []
        for p in cohort["patients"]:
            p2 = dict(p)
            p2["fovs"] = [(x[:, idxs], c, fid) for x, c, fid in p["fovs"]]
            pts.append(p2)
        return {"cohort": cohort["cohort"], "markers": shared_keys, "patients": pts}

    return _slice(cohort_a, idx_a), _slice(cohort_b, idx_b), shared_keys


_METADATA = {
    "Decidua": {"ega": np.float64, "remodeling": np.float64},
    "METABRIC": {
        "os_time": np.float64,
        "os_event": np.int32,
        "grade": np.float64,
        "subtype": str,
        "npi": np.float64,
    },
    "Basel": {"os_time": np.float64, "os_event": np.int32, "grade": np.float64, "subtype": str},
}


def save_demo_cohort(path, cohort):
    name, patients = cohort["cohort"], cohort["patients"]
    fields = _METADATA[name]
    markers = np.asarray(cohort["markers"], dtype=str)
    fov_ids, owners, offsets, values, positions = [], [], [0], [], []
    for owner, patient in enumerate(patients):
        for x, xy, fid in patient["fovs"]:
            x = np.asarray(x, dtype=np.float32)
            xy = np.asarray(xy, dtype=np.float32)
            if x.ndim != 2 or x.shape[1] != len(markers) or xy.shape != (len(x), 2):
                raise ValueError(f"Inconsistent cell arrays in FOV {fid}")
            fov_ids.append(fid)
            owners.append(owner)
            offsets.append(offsets[-1] + len(x))
            values.append(x)
            positions.append(xy)
    np.savez_compressed(
        path,
        cohort=np.asarray(name, dtype=str),
        markers=markers,
        patient_ids=np.asarray([p["pid"] for p in patients], dtype=str),
        fov_ids=np.asarray(fov_ids, dtype=str),
        fov_patient_idx=np.asarray(owners, dtype=np.int32),
        fov_cell_offsets=np.asarray(offsets, dtype=np.int64),
        X=np.concatenate(values),
        coords=np.concatenate(positions),
        **{k: np.asarray([p[k] for p in patients], dtype=dt) for k, dt in fields.items()},
    )


def load_demo_cohort(path):
    with np.load(path, allow_pickle=False) as data:
        name = data["cohort"].item()
        markers = data["markers"].tolist()
        fields = {k: data[k] for k in _METADATA[name]}
        patients = [
            {"pid": pid, "fovs": [], **{k: v[i].item() for k, v in fields.items()}}
            for i, pid in enumerate(data["patient_ids"].tolist())
        ]
        x, xy = data["X"], data["coords"]
        offsets, owners, ids = data["fov_cell_offsets"], data["fov_patient_idx"], data["fov_ids"]
        if (
            offsets.shape != (len(ids) + 1,)
            or offsets[0] != 0
            or offsets[-1] != len(x)
            or np.any(np.diff(offsets) < 0)
            or owners.shape != ids.shape
            or np.any((owners < 0) | (owners >= len(patients)))
            or x.shape != (len(x), len(markers))
            or xy.shape != (len(x), 2)
        ):
            raise ValueError("Inconsistent FOV dimensions or offsets")
        for i, (owner, fid) in enumerate(zip(owners, ids.tolist())):
            cells = slice(offsets[i], offsets[i + 1])
            patients[owner]["fovs"].append((x[cells], xy[cells], fid))
    return {"cohort": name, "markers": markers, "patients": patients}
