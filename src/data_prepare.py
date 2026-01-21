import os, json, argparse

import numpy as np
import pandas as pd

from utils_config import load_toml

REQUIRED_COLS = ["Smiles", "Uniprot", "E3 ligase Uniprot"]


def set_seed(seed: int):
    import random, numpy as np, torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_py(obj):
    if isinstance(obj, (list, tuple)):
        return [to_py(x) for x in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def split_indices(df: pd.DataFrame, split_cfg: dict):
    scheme = str(split_cfg.get("scheme", "train_test")).lower()
    mode = str(split_cfg.get("mode", "random")).lower()
    n = len(df)

    tr = float(split_cfg.get("train_ratio", 0.8))
    te = float(split_cfg.get("test_ratio", 0.2))
    if abs((tr + te) - 1.0) > 1e-6:
        # Keep it simple for public code
        raise ValueError("train_ratio + test_ratio must be 1.0 in train/test-only setting.")

    seed = int(split_cfg.get("seed", 2025))
    shuffle = bool(split_cfg.get("shuffle", True))

    idx = np.arange(n)

    # ---------- strict two-stage cold split (POI disjoint + unseen PROTAC in test) ----------
    if scheme in ("cold_both_entity",):
        poi_col = str(split_cfg.get("poi_col", "Uniprot"))
        protac_col = str(split_cfg.get("protac_col", "Smiles"))

        if poi_col not in df.columns:
            raise ValueError(f"scheme=cold_both_entity requires poi_col='{poi_col}' in table.")
        if protac_col not in df.columns:
            raise ValueError(f"scheme=cold_both_entity requires protac_col='{protac_col}' in table.")

        te_ratio = float(split_cfg.get("test_ratio", te))
        if not (0.0 < te_ratio < 1.0):
            raise ValueError("In scheme=cold_both_entity, test_ratio must be in (0,1).")

        n_test_target = int(n * te_ratio)

        poi_holdout_ratio = float(split_cfg.get("poi_holdout_ratio", te_ratio))
        min_test = int(split_cfg.get("min_test", 50))
        max_tries = int(split_cfg.get("max_tries", 300))
        top_pool_ratio = float(split_cfg.get("top_pool_ratio", 0.8))

        rng = np.random.RandomState(seed)

        poi_all = df[poi_col].astype(str).values
        protac_all = df[protac_col].astype(str).values

        uniq_pois = np.unique(poi_all)
        if len(uniq_pois) < 2:
            raise ValueError("Not enough unique POI entities for POI-cold split.")

        poi2rows = {}
        for i, u in enumerate(poi_all):
            poi2rows.setdefault(u, []).append(i)

        # Prefer frequent POIs to avoid tiny test after filtering
        pois_sorted = sorted(uniq_pois.tolist(), key=lambda x: len(poi2rows[x]), reverse=True)
        poi_pool = pois_sorted[: max(2, int(len(pois_sorted) * top_pool_ratio))]

        n_hold_poi = max(1, int(len(uniq_pois) * poi_holdout_ratio))
        n_hold_poi = min(n_hold_poi, len(poi_pool))

        best = None

        for _ in range(max_tries):
            held_pois = set(rng.choice(poi_pool, size=n_hold_poi, replace=False).tolist())

            te_idx_all = [i for i in idx if poi_all[i] in held_pois]
            tr_idx_all = [i for i in idx if poi_all[i] not in held_pois]

            if len(te_idx_all) < min_test:
                continue
            if len(tr_idx_all) < int(n * (1.0 - te_ratio) * 0.6):
                continue

            if shuffle:
                rng.shuffle(te_idx_all)
                rng.shuffle(tr_idx_all)

            # Stage-2: remove test rows whose PROTAC appears in train
            train_protacs = set(protac_all[i] for i in tr_idx_all)
            te_idx_clean = [i for i in te_idx_all if protac_all[i] not in train_protacs]

            if len(te_idx_clean) < min_test:
                continue

            te_idx_sel = te_idx_clean[:n_test_target] if len(te_idx_clean) >= n_test_target else te_idx_clean
            tr_idx_sel = tr_idx_all

            removed = len(te_idx_all) - len(te_idx_clean)
            score = (
                abs(len(te_idx_sel) - n_test_target)
                + 0.0005 * removed
                - 0.0001 * len(tr_idx_sel)
            )

            if (best is None) or (score < best[0]):
                best = (
                    score,
                    tr_idx_sel,
                    te_idx_sel,
                    held_pois,
                    {
                        "te_before_clean": len(te_idx_all),
                        "te_after_clean": len(te_idx_clean),
                        "removed": removed,
                        "n_hold_poi": len(held_pois),
                    }
                )

        if best is None:
            raise ValueError(
                f"cold_both_entity failed: cannot reach min_test={min_test}. "
                f"Try increasing poi_holdout_ratio, reducing min_test, or increasing max_tries."
            )

        _, tr_idx, te_idx, _, stats = best

        if shuffle:
            rng.shuffle(tr_idx)
            rng.shuffle(te_idx)

        print("[two-stage cold split]")
        print(f"  heldout_pois: {stats['n_hold_poi']}")
        print(f"  test before clean: {stats['te_before_clean']}")
        print(f"  test after  clean: {stats['te_after_clean']} (removed {stats['removed']})")
        print(f"  final train/test: {len(tr_idx)} {len(te_idx)}")

        return tr_idx, te_idx

    # ---------- group split (Compound ID level) ----------
    if scheme == "train_test_group":
        group_col = str(split_cfg.get("group_col", "Compound ID"))
        if group_col not in df.columns:
            raise ValueError(f"scheme=train_test_group requires group_col='{group_col}' in table.")

        groups = df[group_col].astype(str).values
        group_to_rows = {}
        for i, g in enumerate(groups):
            group_to_rows.setdefault(g, []).append(i)

        uniq_groups = np.array(list(group_to_rows.keys()), dtype=object)

        if mode == "stratified":
            if "label" not in df.columns:
                raise ValueError("Stratified split requires column 'label' in processed table.")

            y = df["label"].astype(int).values
            group_y = []
            for g in uniq_groups:
                rows = group_to_rows[g]
                ys = y[rows]
                group_y.append(1 if (ys.mean() >= 0.5) else 0)
            group_y = np.array(group_y, dtype=int)

            from sklearn.model_selection import StratifiedShuffleSplit
            sss = StratifiedShuffleSplit(n_splits=1, test_size=te, random_state=seed)
            tr_g_idx, te_g_idx = next(sss.split(uniq_groups, group_y))

            train_groups = set(uniq_groups[tr_g_idx].tolist())
            test_groups = set(uniq_groups[te_g_idx].tolist())
        else:
            rng = np.random.RandomState(seed)
            perm = np.arange(len(uniq_groups))
            if shuffle:
                rng.shuffle(perm)
            n_tr_g = int(len(uniq_groups) * tr)
            tr_g = uniq_groups[perm[:n_tr_g]]
            te_g = uniq_groups[perm[n_tr_g:]]
            train_groups = set(tr_g.tolist())
            test_groups = set(te_g.tolist())

        tr_idx, te_idx = [], []
        for g in train_groups:
            tr_idx.extend(group_to_rows[g])
        for g in test_groups:
            te_idx.extend(group_to_rows[g])

        if shuffle:
            rng = np.random.RandomState(seed)
            rng.shuffle(tr_idx)
            rng.shuffle(te_idx)

        return tr_idx, te_idx

    # ---------- train/test ----------
    if scheme in ("train_test"):
        if mode == "stratified":
            if "label" not in df.columns:
                raise ValueError("Stratified split requires column 'label' in processed table.")
            y = df["label"].astype(int).values
            from sklearn.model_selection import StratifiedShuffleSplit

            sss = StratifiedShuffleSplit(n_splits=1, test_size=te, random_state=seed)
            train_idx, test_idx = next(sss.split(idx, y))
            return train_idx.tolist(), test_idx.tolist()

        idx_list = idx.tolist()
        if shuffle:
            import random
            random.Random(seed).shuffle(idx_list)

        n_tr = int(n * tr)
        tr_idx = idx_list[:n_tr]
        te_idx = idx_list[n_tr:]
        return tr_idx, te_idx

    raise ValueError(f"Unknown scheme='{scheme}'.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="../configs/args.toml")
    ap.add_argument("--profile", type=str, default="windows")
    args = ap.parse_args()

    profile = None if args.profile in ("", "none", "default") else args.profile
    cfg = load_toml(args.config, profile=profile)

    seed = int(cfg["project"].get("seed", 2025))
    set_seed(seed)

    paths = cfg["paths"]
    proc_dir = paths["processed_dir"]
    os.makedirs(proc_dir, exist_ok=True)

    df = pd.read_csv(paths["protac_csv"], low_memory=False)
    df = df.dropna(subset=REQUIRED_COLS).reset_index(drop=True)

    fmt = cfg.get("prepare", {}).get("save_format", "parquet").lower()
    out_table = os.path.join(proc_dir, f"protac_table.{ 'parquet' if fmt=='parquet' else 'csv'}")

    if fmt == "parquet":
        df.to_parquet(out_table, index=False)
    else:
        df.to_csv(out_table, index=False, encoding="utf-8-sig")

    split_cfg = cfg.get("split", {})
    tr_idx, te_idx = split_indices(df, split_cfg)

    split_path = os.path.join(proc_dir, "splits.json")
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "train": to_py(tr_idx),
                "test": to_py(te_idx),
                "n_total": len(df),
                "profile": cfg.get("active_profile"),
                "scheme": str(split_cfg.get("scheme", "train_test")),
                "mode": str(split_cfg.get("mode", "random")),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[profile] {cfg.get('active_profile')}")
    print(f"[OK] processed table -> {out_table} | rows={len(df)}")
    print(f"[OK] splits -> {split_path} | train={len(tr_idx)} test={len(te_idx)}")


if __name__ == "__main__":
    main()

# python data_prepare.py --config configs/args.toml
