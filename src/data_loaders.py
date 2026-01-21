import os, json, argparse
from torch.utils.data import DataLoader, Subset

from utils_config import load_toml
from dataset_protac import ProtacDataset, protac_collate

def build_loaders(cfg: dict):
    proc_dir = cfg["paths"]["processed_dir"]
    # processed table
    fmt = cfg.get("prepare", {}).get("save_format", "parquet").lower()
    table_path = os.path.join(proc_dir, f"protac_table.{ 'parquet' if fmt=='parquet' else 'csv'}")

    # splits
    split_path = os.path.join(proc_dir, "splits.json")
    with open(split_path, "r", encoding="utf-8") as f:
        sp = json.load(f)

    ds = ProtacDataset(table_path, cfg)

    tr = Subset(ds, sp["train"])
    te = Subset(ds, sp["test"])
    va = te

    dl_cfg = cfg.get("dataloader", {})
    batch_size = int(dl_cfg.get("batch_size", 4))
    num_workers = int(dl_cfg.get("num_workers", 0))
    pin_memory = bool(dl_cfg.get("pin_memory", True))
    persistent_workers = bool(dl_cfg.get("persistent_workers", False))
    prefetch_factor = int(dl_cfg.get("prefetch_factor", 2))
    drop_last = bool(dl_cfg.get("drop_last", False))

    def _make(subset, shuffle: bool):
        kw = dict(
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=protac_collate,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )
        if num_workers > 0:
            kw["persistent_workers"] = persistent_workers
            kw["prefetch_factor"] = prefetch_factor
        return DataLoader(subset, **kw)

    train_loader = _make(tr, shuffle=True)
    val_loader = _make(va, shuffle=False)
    test_loader = _make(te, shuffle=False)

    return ds, train_loader, val_loader, test_loader

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="../configs/args.toml")
    ap.add_argument("--profile", type=str, default="windows")
    args = ap.parse_args()

    profile = None if args.profile in ("", "none", "default") else args.profile
    cfg = load_toml(args.config, profile=profile)

    ds, tr, va, te = build_loaders(cfg)

    b = next(iter(tr))
    print(f"[profile] {cfg.get('active_profile')}")
    print(f"[dataset] n={len(ds)} | train={len(tr.dataset)} val={len(va.dataset)} test={len(te.dataset)}")
    print("H_P", b["H_P"].shape, "H_E", b["H_E"].shape, "props", b["props"].shape, "y", b["y"].shape)
    print("conformers B", len(b["conformers"]), "K0", len(b["conformers"][0]))

if __name__ == "__main__":
    main()

# python src/data_loaders.py --config configs/args.toml
