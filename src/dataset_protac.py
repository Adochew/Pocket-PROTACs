import os, json, math, hashlib
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional, Dict, Any

from rdkit_conformer import smiles_to_conformers_graph

def _hash_str(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:12]

def pad_2d(seqs, pad_value=0.0):
    B = len(seqs)
    D = seqs[0].shape[-1]
    Lmax = max(x.shape[0] for x in seqs)
    out = seqs[0].new_full((B, Lmax, D), float(pad_value))
    msk = torch.zeros((B, Lmax), dtype=torch.bool)
    for i, x in enumerate(seqs):
        L = x.shape[0]
        out[i, :L] = x
        msk[i, :L] = True
    return out, msk

def pad_1d_bool(seqs, pad_value=False):
    B = len(seqs)
    Lmax = max(x.shape[0] for x in seqs)
    out = torch.full((B, Lmax), bool(pad_value), dtype=torch.bool)
    for i, x in enumerate(seqs):
        L = x.shape[0]
        out[i, :L] = x
    return out

def mask_str_to_bool(mask_str: str):
    arr = np.frombuffer(mask_str.encode("ascii"), dtype=np.uint8) - ord("0")
    arr = arr.astype(np.bool_)
    return torch.from_numpy(arr)

def build_pocket_mask_for_embedding(obj: Dict[str, Any], fallback_mask_str: Optional[str] = None):
    H = obj["residue_embedding"]
    L = int(H.shape[0])

    # Current CSV masks take precedence over cached ESM pocket indices.
    if fallback_mask_str:
        m = mask_str_to_bool(fallback_mask_str)
        if m.shape[0] >= L:
            return m[:L]
        out = torch.zeros((L,), dtype=torch.bool)
        out[: m.shape[0]] = m
        return out

    if "pocket_indices" in obj and obj["pocket_indices"] is not None:
        idx = obj["pocket_indices"].detach().cpu().long()
        m = torch.zeros((L,), dtype=torch.bool)
        idx = idx[(idx >= 0) & (idx < L)]
        m[idx] = True
        return m

    return torch.zeros((L,), dtype=torch.bool)

class ProtacDataset(Dataset):
    def __init__(self, processed_table_path: str, cfg: dict):
        if processed_table_path.endswith(".parquet"):
            self.df = pd.read_parquet(processed_table_path)
        else:
            self.df = pd.read_csv(processed_table_path, low_memory=False)

        self.cfg = cfg
        self.paths = cfg["paths"]
        self.task = cfg["project"].get("task", "label")
        self.prop_cols = cfg.get("features", {}).get("prop_cols", [])
        self.mol_cfg = cfg.get("molecule", {})
        self.K = int(self.mol_cfg.get("K", 5))

        # pocket map
        pocket_df = pd.read_csv(self.paths["pocket_csv"], low_memory=False, dtype={"mask": str}, keep_default_na=False)
        pocket_df = pocket_df.drop_duplicates(subset=["uniprot"], keep="first")
        self.pocket_map = pocket_df.set_index("uniprot").to_dict(orient="index")

        # esm index
        with open(self.paths["esm_index_json"], "r", encoding="utf-8") as f:
            self.esm_index = json.load(f)

        # conformer cache
        self.cache_dir = self.paths.get("cache_conformers_dir", None)
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

    def __len__(self):
        return len(self.df)

    def _load_esm_obj(self, uniprot: str):
        paths = self.esm_index.get(uniprot, [])
        if len(paths) == 0:
            raise FileNotFoundError(f"no ESM embedding for uniprot={uniprot}")
        pt_path = paths[0]
        obj = torch.load(pt_path, map_location="cpu", weights_only=False)
        return obj

    def _get_label(self, row):
        if self.task == "label":
            v = row.get("label", False)
            if isinstance(v, str):
                v = v.strip().lower() in ("true", "1", "yes")
            return torch.tensor(float(v), dtype=torch.float32)

        if self.task == "dc50":
            v = row.get("DC50 (nM)", np.nan)
            v = float(v) if pd.notna(v) else np.nan
            v = math.log10(v + 1.0) if np.isfinite(v) else 0.0
            return torch.tensor(v, dtype=torch.float32)

        if self.task == "dmax":
            v = row.get("Dmax (%)", 0.0)
            v = float(v) if pd.notna(v) else 0.0
            return torch.tensor(v / 100.0, dtype=torch.float32)

        raise ValueError(f"unknown task={self.task}")

    def _get_props(self, row):
        props = []
        for c in self.prop_cols:
            v = row.get(c, 0.0)
            v = float(v) if pd.notna(v) else 0.0
            props.append(v)
        return torch.tensor(props, dtype=torch.float32)

    def _load_or_build_conformers(self, smiles: str, seed: int):
        if self.cache_dir:
            key = _hash_str(smiles + f"_K{self.K}")
            fp = os.path.join(self.cache_dir, f"{key}.pt")
            if os.path.exists(fp):
                confs = torch.load(fp, map_location="cpu", weights_only=False)
                if confs and len(confs) > 0:
                    return confs

        confs = smiles_to_conformers_graph(smiles, self.mol_cfg, seed=seed)
        if self.cache_dir:
            torch.save(confs, fp)
        return confs

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        target_uniprot = str(row["Uniprot"]).strip()
        e3_uniprot = str(row["E3 ligase Uniprot"]).strip()

        objP = self._load_esm_obj(target_uniprot)
        objE = self._load_esm_obj(e3_uniprot)

        H_P = objP["residue_embedding"].float()
        z_P = objP["protein_embedding"].float()
        H_E = objE["residue_embedding"].float()
        z_E = objE["protein_embedding"].float()

        maskP_str = self.pocket_map.get(target_uniprot, {}).get("mask", None)
        maskE_str = self.pocket_map.get(e3_uniprot, {}).get("mask", None)
        pocket_mask_P = build_pocket_mask_for_embedding(objP, maskP_str)
        pocket_mask_E = build_pocket_mask_for_embedding(objE, maskE_str)

        smiles = str(row["Smiles"]).strip()
        confs = self._load_or_build_conformers(
            smiles, seed=int(self.mol_cfg.get("seed_base", 2025)) + int(idx)
        )

        props = self._get_props(row)
        y = self._get_label(row)

        return {
            "H_P": H_P, "z_P": z_P, "pocket_mask_P": pocket_mask_P,
            "H_E": H_E, "z_E": z_E, "pocket_mask_E": pocket_mask_E,
            "conformers": confs, "props": props, "y": y,
            "meta": {
                "idx": int(idx),
                "compound_id": row.get("Compound ID", None),
                "target_uniprot": target_uniprot,
                "e3_uniprot": e3_uniprot,
                "smiles": smiles,
            }
        }

def protac_collate(batch):
    H_P, H_P_mask = pad_2d([b["H_P"] for b in batch], 0.0)
    H_E, H_E_mask = pad_2d([b["H_E"] for b in batch], 0.0)

    pocket_mask_P = pad_1d_bool([b["pocket_mask_P"] for b in batch], False)
    pocket_mask_E = pad_1d_bool([b["pocket_mask_E"] for b in batch], False)

    z_P = torch.stack([b["z_P"] for b in batch], 0)
    z_E = torch.stack([b["z_E"] for b in batch], 0)

    props = torch.stack([b["props"] for b in batch], 0)
    y = torch.stack([b["y"] for b in batch], 0).view(-1, 1)

    conformers = [b["conformers"] for b in batch]
    meta = [b["meta"] for b in batch]

    return {
        "H_P": H_P, "H_P_mask": H_P_mask, "pocket_mask_P": pocket_mask_P, "z_P": z_P,
        "H_E": H_E, "H_E_mask": H_E_mask, "pocket_mask_E": pocket_mask_E, "z_E": z_E,
        "conformers": conformers,
        "props": props,
        "y": y,
        "meta": meta,
    }
