# src/infer_cases_v2_standalone.py
import os
import json
import hashlib
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import pandas as pd
import torch

from model_protac import ProtacFullModel
from rdkit_conformer import smiles_to_conformers_graph


# =========================================================
CKPT_PATH = r"../runs/group_run/best.pt"

CASE_INPUT_DIR = r"../data_case/input"  # 里面包含 residue_embeddings/ case_with_props.csv pocket_mask.csv
RESIDUE_EMB_DIR = os.path.join(CASE_INPUT_DIR, "residue_embeddings")
CASE_CSV_PATH = os.path.join(CASE_INPUT_DIR, "case_with_props.csv")
POCKET_MASK_CSV = os.path.join(CASE_INPUT_DIR, "pocket_mask.csv")

OUT_DIR = r"../data_case/output"

# conformer
MOL_CFG = {
    "K": 5,
    "seed_base": 2025,
    "max_attempts": 50,
    "uff_max_iters": 200,
    "add_hs": True,
}

THRESHOLD: Optional[float] = None
FORCE_PROPS_DIM: Optional[int] = 9

PROP_COLS = [
    "Molecular Weight", "Exact Mass", "XLogP3", "Heavy Atom Count", "Ring Count",
    "Hydrogen Bond Acceptor Count", "Hydrogen Bond Donor Count",
    "Rotatable Bond Count", "Topological Polar Surface Area"
]


# =========================================================
# utils
# =========================================================
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def save_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def append_jsonl(path: str, rec: Dict[str, Any]):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def _hash_str(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:12]

def safe_case_id(compound_id: str, target_u: str, e3_u: str) -> str:
    # 文件夹名别太长，避免 Windows 路径炸掉
    base = f"{compound_id}_{target_u}_{e3_u}"
    h = _hash_str(base)
    return f"{compound_id}_{target_u}_{e3_u}_{h}"

def mask_str_to_bool(mask_str: str) -> torch.Tensor:
    arr = np.frombuffer(mask_str.encode("ascii"), dtype=np.uint8) - ord("0")
    arr = arr.astype(np.bool_)
    return torch.from_numpy(arr)

def build_pocket_mask(L: int, mask_str: Optional[str]) -> torch.Tensor:
    if not mask_str:
        return torch.zeros((L,), dtype=torch.bool)
    m0 = mask_str_to_bool(str(mask_str))
    if m0.numel() >= L:
        return m0[:L].bool()
    out = torch.zeros((L,), dtype=torch.bool)
    out[: m0.numel()] = m0.bool()
    return out

def pad_2d(xs: List[torch.Tensor], pad_value: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
    B = len(xs)
    D = int(xs[0].shape[-1])
    Lmax = max(int(x.shape[0]) for x in xs)
    out = xs[0].new_full((B, Lmax, D), float(pad_value))
    msk = torch.zeros((B, Lmax), dtype=torch.bool)
    for i, x in enumerate(xs):
        L = int(x.shape[0])
        out[i, :L] = x
        msk[i, :L] = True
    return out, msk

def pad_1d_bool(xs: List[torch.Tensor], pad_value: bool = False) -> torch.Tensor:
    B = len(xs)
    Lmax = max(int(x.shape[0]) for x in xs)
    out = torch.full((B, Lmax), bool(pad_value), dtype=torch.bool)
    for i, x in enumerate(xs):
        L = int(x.shape[0])
        out[i, :L] = x.bool()
    return out


# =========================================================
# Hook collector
# =========================================================
class HookCollector:
    def __init__(self):
        self.cache: Dict[str, Any] = {}
        self.handles = []

    def add(self, name: str, module: torch.nn.Module):
        def _hook(_m, _inp, out):
            if torch.is_tensor(out):
                self.cache[name] = out.detach().float().cpu()
            elif isinstance(out, (tuple, list)):
                pack = []
                for t in out:
                    if torch.is_tensor(t):
                        pack.append(t.detach().float().cpu())
                    else:
                        pack.append(t)
                self.cache[name] = pack
            else:
                self.cache[name] = out
        self.handles.append(module.register_forward_hook(_hook))

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# =========================================================
# Build indices from your input folder
# =========================================================
def build_uniprot_to_pt_index(residue_dir: str) -> Dict[str, List[str]]:
    mp: Dict[str, List[str]] = {}
    for fn in os.listdir(residue_dir):
        if not fn.endswith(".pt"):
            continue
        uniprot = fn.split("_", 1)[0].strip()
        mp.setdefault(uniprot, []).append(os.path.join(residue_dir, fn))
    return mp

def load_pocket_mask_map(pocket_csv: str) -> Dict[str, str]:
    if not os.path.exists(pocket_csv):
        return {}
    df = pd.read_csv(pocket_csv, low_memory=False)
    out = {}
    if "uniprot" not in df.columns or "mask" not in df.columns:
        return out
    for _, r in df.iterrows():
        u = str(r["uniprot"]).strip()
        m = r.get("mask", None)
        if u and (u not in out) and isinstance(m, str) and m.strip():
            out[u] = m.strip()
    return out

def pick_pt_for_uniprot(u: str, idx: Dict[str, List[str]]) -> str:
    if u not in idx or len(idx[u]) == 0:
        raise FileNotFoundError(f"[case] no residue embedding .pt found for uniprot={u} under {RESIDUE_EMB_DIR}")
    return sorted(idx[u])[0]


# =========================================================
# Case loading (from csv row)
# =========================================================
def load_case_from_row(
    row: pd.Series,
    pt_index: Dict[str, List[str]],
    pocket_map: Dict[str, str],
) -> Dict[str, Any]:
    compound_id = str(row.get("Compound ID", "")).strip()
    target_u = str(row.get("Uniprot", "")).strip()
    e3_u = str(row.get("E3 ligase Uniprot", "")).strip()
    smiles = str(row.get("Smiles", "")).strip()

    if not compound_id or not target_u or not e3_u or not smiles:
        raise ValueError(f"Bad row: require Compound ID/Uniprot/E3 ligase Uniprot/Smiles. Row={row.to_dict()}")

    case_id = safe_case_id(compound_id, target_u, e3_u)

    # load pt objects
    t_pt = pick_pt_for_uniprot(target_u, pt_index)
    e_pt = pick_pt_for_uniprot(e3_u, pt_index)

    objP = torch.load(t_pt, map_location="cpu", weights_only=False)
    objE = torch.load(e_pt, map_location="cpu", weights_only=False)

    # embeddings
    H_P = objP["residue_embedding"].float()     # [Lp,1280]
    z_P = objP["protein_embedding"].float()     # [1280]
    H_E = objE["residue_embedding"].float()
    z_E = objE["protein_embedding"].float()

    # pocket mask
    maskP_str = pocket_map.get(target_u, None)
    maskE_str = pocket_map.get(e3_u, None)

    maskP_src = "pocket_mask.csv" if (maskP_str is not None) else "pt.mask"
    maskE_src = "pocket_mask.csv" if (maskE_str is not None) else "pt.mask"

    if maskP_str is None:
        maskP_str = str(objP.get("mask", "") or "")
    if maskE_str is None:
        maskE_str = str(objE.get("mask", "") or "")

    pocket_mask_P = build_pocket_mask(int(H_P.shape[0]), maskP_str)
    pocket_mask_E = build_pocket_mask(int(H_E.shape[0]), maskE_str)

    # props
    props = []
    for c in PROP_COLS:
        v = row.get(c, 0.0)
        try:
            v = float(v) if pd.notna(v) else 0.0
        except Exception:
            v = 0.0
        props.append(v)
    props = torch.tensor(props, dtype=torch.float32)
    if FORCE_PROPS_DIM is not None and int(props.numel()) != int(FORCE_PROPS_DIM):
        raise ValueError(f"props dim mismatch: got {props.numel()} but FORCE_PROPS_DIM={FORCE_PROPS_DIM}")

    # conformers
    seed = int(MOL_CFG.get("seed_base", 2025)) + int(int(_hash_str(case_id), 16) % 100000)
    conformers = smiles_to_conformers_graph(smiles, MOL_CFG, seed=seed)

    meta = {
        "case_id": case_id,
        "compound_id": compound_id,
        "target_uniprot": target_u,
        "e3_uniprot": e3_u,
        "target_name": str(row.get("Target", "")).strip(),
        "e3_name": str(row.get("E3 ligase", "")).strip(),
        "smiles": smiles,
        "Lp": int(H_P.shape[0]),
        "Le": int(H_E.shape[0]),
        "props_dim": int(props.numel()),
        "K": int(len(conformers)),
        "seed_conformer": int(seed),
        "target_pt_path": os.path.abspath(t_pt),
        "e3_pt_path": os.path.abspath(e_pt),
        "maskP_source": maskP_src,
        "maskE_source": maskE_src,
    }

    return {
        "H_P": H_P, "z_P": z_P, "pocket_mask_P": pocket_mask_P,
        "H_E": H_E, "z_E": z_E, "pocket_mask_E": pocket_mask_E,
        "conformers": conformers,
        "props": props,
        "meta": meta,
        "row_raw": row.to_dict(),
    }

def collate_one(item: Dict[str, Any]) -> Dict[str, Any]:
    # batch size = 1
    H_P, H_P_mask = pad_2d([item["H_P"]], 0.0)  # [1,Lp,1280], [1,Lp]
    H_E, H_E_mask = pad_2d([item["H_E"]], 0.0)

    pocket_mask_P = pad_1d_bool([item["pocket_mask_P"]], False)   # [1,Lp]
    pocket_mask_E = pad_1d_bool([item["pocket_mask_E"]], False)

    z_P = torch.stack([item["z_P"]], 0)  # [1,1280]
    z_E = torch.stack([item["z_E"]], 0)

    props = torch.stack([item["props"]], 0)  # [1,P]
    conformers = [item["conformers"]]        # list[B], each list[K]

    return {
        "H_P": H_P, "H_P_mask": H_P_mask, "pocket_mask_P": pocket_mask_P, "z_P": z_P,
        "H_E": H_E, "H_E_mask": H_E_mask, "pocket_mask_E": pocket_mask_E, "z_E": z_E,
        "conformers": conformers,
        "props": props,
        "meta": [item["meta"]],
    }


# =========================================================
# Inference
# =========================================================
@torch.no_grad()
def infer_one(model: torch.nn.Module, batch: Dict[str, Any], device: torch.device,
              hooks: Optional[HookCollector] = None) -> Dict[str, Any]:
    model.eval()

    for k, v in list(batch.items()):
        if torch.is_tensor(v):
            batch[k] = v.to(device, non_blocking=True)

    y_hat, logits, aux = model(batch)
    prob = torch.sigmoid(logits)

    return {
        "logits": logits.detach().float().cpu(),   # [1,1]
        "prob": prob.detach().float().cpu(),       # [1,1]
        "y_hat": y_hat.detach().float().cpu(),     # [1,1]
        "aux": aux,
        "hook_cache": {} if hooks is None else hooks.cache,
    }


def main():
    # ---- sanity check inputs ----
    for p in [CKPT_PATH, RESIDUE_EMB_DIR, CASE_CSV_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required path: {p}")

    ensure_dir(OUT_DIR)
    ensure_dir(os.path.join(OUT_DIR, "cases"))

    # ---- indices ----
    pt_index = build_uniprot_to_pt_index(RESIDUE_EMB_DIR)
    pocket_map = load_pocket_mask_map(POCKET_MASK_CSV)

    # ---- load case table ----
    df = pd.read_csv(CASE_CSV_PATH, low_memory=False)
    # 检查 props 列
    missing_props = [c for c in PROP_COLS if c not in df.columns]
    if missing_props:
        raise ValueError(f"case_with_props.csv missing prop columns: {missing_props}")

    # ---- load ckpt (cfg inside) ----
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    cfg = ckpt.get("cfg", None)
    if cfg is None:
        raise ValueError("Checkpoint missing cfg. Your training save_checkpoint must include cfg.")

    # ---- device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- init model ----
    model = ProtacFullModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # ---- threshold ----
    thr = THRESHOLD
    if thr is None:
        thr = float(ckpt.get("best_thr", 0.5)) if ckpt.get("best_thr", None) is not None else 0.5

    run_meta = {
        "ckpt_path": os.path.abspath(CKPT_PATH),
        "epoch": int(ckpt.get("epoch", -1)),
        "best_score": float(ckpt.get("best_score", float("nan"))),
        "thr_used": float(thr),
        "case_csv": os.path.abspath(CASE_CSV_PATH),
        "pocket_mask_csv": os.path.abspath(POCKET_MASK_CSV) if os.path.exists(POCKET_MASK_CSV) else None,
        "residue_emb_dir": os.path.abspath(RESIDUE_EMB_DIR),
        "out_dir": os.path.abspath(OUT_DIR),
        "device": str(device),
        "mol_cfg": MOL_CFG,
        "force_props_dim": FORCE_PROPS_DIM,
        "prop_cols": PROP_COLS,
        "n_rows": int(len(df)),
    }
    save_json(os.path.join(OUT_DIR, "run_meta.json"), run_meta)

    summary_csv = os.path.join(OUT_DIR, "summary.csv")
    summary_jsonl = os.path.join(OUT_DIR, "summary.jsonl")

    # header
    with open(summary_csv, "w", encoding="utf-8") as f:
        f.write(
            "case_id,compound_id,target_uniprot,e3_uniprot,target,e3,prob,logit,pred,thr,"
            "r_P,r_E,s_P,s_E,beta,K,Lp,Le,props_dim,target_pt,e3_pt,maskP_src,maskE_src\n"
        )

    # ---- iterate rows ----
    for i in range(len(df)):
        row = df.iloc[i]
        item = load_case_from_row(row, pt_index=pt_index, pocket_map=pocket_map)
        batch = collate_one(item)

        # ---- hooks ----
        hooks = HookCollector()
        hooks.add("props_mlp_out", model.props_mlp)
        hooks.add("zm_proj_out", model.zm_proj)
        hooks.add("t0_mlp_out", model.t0_mlp)
        hooks.add("head_out", model.head)
        if getattr(model, "pool_scorer", None) is not None:
            hooks.add("pool_scorer_out", model.pool_scorer)
        hooks.add("beta_fc_out", model.beta_fc)

        pack = infer_one(model, batch, device=device, hooks=hooks)
        hooks.close()

        logit = float(pack["logits"].view(-1)[0].item())
        prob = float(pack["prob"].view(-1)[0].item())
        pred = int(prob >= thr)

        aux = pack["aux"]
        r_P = float(aux["r_P"].detach().cpu().view(-1)[0].item())
        r_E = float(aux["r_E"].detach().cpu().view(-1)[0].item())
        s_P = float(aux["s_P"].detach().cpu().view(-1)[0].item())
        s_E = float(aux["s_E"].detach().cpu().view(-1)[0].item())
        beta = float(aux["beta"].detach().cpu().view(-1)[0].item())

        case_id = item["meta"]["case_id"]
        out_case_dir = os.path.join(OUT_DIR, "cases", f"case_{case_id}")
        ensure_dir(out_case_dir)

        # ---- save input snapshot ----
        save_json(os.path.join(out_case_dir, "input_snapshot.json"), {
            "row_raw": item["row_raw"],
            "meta": item["meta"],
        })

        # ---- save input tensors ----
        input_tensors = {
            "H_P": item["H_P"],
            "z_P": item["z_P"],
            "pocket_mask_P": item["pocket_mask_P"].bool(),
            "H_E": item["H_E"],
            "z_E": item["z_E"],
            "pocket_mask_E": item["pocket_mask_E"].bool(),
            "props": item["props"],
        }
        torch.save(input_tensors, os.path.join(out_case_dir, "input_tensors.pt"))

        # ---- save conformers used ----
        torch.save(item["conformers"], os.path.join(out_case_dir, "conformers_used.pt"))

        # ---- outputs ----
        torch.save({
            "logits": pack["logits"],
            "prob": pack["prob"],
            "pred": torch.tensor([pred], dtype=torch.long),
            "thr": torch.tensor([thr], dtype=torch.float32),
        }, os.path.join(out_case_dir, "outputs.pt"))

        # ---- save aux ----
        torch.save(aux, os.path.join(out_case_dir, "aux_raw.pt"))

        aux_tensors = {}
        for k, v in aux.items():
            if torch.is_tensor(v):
                aux_tensors[k] = v.detach().float().cpu()
        torch.save(aux_tensors, os.path.join(out_case_dir, "aux_tensors.pt"))

        # ---- intermediates ----
        torch.save(pack["hook_cache"], os.path.join(out_case_dir, "intermediates_hook.pt"))

        # ---- summary ----
        rec = {
            "case_id": case_id,
            "compound_id": item["meta"]["compound_id"],
            "target_uniprot": item["meta"]["target_uniprot"],
            "e3_uniprot": item["meta"]["e3_uniprot"],
            "target": item["meta"]["target_name"],
            "e3": item["meta"]["e3_name"],
            "prob": prob,
            "logit": logit,
            "pred": pred,
            "thr": float(thr),
            "r_P": r_P, "r_E": r_E,
            "s_P": s_P, "s_E": s_E,
            "beta": beta,
            "K": int(item["meta"]["K"]),
            "Lp": int(item["meta"]["Lp"]),
            "Le": int(item["meta"]["Le"]),
            "props_dim": int(item["meta"]["props_dim"]),
            "target_pt": item["meta"]["target_pt_path"],
            "e3_pt": item["meta"]["e3_pt_path"],
            "maskP_src": item["meta"]["maskP_source"],
            "maskE_src": item["meta"]["maskE_source"],
        }
        append_jsonl(summary_jsonl, rec)

        with open(summary_csv, "a", encoding="utf-8") as f:
            f.write(
                f"{rec['case_id']},{rec['compound_id']},{rec['target_uniprot']},{rec['e3_uniprot']},"
                f"{rec['target']},{rec['e3']},"
                f"{rec['prob']:.8f},{rec['logit']:.8f},{rec['pred']},{rec['thr']:.4f},"
                f"{rec['r_P']:.6f},{rec['r_E']:.6f},{rec['s_P']:.6f},{rec['s_E']:.6f},{rec['beta']:.6f},"
                f"{rec['K']},{rec['Lp']},{rec['Le']},{rec['props_dim']},"
                f"\"{rec['target_pt']}\",\"{rec['e3_pt']}\",{rec['maskP_src']},{rec['maskE_src']}\n"
            )

        print(f"[{i+1:03d}/{len(df):03d}] {case_id} prob={prob:.4f} pred={pred} rP={r_P:.3f} rE={r_E:.3f} beta={beta:.3f}")

    print(f"[OK] summary.csv: {summary_csv}")
    print(f"[OK] per-case outputs: {os.path.join(OUT_DIR, 'cases')}")
    print(f"[OK] run_meta.json: {os.path.join(OUT_DIR, 'run_meta.json')}")


if __name__ == "__main__":
    main()
