#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
from pathlib import Path
from collections import Counter, defaultdict
import gzip
import shutil
import pandas as pd
from tqdm import tqdm

FINAL_MASK = "../07_mask/final_uniprot_pocket_mask.csv"
FINAL_RES  = "../06_merge/final_pocket_residues.csv"
STRUCT_DIR = Path("structures")

OUT_PLUS = "final_uniprot_pocket_mask_plus.csv"
OUT_LOG  = "pocket_feature_build.log"

# -------- residue_number:  147 / 147A ----------
RESNUM_RE = re.compile(r"^\s*(\d+)\s*([A-Za-z]?)\s*$")

AA3_TO_1 = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C",
    "GLU":"E","GLN":"Q","GLY":"G","HIS":"H","ILE":"I",
    "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P",
    "SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
    "MSE":"M",  # Selenomethionine -> treat as Met
}
AA20 = list("ARNDCQEGHILKMFPSTWYV")

HYDROPHOBIC = set(list("AVILMFWYCP"))
POLAR       = set(list("STNQYCG"))
POSITIVE    = set(list("KRH"))
NEGATIVE    = set(list("DE"))


def parse_resnum(residue_number: str):
    s = str(residue_number).strip()
    m = RESNUM_RE.match(s)
    if not m:
        return None, ""
    return int(m.group(1)), (m.group(2) or "")


def mask_to_runs(mask01: str):
    runs = []
    if not isinstance(mask01, str) or not mask01:
        return runs
    in_run = False
    s = 0
    for i, ch in enumerate(mask01):
        if ch == "1" and not in_run:
            in_run = True
            s = i
        elif ch != "1" and in_run:
            runs.append((s, i - 1))
            in_run = False
    if in_run:
        runs.append((s, len(mask01) - 1))
    return runs


def mask_region_stats(mask01: str):
    L = len(mask01) if isinstance(mask01, str) else 0
    if L == 0:
        return 0, 0, 0, 0.0, 0.0, 0.0

    b1 = L // 3
    b2 = 2 * L // 3

    n = m = c = 0
    for i, ch in enumerate(mask01):
        if ch != "1":
            continue
        if i < b1:
            n += 1
        elif i < b2:
            m += 1
        else:
            c += 1

    total = n + m + c
    if total == 0:
        return 0, 0, 0, 0.0, 0.0, 0.0
    return n, m, c, n / total, m / total, c / total


def pocket_center_region(mask01: str):
    if not isinstance(mask01, str) or "1" not in mask01:
        return "NONE"
    idx = [i for i, ch in enumerate(mask01) if ch == "1"]
    L = len(mask01)
    mean_i = sum(idx) / len(idx)
    if mean_i < L / 3:
        return "N"
    elif mean_i < 2 * L / 3:
        return "M"
    else:
        return "C"


def ensure_biopython():
    try:
        from Bio.PDB import MMCIFParser  # noqa
        return True
    except Exception:
        return False



def ensure_plain_cif(cif_gz_path: Path, plain_cif_path: Path, logs):

    if plain_cif_path.exists() and plain_cif_path.stat().st_size > 10000:
        return plain_cif_path

    try:
        plain_cif_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(cif_gz_path, "rt", encoding="utf-8", errors="ignore") as fin, \
                open(plain_cif_path, "w", encoding="utf-8") as fout:
            shutil.copyfileobj(fin, fout)
        return plain_cif_path
    except Exception as e:
        logs.append(f"[WARN] {cif_gz_path.name}: gunzip failed: {e}")
        return None


def build_resname_map_from_cached_cif(pdb: str, struct_dir: Path, logs):

    from Bio.PDB import MMCIFParser

    pdb = pdb.lower().strip()
    cif_path = struct_dir / f"{pdb}.cif"
    cif_gz_path = struct_dir / f"{pdb}.cif.gz"

    if cif_path.exists() and cif_path.stat().st_size > 10000:
        use_path = cif_path
    elif cif_gz_path.exists() and cif_gz_path.stat().st_size > 10000:
        use_path = ensure_plain_cif(cif_gz_path, cif_path, logs)
        if use_path is None:
            return None
    else:
        logs.append(f"[WARN] {pdb}: missing cached structure {cif_path} / {cif_gz_path}")
        return None

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("X", str(use_path))

    mp = {}
    for model in structure:
        for chain in model:
            chain_id = str(chain.id).strip()
            for res in chain:
                hetflag, resseq, icode = res.id
                if hetflag != " ":
                    continue
                resname3 = str(res.get_resname()).upper().strip()
                mp[(chain_id, int(resseq), str(icode).strip())] = resname3
        break
    return mp


def aa_profile_stats(aa_list):
    cnt = Counter(aa_list)
    total = sum(cnt.values())
    row = {}
    for a in AA20:
        row[f"aa_{a}_cnt"] = int(cnt.get(a, 0))
    row["aa_total_cnt"] = int(total)

    if total == 0:
        row["hydrophobic_frac"] = 0.0
        row["polar_frac"] = 0.0
        row["pos_frac"] = 0.0
        row["neg_frac"] = 0.0
        return row

    hyd = sum(cnt.get(a, 0) for a in HYDROPHOBIC)
    pol = sum(cnt.get(a, 0) for a in POLAR)
    pos = sum(cnt.get(a, 0) for a in POSITIVE)
    neg = sum(cnt.get(a, 0) for a in NEGATIVE)

    row["hydrophobic_frac"] = hyd / total
    row["polar_frac"] = pol / total
    row["pos_frac"] = pos / total
    row["neg_frac"] = neg / total
    return row


def pocket_aa_from_structure(
    pdb: str,
    chain: str,
    residue_numbers,
    struct_dir: Path,
    logs,
    resname_cache: dict,
):

    pdb = pdb.lower().strip()
    chain = str(chain).strip()

    cif = struct_dir / f"{pdb}.cif"
    cif_gz = struct_dir / f"{pdb}.cif.gz"
    if (not cif.exists() or cif.stat().st_size < 10000) and (not cif_gz.exists() or cif_gz.stat().st_size < 10000):
        logs.append(f"[WARN] {pdb}: missing cached structure {cif} / {cif_gz}")
        return [], len(residue_numbers), "no_struct"

    if pdb not in resname_cache:
        try:
            resname_cache[pdb] = build_resname_map_from_cached_cif(pdb, struct_dir, logs)
        except Exception as e:
            logs.append(f"[WARN] {pdb}: mmCIF parse failed: {e}")
            resname_cache[pdb] = None

    resname_map = resname_cache.get(pdb)
    if not resname_map:
        return [], len(residue_numbers), "parse_fail"

    aa_list = []
    miss = 0
    for rn in residue_numbers:
        resseq, icode = parse_resnum(rn)
        if resseq is None:
            miss += 1
            continue

        resname3 = resname_map.get((chain, resseq, icode))
        if resname3 is None and icode != "":
            # 兼容某些 cif 里 icode 存空
            resname3 = resname_map.get((chain, resseq, ""))
        if resname3 is None:
            miss += 1
            continue

        aa1 = AA3_TO_1.get(resname3)
        if aa1 is None:
            miss += 1
            continue
        aa_list.append(aa1)

    return aa_list, miss, "mmcif_gz"


def main():
    if not ensure_biopython():
        raise RuntimeError("Biopython not found. Please `pip install biopython` in your env.")

    logs = []
    mask_df = pd.read_csv(FINAL_MASK, dtype={"mask": str}, keep_default_na=False)
    res_df  = pd.read_csv(FINAL_RES)

    for c in ["pdb", "site_id", "chain"]:
        if c in mask_df.columns:
            if c == "pdb":
                mask_df[c] = mask_df[c].astype(str).str.lower().str.strip()
            else:
                mask_df[c] = mask_df[c].astype(str).str.strip()

        if c in res_df.columns:
            if c == "pdb":
                res_df[c] = res_df[c].astype(str).str.lower().str.strip()
            else:
                res_df[c] = res_df[c].astype(str).str.strip()

    if "residue_number" in res_df.columns:
        res_df["residue_number"] = res_df["residue_number"].astype(str).str.strip()

    # --- (pdb,site_id,chain) -> residue_number list ---
    grp = defaultdict(list)
    for r in res_df.itertuples(index=False):
        grp[(r.pdb, r.site_id, r.chain)].append(r.residue_number)

    out_rows = []
    logs.append("[INFO] rows={} | structures={}".format(len(mask_df), STRUCT_DIR.resolve()))

    # pdb -> resname_map
    resname_cache = {}

    for r in tqdm(mask_df.itertuples(index=False), total=len(mask_df), desc="augment_features"):
        pdb = getattr(r, "pdb", "")
        chain = getattr(r, "chain", "")
        site_id = getattr(r, "site_id", "")

        seq = getattr(r, "sequence", "")
        mask01 = getattr(r, "mask", "")

        pocket_size_raw = getattr(r, "pocket_size", 0)
        try:
            pocket_size = int(pocket_size_raw) if str(pocket_size_raw).strip() != "" else 0
        except:
            pocket_size = 0

        # ----- C features (from mask+sequence) -----
        L = len(seq) if isinstance(seq, str) else 0
        coverage_ratio = (pocket_size / L) if L > 0 else 0.0

        runs = mask_to_runs(mask01)
        n_segments = len(runs)
        longest_segment = max((e - s + 1) for s, e in runs) if runs else 0

        n_cnt, m_cnt, c_cnt, n_frac, m_frac, c_frac = mask_region_stats(mask01)
        center_region = pocket_center_region(mask01)

        # ----- B features (from cached structure) -----
        residue_numbers = grp.get((pdb, site_id, chain), [])
        aa_list, miss_cnt, src = pocket_aa_from_structure(
            pdb, chain, residue_numbers, STRUCT_DIR, logs, resname_cache
        )
        aa_stats = aa_profile_stats(aa_list)

        base = dict(r._asdict())
        base.update({
            "seq_len": L,
            "pocket_coverage_ratio": coverage_ratio,

            "pocket_segments": n_segments,
            "pocket_longest_segment": longest_segment,
            "pocket_center_region": center_region,

            "pocket_N_cnt": n_cnt,
            "pocket_M_cnt": m_cnt,
            "pocket_C_cnt": c_cnt,
            "pocket_N_frac": n_frac,
            "pocket_M_frac": m_frac,
            "pocket_C_frac": c_frac,

            "aa_source": src,
            "aa_miss_cnt": int(miss_cnt),
        })
        base.update(aa_stats)
        out_rows.append(base)

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(OUT_PLUS, index=False, encoding="utf-8-sig")

    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(logs) + "\n")

    print("[OK] saved:", OUT_PLUS)
    print("[OK] log  :", OUT_LOG)


if __name__ == "__main__":
    main()
