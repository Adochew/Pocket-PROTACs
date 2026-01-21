import re
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from tqdm import tqdm

P2RANK_OUT = Path("p2rank_out")

OUT_POCKETS = "p2rank_pockets.csv"
OUT_RESIDUES = "p2rank_pocket_residues.csv"

# A_147 / A:147
RES_RE = re.compile(r"([A-Za-z0-9]+)\s*[_:]\s*([0-9]+[A-Za-z]?)")

PRED_RES_COL_CANDIDATES = ["residue_ids", "residues", "residueIds", "residue_id_list"]


def log(msg: str) -> None:
    print(msg, flush=True)


def find_residue_col(df: pd.DataFrame) -> str:
    for c in PRED_RES_COL_CANDIDATES:
        if c in df.columns:
            return c
    for c in df.columns:
        lc = c.lower()
        if "residue" in lc and ("id" in lc or "ids" in lc):
            return c
    raise KeyError("Cannot find residue list column. Columns={}".format(list(df.columns)))


def parse_residue_ids(s: str) -> List[Tuple[str, str]]:
    if not isinstance(s, str) or not s.strip():
        return []
    return [(ch, rn) for ch, rn in RES_RE.findall(s)]


def main() -> None:
    pred_files = sorted(P2RANK_OUT.glob("*_predictions.csv"))
    if not pred_files:
        raise FileNotFoundError("No *_predictions.csv found in {}".format(P2RANK_OUT.resolve()))

    pockets_rows = []
    residues_rows = []

    log("[STEP] Parsing {} predictions files ...".format(len(pred_files)))

    for pred_path in tqdm(pred_files, desc="parse_predictions"):
        name = pred_path.name
        pdb = name.split(".")[0].lower()  # "1i4o"

        df = pd.read_csv(pred_path, skipinitialspace=True)
        df.columns = [c.strip() for c in df.columns]

        if df.empty:
            log("[WARN] empty predictions: {}".format(pred_path))
            continue

        if "rank" not in df.columns:
            log("[WARN] missing rank column (skip): {}".format(pred_path))
            continue

        try:
            res_col = find_residue_col(df)
        except Exception as e:
            log("[WARN] cannot find residue_ids column (skip): {} ({})".format(pred_path, e))
            continue

        # 可选得分列
        score_col = "score" if "score" in df.columns else None
        prob_col = "probability" if "probability" in df.columns else None

        for _, rr in df.iterrows():
            try:
                rank = int(str(rr["rank"]).strip())
            except Exception:
                log("[WARN] bad rank value in {}: {}".format(pred_path, rr.get("rank")))
                continue

            site_id = "PR{}".format(rank)
            residue_pairs = parse_residue_ids(str(rr[res_col]))
            n_res = len(residue_pairs)

            desc = "P2Rank predicted pocket rank={}".format(rank)
            if score_col is not None:
                desc += " (score={})".format(rr[score_col])
            if prob_col is not None:
                desc += " (prob={})".format(rr[prob_col])

            pockets_rows.append({
                "pdb": pdb,
                "uniprot_list": "",
                "chains_in_best_pdb_csv": "",
                "site_id": site_id,
                "description": desc,
                "n_residues": n_res,
            })

            for ch, rn in residue_pairs:
                residues_rows.append({
                    "pdb": pdb,
                    "site_id": site_id,
                    "chain": ch,
                    "residue_number": rn,
                    "residue_name": "",
                })

    pockets_df = pd.DataFrame(pockets_rows).drop_duplicates()
    residues_df = pd.DataFrame(residues_rows).drop_duplicates()

    pockets_df.to_csv(OUT_POCKETS, index=False, encoding="utf-8-sig")
    residues_df.to_csv(OUT_RESIDUES, index=False, encoding="utf-8-sig")

    log("[OK] Saved:")
    log("  - {} (rows={})".format(OUT_POCKETS, len(pockets_df)))
    log("  - {} (rows={})".format(OUT_RESIDUES, len(residues_df)))


if __name__ == "__main__":
    main()
