import os
import subprocess
from pathlib import Path
from typing import List, Set

import pandas as pd
from tqdm import tqdm

BEST = "../02_uniprot/uniprot_best_pdb.csv"
POCKETS_PDBe = "../03_pockets_pdbe/pdb_pockets.csv"
NO_BINDING_LIST = "../03_pockets_pdbe/no_binding_pdbs.txt"

P2RANK_BIN = os.environ.get("P2RANK_BIN", "prank")
THREADS = 8

STRUCT_DIR = Path("structures")
P2RANK_OUT = Path("p2rank_out")
DATASET_DS = Path("p2rank_dataset.ds")


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def read_no_binding_list(path: str) -> Set[str]:
    if not os.path.exists(path):
        return set()
    s = set()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            pdb = line.split()[0].strip().lower()
            s.add(pdb)
    return s


def download_cif_gz(pdb: str, out_path: Path) -> bool:
    import urllib.request
    url = "https://files.rcsb.org/download/{}.cif.gz".format(pdb.upper())
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            out_path.write_bytes(r.read())
        return True
    except Exception as e:
        log("[WARN] download failed {}: {}".format(pdb, e))
        return False


def build_dataset_file(struct_files: List[Path], ds_path: Path) -> None:
    with open(ds_path, "w", encoding="utf-8") as f:
        for p in struct_files:
            f.write(str(p.resolve()) + "\n")


def run_p2rank(ds_path: Path, out_dir: Path) -> None:
    cmd = [
        P2RANK_BIN, "predict",
        "-visualizations", "0",
        "-threads", str(THREADS),
        "-o", str(out_dir.resolve()),
        str(ds_path.resolve()),
    ]
    log("[RUN] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    ensure_dir(STRUCT_DIR)
    ensure_dir(P2RANK_OUT)

    best = pd.read_csv(BEST)
    best["best_pdb"] = best["best_pdb"].astype(str).str.lower().str.strip()

    no_binding = read_no_binding_list(NO_BINDING_LIST)

    pdbe_has = set()
    if os.path.exists(POCKETS_PDBe):
        pdbe = pd.read_csv(POCKETS_PDBe)
        if "pdb" in pdbe.columns:
            pdbe_has = set(pdbe["pdb"].astype(str).str.lower().str.strip().unique())

    best_pdbs = set(best["best_pdb"].unique())

    if no_binding:
        target_pdbs = sorted(best_pdbs.intersection(no_binding))
        log("[INFO] Using NO_BINDING list, target_pdbs={}".format(len(target_pdbs)))
    else:
        target_pdbs = sorted(best_pdbs - pdbe_has)
        log("[INFO] Using (best_pdb - PDBe_pockets), target_pdbs={}".format(len(target_pdbs)))

    if not target_pdbs:
        log("[INFO] Nothing to do.")
        return

    struct_files = []
    log("[STEP] Downloading mmCIF (.cif.gz) files if missing ...")
    for pdb in tqdm(target_pdbs, desc="download_structures"):
        out = STRUCT_DIR / "{}.cif.gz".format(pdb)
        if (not out.exists()) or out.stat().st_size < 10000:
            ok = download_cif_gz(pdb, out)
            if not ok:
                continue
        struct_files.append(out)

    if not struct_files:
        log("[ERROR] No structure files available.")
        return

    build_dataset_file(struct_files, DATASET_DS)
    log("[STEP] Running P2Rank on {} structures ...".format(len(struct_files)))
    run_p2rank(DATASET_DS, P2RANK_OUT)
    log("[OK] P2Rank finished. Output dir: {}".format(P2RANK_OUT.resolve()))


if __name__ == "__main__":
    main()
