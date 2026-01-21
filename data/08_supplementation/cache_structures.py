#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import urllib.request
from pathlib import Path

import pandas as pd
from tqdm import tqdm

FINAL_MASK = "../07_mask/final_uniprot_pocket_mask.csv"
OUT_DIR = Path("structures")

RCSB_CIF_GZ = "https://files.rcsb.org/download/{}.cif.gz"

TIMEOUT = 30
RETRY = 3
SLEEP_SEC = 0.2


def download(url: str, out_path: Path) -> bool:
    last = None
    for _ in range(RETRY):
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT) as r:
                data = r.read()
            if data is None or len(data) < 10000:
                raise RuntimeError(f"download too small: {len(data) if data else 0} bytes")
            out_path.write_bytes(data)
            return True
        except Exception as e:
            last = e
            time.sleep(1.5)
    print(f"[WARN] failed: {url} -> {out_path} | {last}")
    return False


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FINAL_MASK)
    if "pdb" not in df.columns:
        raise ValueError("final_uniprot_pocket_mask.csv must contain column: pdb")

    pdbs = sorted(set(df["pdb"].astype(str).str.lower().str.strip().tolist()))
    pdbs = [p for p in pdbs if p and p != "nan"]

    print(f"[INFO] unique pdbs in final: {len(pdbs)}")
    ok = skip = fail = 0

    for pdb in tqdm(pdbs, desc="cache_cif_gz"):
        out_gz = OUT_DIR / f"{pdb}.cif.gz"
        if out_gz.exists() and out_gz.stat().st_size > 10000:
            skip += 1
            continue

        url = RCSB_CIF_GZ.format(pdb.upper())
        if download(url, out_gz):
            ok += 1
        else:
            fail += 1

        time.sleep(SLEEP_SEC)

    print(f"[OK] cached: {ok}, skipped: {skip}, failed: {fail}")
    print(f"[INFO] out dir: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
