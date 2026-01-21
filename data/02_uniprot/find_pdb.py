#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import csv
import requests
from tqdm import tqdm

IN_TXT = "../01_raw/unique_uniprot_all.txt"
OUT_CSV = "uniprot_best_pdb.csv"
FAIL_LOG = "uniprot_no_pdb.log"

PDBe_BEST = "https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/{}"

TIMEOUT = 20
RETRY = 3
SLEEP_EVERY = 20
SLEEP_SEC = 1.0

def fetch_json(url):
    last_err = None
    for _ in range(RETRY):
        try:
            r = requests.get(url, timeout=TIMEOUT)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            time.sleep(2)
    raise last_err

def main():
    with open(IN_TXT, "r", encoding="utf-8") as f:
        uniprots = [x.strip().upper() for x in f if x.strip()]

    results = []
    no_pdb = []

    print(f"[INFO] Total UniProt IDs: {len(uniprots)}")

    for idx, acc in enumerate(tqdm(uniprots, desc="Querying PDBe best_structures"), 1):
        try:
            data = fetch_json(PDBe_BEST.format(acc))
            hits = data.get(acc, []) or data.get(acc.lower(), [])

            if not hits:
                no_pdb.append(acc)
                results.append([acc, "", "", "", "NO_PDB"])
                continue

            top = hits[0]
            pdb_id = (top.get("pdb_id") or top.get("pdb_code") or "").lower()
            chain = top.get("chain_id", "")
            cov = top.get("coverage", "")
            reso = top.get("resolution", "")

            results.append([acc, pdb_id, chain, cov, reso])

        except Exception as e:
            no_pdb.append(acc)
            results.append([acc, "", "", "", f"ERROR: {e}"])

        if idx % SLEEP_EVERY == 0:
            time.sleep(SLEEP_SEC)

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as w:
        writer = csv.writer(w)
        writer.writerow(["uniprot", "best_pdb", "best_chain", "coverage", "resolution"])
        writer.writerows(results)

    with open(FAIL_LOG, "w", encoding="utf-8") as f:
        for acc in no_pdb:
            f.write(acc + "\n")

    print("\n===== SUMMARY =====")
    print(f"Total UniProt IDs : {len(uniprots)}")
    print(f"With PDB         : {sum(1 for r in results if r[1])}")
    print(f"No PDB / Failed  : {len(no_pdb)}")
    print(f"Saved CSV        : {OUT_CSV}")
    print(f"Saved fail log   : {FAIL_LOG}")

if __name__ == "__main__":
    main()
