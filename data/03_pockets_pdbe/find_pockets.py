#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import csv
import json
import requests
import pandas as pd
from tqdm import tqdm

IN_CSV = "../02_uniprot/uniprot_best_pdb.csv"
OUT_POCKET = "pdb_pockets.csv"
OUT_RES = "pdb_pocket_residues.csv"
OUT_LOG = "pdb_pocket_fetch.log"

API = "https://www.ebi.ac.uk/pdbe/api/pdb/entry/binding_sites/{}"  # :contentReference[oaicite:1]{index=1}

TIMEOUT = 20
RETRY = 3
SLEEP_EVERY = 30
SLEEP_SEC = 1.0

def fetch_json(url):
    last = None
    for _ in range(RETRY):
        try:
            r = requests.get(url, timeout=TIMEOUT)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(2)
    raise last

def safe_get(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def main():
    df = pd.read_csv(IN_CSV)
    df["best_pdb"] = df["best_pdb"].astype(str).str.lower().str.strip()
    df["best_chain"] = df["best_chain"].astype(str).str.strip()

    pdb_to_rows = df.groupby("best_pdb").agg({
        "uniprot": lambda x: list(pd.unique(x)),
        "best_chain": lambda x: list(pd.unique(x))
    }).reset_index()

    pockets_rows = []
    residues_rows = []
    logs = []

    print(f"[INFO] Unique PDB to query: {len(pdb_to_rows)}")

    for i, row in enumerate(tqdm(pdb_to_rows.itertuples(index=False), desc="Fetching PDBe binding_sites"), 1):
        pdb = row.best_pdb
        uniprots = row.uniprot
        chains_of_interest = set(row.best_chain)

        url = API.format(pdb)
        try:
            data = fetch_json(url)
            sites = data.get(pdb, [])
            if not sites:
                logs.append(f"{pdb}\tNO_BINDING_SITE")
                continue

            for entry in sites:
                site_id = entry.get("site_id") or entry.get("site_identifier") or entry.get("id") or ""
                desc = entry.get("details") or entry.get("description") or entry.get("site_details") or ""

                res_list = entry.get("residues") or entry.get("site_residues") or []

                pockets_rows.append([
                    pdb,
                    ",".join(uniprots),
                    ",".join(sorted(chains_of_interest)) if chains_of_interest else "",
                    site_id,
                    desc,
                    len(res_list),
                ])

                for r in res_list:
                    chain = r.get("chain_id") or r.get("auth_asym_id") or ""
                    resno = r.get("residue_number") or r.get("author_residue_number") or r.get("residue_number_int") or ""
                    resname = r.get("residue_name") or r.get("resname") or ""
                    residues_rows.append([pdb, site_id, chain, resno, resname])

            logs.append(f"{pdb}\tOK\tsites={sum(1 for _ in sites)}")
        except Exception as e:
            logs.append(f"{pdb}\tERROR\t{e}")

        if i % SLEEP_EVERY == 0:
            time.sleep(SLEEP_SEC)

    # pocket
    with open(OUT_POCKET, "w", newline="", encoding="utf-8-sig") as w:
        writer = csv.writer(w)
        writer.writerow(["pdb", "uniprot_list", "chains_in_best_pdb_csv", "site_id", "description", "n_residues"])
        writer.writerows(pockets_rows)

    # residues
    with open(OUT_RES, "w", newline="", encoding="utf-8-sig") as w:
        writer = csv.writer(w)
        writer.writerow(["pdb", "site_id", "chain", "residue_number", "residue_name"])
        writer.writerows(residues_rows)

    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(logs) + "\n")

    print("\n===== SUMMARY =====")
    print(f"PDB queried       : {len(pdb_to_rows)}")
    print(f"Pockets extracted : {len(pockets_rows)}")
    print(f"Residues extracted: {len(residues_rows)}")
    print(f"Saved pockets     : {OUT_POCKET}")
    print(f"Saved residues    : {OUT_RES}")
    print(f"Saved log         : {OUT_LOG}")

if __name__ == "__main__":
    main()
