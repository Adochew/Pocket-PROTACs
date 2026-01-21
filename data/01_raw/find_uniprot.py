#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd

IN_CSV = "protac_01.csv"
OUT_CSV = "unique_uniprot_pairs.csv"
OUT_TXT = "unique_uniprot_all.txt"

def clean_series(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    s = s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    s = s.dropna()
    return s.str.upper()

def main():
    df = pd.read_csv(IN_CSV, low_memory=False)

    target_col = "Uniprot"
    e3_col = "E3 ligase Uniprot"

    if target_col not in df.columns or e3_col not in df.columns:
        raise ValueError(f"CSV：need '{target_col}' and '{e3_col}', but:{list(df.columns)}")

    target_ids = clean_series(df[target_col]).drop_duplicates().sort_values().reset_index(drop=True)
    e3_ids     = clean_series(df[e3_col]).drop_duplicates().sort_values().reset_index(drop=True)

    out_df = pd.DataFrame({
        "type": (["target_protein"] * len(target_ids)) + (["e3_ligase"] * len(e3_ids)),
        "uniprot": pd.concat([target_ids, e3_ids], ignore_index=True)
    })
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    all_ids = pd.concat([target_ids, e3_ids], ignore_index=True).drop_duplicates().sort_values()
    all_ids.to_csv(OUT_TXT, index=False, header=False)

    print(f"[OK] target proteins unique: {len(target_ids)}")
    print(f"[OK] e3 ligases unique:      {len(e3_ids)}")
    print(f"[OK] all unique uniprot:    {len(all_ids)}")
    print(f"[SAVED] {OUT_CSV}")
    print(f"[SAVED] {OUT_TXT}")

if __name__ == "__main__":
    main()
