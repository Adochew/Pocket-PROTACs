import pandas as pd

# input
PDBe_POCKETS = "../05_select/selected_pockets.csv"
PDBe_RES = "../05_select/selected_pocket_residues.csv"

P2R_POCKETS = "../05_select/selected_p2rank_pockets.csv"
P2R_RES = "../05_select/selected_p2rank_pocket_residues.csv"

# output
OUT_POCKETS = "final_pockets.csv"
OUT_RES = "final_pocket_residues.csv"


def main():

    pdbe_p = pd.read_csv(PDBe_POCKETS)
    pdbe_r = pd.read_csv(PDBe_RES)

    p2r_p = pd.read_csv(P2R_POCKETS)
    p2r_r = pd.read_csv(P2R_RES)


    pdbe_p["is_predicted"] = 0
    pdbe_p["pocket_source"] = "PDBe"

    p2r_p["is_predicted"] = 1
    p2r_p["pocket_source"] = "P2Rank"

    pdbe_r["is_predicted"] = 0
    pdbe_r["pocket_source"] = "PDBe"

    p2r_r["is_predicted"] = 1
    p2r_r["pocket_source"] = "P2Rank"


    pdbe_uniprots = set(pdbe_p["uniprot"].dropna().unique())


    p2r_p = p2r_p[~p2r_p["uniprot"].isin(pdbe_uniprots)]
    p2r_r = p2r_r[~p2r_r["pdb"].isin(
        pdbe_p["pdb"].astype(str).str.lower().unique()
    )]


    final_pockets = pd.concat([pdbe_p, p2r_p], ignore_index=True)
    final_res = pd.concat([pdbe_r, p2r_r], ignore_index=True)


    final_pockets.to_csv(OUT_POCKETS, index=False, encoding="utf-8-sig")
    final_res.to_csv(OUT_RES, index=False, encoding="utf-8-sig")


    print("[OK] saved:")
    print(" -", OUT_POCKETS)
    print(" -", OUT_RES)

    print("\n[INFO] pocket source counts:")
    print(final_pockets["pocket_source"].value_counts())

    print("\n[INFO] is_predicted counts:")
    print(final_pockets["is_predicted"].value_counts())


if __name__ == "__main__":
    main()
