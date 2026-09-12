import pandas as pd

# Candidate count per protein; 1 restores the previous selection width.
TOP_K = 3

BEST = "../02_uniprot/uniprot_best_pdb.csv"
POCKETS = "../04_pockets_p2rank/p2rank_pockets.csv"
RES = "../04_pockets_p2rank/p2rank_pocket_residues.csv"

OUT1 = "selected_p2rank_pockets.csv"
OUT2 = "selected_p2rank_pocket_residues.csv"


def main():
    best = pd.read_csv(BEST)
    pockets = pd.read_csv(POCKETS)
    res = pd.read_csv(RES)

    best["best_pdb"] = best["best_pdb"].astype(str).str.lower().str.strip()
    best["best_chain"] = best["best_chain"].astype(str).str.strip()

    pockets["pdb"] = pockets["pdb"].astype(str).str.lower().str.strip()
    pockets["site_id"] = pockets["site_id"].astype(str).str.strip()

    res["pdb"] = res["pdb"].astype(str).str.lower().str.strip()
    res["site_id"] = res["site_id"].astype(str).str.strip()
    res["chain"] = res["chain"].astype(str).str.strip()

    def extract_score(desc, key):
        if not isinstance(desc, str):
            return 0.0
        import re
        m = re.search(rf"{key}=([0-9.]+)", desc)
        return float(m.group(1)) if m else 0.0

    pockets["p2rank_score"] = pockets["description"].apply(lambda x: extract_score(x, "score"))
    pockets["p2rank_prob"] = pockets["description"].apply(lambda x: extract_score(x, "prob"))

    pockets["n_residues"] = (
        pd.to_numeric(pockets["n_residues"], errors="coerce")
        .fillna(0)
        .astype(int)
    )

    merged = best.merge(
        pockets,
        left_on="best_pdb",
        right_on="pdb",
        how="left"
    )

    site_has_chain = (
        res.groupby(["pdb", "site_id"])["chain"]
        .apply(lambda x: set(x))
        .reset_index()
        .rename(columns={"chain": "chains_in_site"})
    )

    merged = merged.merge(
        site_has_chain,
        on=["pdb", "site_id"],
        how="left"
    )

    merged["chains_in_site"] = merged["chains_in_site"].apply(
        lambda x: x if isinstance(x, set) else set()
    )

    merged = merged[
        merged.apply(lambda r: r["best_chain"] in r["chains_in_site"], axis=1)
    ]

    merged["total_score"] = (
        merged["p2rank_prob"] * 100
        + merged["p2rank_score"] * 1.0
        + merged["n_residues"] * 0.5
    )

    merged = merged.sort_values(
        ["uniprot", "total_score", "p2rank_prob", "p2rank_score", "n_residues"],
        ascending=[True, False, False, False, False]
    )

    selected = merged.groupby("uniprot", as_index=False).head(TOP_K)

    selected.to_csv(OUT1, index=False, encoding="utf-8-sig")

    key = selected[["pdb", "site_id"]].drop_duplicates()
    selected_res = res.merge(key, on=["pdb", "site_id"], how="inner")
    selected_res.to_csv(OUT2, index=False, encoding="utf-8-sig")

    print("[OK] saved:", OUT1)
    print("[OK] saved:", OUT2)
    print("[INFO] selected pockets:", len(selected))

    print("\n[INFO] probability stats:")
    print(selected["p2rank_prob"].describe())


if __name__ == "__main__":
    main()
