"""Union selected pocket residues while preserving the one-row-per-protein contract."""
import pandas as pd


def merge_pockets(pdbe_p, pdbe_r, p2r_p, p2r_r):
    pockets, residues = [], []
    for source, table, detail in (("PDBe", pdbe_p, pdbe_r), ("P2Rank", p2r_p, p2r_r)):
        table, detail = table.copy(), detail.copy()
        for frame in (table, detail):
            for col in ("pdb", "site_id"):
                frame[col] = frame[col].astype(str).str.strip()
            frame["pdb"] = frame["pdb"].str.lower()
            frame["pocket_source"] = source
        table["best_chain"] = table["best_chain"].astype(str).str.strip()
        detail["chain"] = detail["chain"].astype(str).str.strip()
        detail["residue_number"] = detail["residue_number"].astype(str).str.strip()
        pockets.append(table)
        residues.append(detail)
    candidates = pd.concat(pockets, ignore_index=True)
    detail = pd.concat(residues, ignore_index=True)
    output, output_res = [], []
    for uniprot, group in candidates.groupby("uniprot", sort=False):
        if len(group[["pdb", "best_chain"]].drop_duplicates()) != 1:
            raise ValueError(f"{uniprot}: candidates must use the same best PDB and chain")
        row = group.iloc[0].to_dict()
        keys = group[["pdb", "site_id", "pocket_source"]].drop_duplicates()
        selected = detail.merge(keys, on=["pdb", "site_id", "pocket_source"], how="inner")
        selected = selected[selected["chain"] == row["best_chain"]].copy()
        # Never substitute residues from an unrelated chain.
        if selected.empty:
            continue
        sources = sorted(selected["pocket_source"].unique())
        selected["original_site_id"] = selected["site_id"]
        selected["site_id"] = f"UNION_{uniprot}"
        selected = selected.drop_duplicates(["pdb", "site_id", "chain", "residue_number"])
        selected["is_predicted"] = selected["pocket_source"].eq("P2Rank").astype(int)
        row.update(site_id=f"UNION_{uniprot}", pocket_source="+".join(sources),
                   is_predicted=int("P2Rank" in sources), n_residues=len(selected),
                   candidate_count=len(keys),
                   original_site_ids=";".join(group["pocket_source"] + ":" + group["site_id"]))
        output.append(row)
        output_res.append(selected)
    return (pd.DataFrame(output, columns=list(dict.fromkeys(list(candidates.columns) +
            ["is_predicted", "candidate_count", "original_site_ids"]))),
            pd.concat(output_res, ignore_index=True) if output_res else
            detail.iloc[:0].assign(original_site_id="", is_predicted=0))
