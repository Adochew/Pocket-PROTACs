import pandas as pd
import re

BEST = "../02_uniprot/uniprot_best_pdb.csv"
POCKETS = "../03_pockets_pdbe/pdb_pockets.csv"
RES = "../03_pockets_pdbe/pdb_pocket_residues.csv"

OUT1 = "selected_pockets.csv"
OUT2 = "selected_pocket_residues.csv"

KEYWORDS = [
    r"\bATP\b", r"\bADP\b", r"\bAMP\b", r"\bGTP\b",
    r"\bNAD\b", r"\bFAD\b", r"\bCOA\b", r"\bactive\b",
    r"\binhib", r"\bsubstrate\b", r"\bcatal"
]

BAD_LIGANDS = {
    "HOH", "WAT",
    "NA", "K", "CL",
    "CA", "MG", "MN", "ZN", "FE", "CU", "CO", "NI"
}

GOOD_LIGANDS = {
    "ATP", "ADP", "AMP", "GTP", "GDP",
    "NAD", "FAD", "COA", "SAM", "SAH"
}

def score_desc(desc: str) -> int:
    if not isinstance(desc, str):
        return 0
    score = 0
    for kw in KEYWORDS:
        if re.search(kw, desc, re.IGNORECASE):
            score += 10
    return score

def extract_ligand_id(desc: str) -> str:
    if not isinstance(desc, str):
        return ""
    m = re.search(r"RESIDUE\s+([A-Z0-9]{2,4})\s+", desc.upper())
    return m.group(1) if m else ""

def ligand_score(lig: str) -> int:
    if not lig:
        return 0
    lig = lig.upper().strip()
    if lig in BAD_LIGANDS:
        return -100
    if lig in GOOD_LIGANDS:
        return 50
    return 10

def pick_top1(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return df
    df = df.sort_values(
        ["total_score", "ligand_score", "desc_score", "n_residues"],
        ascending=[False, False, False, False]
    )
    return df.head(1)

def main():
    best = pd.read_csv(BEST, low_memory=False)
    pockets = pd.read_csv(POCKETS, low_memory=False)
    res = pd.read_csv(RES, low_memory=False)

    best["best_pdb"] = best["best_pdb"].astype(str).str.lower().str.strip()
    best["best_chain"] = best["best_chain"].astype(str).str.strip().str.upper()

    pockets["pdb"] = pockets["pdb"].astype(str).str.lower().str.strip()
    pockets["description"] = pockets["description"].fillna("").astype(str)

    if "uniprot_list" in pockets.columns:
        pockets["uniprot_list"] = pockets["uniprot_list"].astype(str).str.strip().str.upper()

    res["pdb"] = res["pdb"].astype(str).str.lower().str.strip()
    res["chain"] = res["chain"].astype(str).str.strip().str.upper()


    pockets["desc_score"] = pockets["description"].apply(score_desc)
    pockets["ligand_id"] = pockets["description"].apply(extract_ligand_id)
    pockets["ligand_score"] = pockets["ligand_id"].apply(ligand_score)
    pockets["n_residues"] = pd.to_numeric(pockets.get("n_residues", 0), errors="coerce").fillna(0).astype(int)

    merged_all = best.merge(pockets, left_on="best_pdb", right_on="pdb", how="left")

    site_has_chain = (
        res.groupby(["pdb", "site_id"])["chain"]
        .apply(lambda x: set(x.astype(str)))
        .reset_index()
        .rename(columns={"chain": "chains_in_site"})
    )
    merged_all = merged_all.merge(site_has_chain, on=["pdb", "site_id"], how="left")
    merged_all["chains_in_site"] = merged_all["chains_in_site"].apply(lambda x: x if isinstance(x, set) else set())

    merged_all["total_score"] = (
        merged_all["ligand_score"].fillna(0)
        + merged_all["desc_score"].fillna(0)
        + merged_all["n_residues"].fillna(0) * 0.5
    )

    merged_all["hit_best_chain"] = merged_all.apply(
        lambda r: r["best_chain"] in r["chains_in_site"],
        axis=1
    )

    selected_rows = []
    fallback_uniprots = []

    for u, g in merged_all.groupby("uniprot", as_index=False):
        g = g.copy()

        if g["site_id"].isna().all():
            continue

        g_hit = g[g["hit_best_chain"] & (~g["site_id"].isna())]
        if len(g_hit) > 0:
            chosen = pick_top1(g_hit)
        else:
            chosen = pick_top1(g[~g["site_id"].isna()])
            fallback_uniprots.append(u)

        selected_rows.append(chosen)

    selected = pd.concat(selected_rows, ignore_index=True) if len(selected_rows) > 0 else merged_all.iloc[:0].copy()

    #  pocket
    selected.to_csv(OUT1, index=False, encoding="utf-8-sig")

    #  pocket residues
    key = selected[["pdb", "site_id"]].drop_duplicates()
    selected_res = res.merge(key, on=["pdb", "site_id"], how="inner")
    selected_res.to_csv(OUT2, index=False, encoding="utf-8-sig")

    print("[OK] saved:", OUT1)
    print("[OK] saved:", OUT2)
    print("[INFO] selected pockets (rows):", len(selected))
    print("[INFO] unique uniprot in selected:", selected["uniprot"].nunique())

    if len(fallback_uniprots) > 0:
        print("\n[WARN] fallback used (no pocket on best_chain) count:", len(fallback_uniprots))
        print("       first 50:", fallback_uniprots[:50])

    print("\n[INFO] top ligand_id counts:")
    if "ligand_id" in selected.columns:
        print(selected["ligand_id"].value_counts().head(20))

if __name__ == "__main__":
    main()



# import pandas as pd
# import re
#
# BEST = "../02_uniprot/uniprot_best_pdb.csv"
# POCKETS = "../03_pockets_pdbe/pdb_pockets.csv"
# RES = "../03_pockets_pdbe/pdb_pocket_residues.csv"
#
# OUT1 = "selected_pockets.csv"
# OUT2 = "selected_pocket_residues.csv"
#
# # ===== 1) 描述关键词（可按任务扩展）=====
# KEYWORDS = [
#     r"\bATP\b", r"\bADP\b", r"\bAMP\b", r"\bGTP\b",
#     r"\bNAD\b", r"\bFAD\b", r"\bCOA\b", r"\bactive\b",
#     r"\binhib", r"\bsubstrate\b", r"\bcatal"
# ]
#
# # ===== 2) 你不想当 pocket 的“垃圾配体”（可继续加）=====
# BAD_LIGANDS = {
#     "HOH", "WAT",
#     "NA", "K", "CL",
#     "CA", "MG", "MN", "ZN", "FE", "CU", "CO", "NI"
# }
#
# # ===== 3) 常见功能性配体（命中就更可能是真口袋）=====
# GOOD_LIGANDS = {
#     "ATP", "ADP", "AMP", "GTP", "GDP",
#     "NAD", "FAD", "COA", "SAM", "SAH"
# }
#
# def score_desc(desc: str) -> int:
#     if not isinstance(desc, str):
#         return 0
#     score = 0
#     for kw in KEYWORDS:
#         if re.search(kw, desc, re.IGNORECASE):
#             score += 10
#     return score
#
# def extract_ligand_id(desc: str) -> str:
#     """
#     从 PDBe pocket description 里抽取配体ID（常见格式）：
#     'binding site for residue SFG A 704' -> SFG
#     'BINDING SITE FOR RESIDUE 1M1 B 201' -> 1M1
#     """
#     if not isinstance(desc, str):
#         return ""
#     m = re.search(r"RESIDUE\s+([A-Z0-9]{2,4})\s+", desc.upper())
#     return m.group(1) if m else ""
#
# def ligand_score(lig: str) -> int:
#     if not lig:
#         return 0
#     lig = lig.upper().strip()
#     if lig in BAD_LIGANDS:
#         return -100  # 明确压下去
#     if lig in GOOD_LIGANDS:
#         return 50    # 强烈加分
#     return 10       # 其它小分子：比离子/水更像口袋
#
# def main():
#     best = pd.read_csv(BEST)
#     pockets = pd.read_csv(POCKETS)
#     res = pd.read_csv(RES)
#
#     # 规范化
#     best["best_pdb"] = best["best_pdb"].astype(str).str.lower().str.strip()
#     best["best_chain"] = best["best_chain"].astype(str).str.strip()
#
#     pockets["pdb"] = pockets["pdb"].astype(str).str.lower().str.strip()
#     pockets["description"] = pockets["description"].fillna("").astype(str)
#
#     res["pdb"] = res["pdb"].astype(str).str.lower().str.strip()
#     res["chain"] = res["chain"].astype(str).str.strip()
#
#     # pocket 基础特征
#     pockets["desc_score"] = pockets["description"].apply(score_desc)
#     pockets["ligand_id"] = pockets["description"].apply(extract_ligand_id)
#     pockets["ligand_score"] = pockets["ligand_id"].apply(ligand_score)
#     pockets["n_residues"] = pd.to_numeric(pockets["n_residues"], errors="coerce").fillna(0).astype(int)
#
#     # 合并：每个 uniprot 对应其 best pdb/chain，连接到该 pdb 下所有 pocket
#     merged = best.merge(pockets, left_on="best_pdb", right_on="pdb", how="left")
#
#     # 仅保留 pocket residues 里包含 best_chain 的 site
#     site_has_chain = (
#         res.groupby(["pdb", "site_id"])["chain"]
#         .apply(lambda x: set(x.astype(str)))
#         .reset_index()
#         .rename(columns={"chain": "chains_in_site"})
#     )
#     merged = merged.merge(site_has_chain, on=["pdb", "site_id"], how="left")
#
#     merged["chains_in_site"] = merged["chains_in_site"].apply(lambda x: x if isinstance(x, set) else set())
#     merged = merged[merged.apply(lambda r: r["best_chain"] in r["chains_in_site"], axis=1)]
#
#     # ===== 核心：综合评分（你要的选择逻辑）=====
#     # total_score：先看 ligand 再看关键词，再看 pocket 大小
#     merged["total_score"] = (
#         merged["ligand_score"].fillna(0)
#         + merged["desc_score"].fillna(0)
#         + merged["n_residues"].fillna(0) * 0.5
#     )
#
#     # 排序：同一个 uniprot 选总分最高的 pocket
#     merged = merged.sort_values(
#         ["uniprot", "total_score", "ligand_score", "desc_score", "n_residues"],
#         ascending=[True, False, False, False, False]
#     )
#
#     selected = merged.groupby("uniprot", as_index=False).head(1)
#
#     # 输出 pocket 主表
#     selected.to_csv(OUT1, index=False, encoding="utf-8-sig")
#
#     # 输出 pocket residues 明细表
#     key = selected[["pdb", "site_id"]].drop_duplicates()
#     selected_res = res.merge(key, on=["pdb", "site_id"], how="inner")
#     selected_res.to_csv(OUT2, index=False, encoding="utf-8-sig")
#
#     # 打印汇总
#     print("[OK] saved:", OUT1)
#     print("[OK] saved:", OUT2)
#     print("[INFO] selected pockets:", len(selected))
#
#     # 可选：看一下被选中的配体分布（便于你调规则）
#     print("\n[INFO] top ligand_id counts:")
#     print(selected["ligand_id"].value_counts().head(20))
#
# if __name__ == "__main__":
#     main()
