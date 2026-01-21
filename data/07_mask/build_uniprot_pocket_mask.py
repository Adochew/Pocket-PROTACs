import pandas as pd
import requests
import time
from tqdm import tqdm


SELECTED_ALL = "../06_merge/final_pockets.csv"
RES_ALL      = "../06_merge/final_pocket_residues.csv"

OUT_MASK   = "final_uniprot_pocket_mask.csv"
OUT_DETAIL = "final_pocket_mapping_detail.csv"
LOG        = "mask_build_merged.log"

UNIPROT_FASTA = "https://rest.uniprot.org/uniprotkb/{}.fasta"
PDBE_UNIPROT_MAP = "https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{}"

TIMEOUT = 30
RETRY = 3

def get_text(url):
    last = None
    for _ in range(RETRY):
        try:
            r = requests.get(url, timeout=TIMEOUT)
            r.raise_for_status()
            return r.text
        except Exception as e:
            last = e
            time.sleep(2)
    raise last

def get_json(url):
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

def parse_fasta(txt: str) -> str:
    lines = [x.strip() for x in txt.splitlines() if x.strip()]
    return "".join([x for x in lines if not x.startswith(">")])

def build_pdb_to_uniprot_pos_map(pdb_id: str, uniprot_id: str, chain_id: str):

    pdb = pdb_id.lower()
    data = get_json(PDBE_UNIPROT_MAP.format(pdb))
    if pdb not in data or "UniProt" not in data[pdb]:
        return {}
    uni_block = data[pdb]["UniProt"]
    if uniprot_id not in uni_block:
        return {}

    mappings = uni_block[uniprot_id].get("mappings", [])
    mp = {}

    for m in mappings:
        if str(m.get("chain_id", "")).strip() != str(chain_id).strip():
            continue

        pdb_start = m.get("start", {}).get("residue_number")
        pdb_end   = m.get("end", {}).get("residue_number")
        uni_start = m.get("unp_start")
        uni_end   = m.get("unp_end")

        if not all([pdb_start, pdb_end, uni_start, uni_end]):
            continue

        try:
            pdb_start_i = int(str(pdb_start))
            pdb_end_i   = int(str(pdb_end))
            uni_start_i = int(str(uni_start))
            uni_end_i   = int(str(uni_end))
        except Exception:
            continue

        length_pdb = pdb_end_i - pdb_start_i + 1
        length_uni = uni_end_i - uni_start_i + 1
        if length_pdb != length_uni:
            continue

        for offset in range(length_pdb):
            mp[(str(chain_id), str(pdb_start_i + offset))] = uni_start_i + offset

    return mp

def main():
    sel = pd.read_csv(SELECTED_ALL)
    res = pd.read_csv(RES_ALL)

    need_sel = {"uniprot","pdb","best_chain","site_id","is_predicted"}
    need_res = {"pdb","site_id","chain","residue_number"}
    miss1 = need_sel - set(sel.columns)
    miss2 = need_res - set(res.columns)
    if miss1:
        raise ValueError(f"SELECTED_ALL missing columns: {sorted(miss1)}")
    if miss2:
        raise ValueError(f"RES_ALL missing columns: {sorted(miss2)}")

    sel["uniprot"] = sel["uniprot"].astype(str).str.strip()
    sel["pdb"] = sel["pdb"].astype(str).str.lower().str.strip()
    sel["best_chain"] = sel["best_chain"].astype(str).str.strip()
    sel["site_id"] = sel["site_id"].astype(str).str.strip()
    sel["is_predicted"] = sel["is_predicted"].astype(bool)

    res["pdb"] = res["pdb"].astype(str).str.lower().str.strip()
    res["site_id"] = res["site_id"].astype(str).str.strip()
    res["chain"] = res["chain"].astype(str).str.strip()
    res["residue_number"] = res["residue_number"].astype(str).str.strip()

    logs = []
    out_rows = []
    detail_rows = []

    fasta_cache = {}
    map_cache = {}  # key=(pdb, uniprot, chain)

    for r in tqdm(sel.itertuples(index=False), total=len(sel), desc="Building merged masks"):
        uniprot = r.uniprot
        pdb = r.pdb
        chain = r.best_chain
        site_id = r.site_id
        is_pred = bool(r.is_predicted)

        # UniProt
        try:
            if uniprot not in fasta_cache:
                fasta_cache[uniprot] = parse_fasta(get_text(UNIPROT_FASTA.format(uniprot)))
            seq = fasta_cache[uniprot]
        except Exception as e:
            logs.append(f"{uniprot}\tSEQ_ERROR\t{e}")
            continue

        L = len(seq)
        mask = [0] * L

        # pocket residues
        pocket_res = res[(res["pdb"] == pdb) & (res["site_id"] == site_id) & (res["chain"] == chain)]
        if pocket_res.empty:
            logs.append(f"{uniprot}\tNO_RES\tpdb={pdb}\tsite={site_id}\tchain={chain}\tpred={is_pred}")
            out_rows.append([uniprot, pdb, chain, site_id, is_pred, seq, "".join(map(str, mask)), 0])
            continue

        # mapping
        mp_key = (pdb, uniprot, chain)
        try:
            if mp_key not in map_cache:
                map_cache[mp_key] = build_pdb_to_uniprot_pos_map(pdb, uniprot, chain)
            mp = map_cache[mp_key]
        except Exception as e:
            mp = {}
            logs.append(f"{uniprot}\tMAP_ERROR\tpdb={pdb}\tchain={chain}\t{e}")

        hit = 0
        miss = 0

        for rr in pocket_res.itertuples(index=False):
            key = (rr.chain, rr.residue_number)
            uni_pos = mp.get(key)

            if uni_pos is None:
                miss += 1
                detail_rows.append([uniprot, pdb, chain, site_id, is_pred, rr.chain, rr.residue_number, None, "NO_MAP"])
                continue

            if 1 <= uni_pos <= L:
                mask[uni_pos - 1] = 1
                hit += 1
                detail_rows.append([uniprot, pdb, chain, site_id, is_pred, rr.chain, rr.residue_number, uni_pos, "OK"])
            else:
                miss += 1
                detail_rows.append([uniprot, pdb, chain, site_id, is_pred, rr.chain, rr.residue_number, uni_pos, "OUT_OF_RANGE"])

        out_rows.append([uniprot, pdb, chain, site_id, is_pred, seq, "".join(map(str, mask)), hit])
        logs.append(f"{uniprot}\tDONE\tpdb={pdb}\tsite={site_id}\tchain={chain}\tpred={is_pred}\thit={hit}\tmiss={miss}\tL={L}")

    pd.DataFrame(out_rows, columns=[
        "uniprot","pdb","chain","site_id","is_predicted","sequence","mask","pocket_size"
    ]).to_csv(OUT_MASK, index=False, encoding="utf-8-sig")

    pd.DataFrame(detail_rows, columns=[
        "uniprot","pdb","chain","site_id","is_predicted","pdb_chain","pdb_residue_number","uniprot_position","status"
    ]).to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")

    with open(LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(logs) + "\n")

    print("[OK] saved:", OUT_MASK)
    print("[OK] saved:", OUT_DETAIL)
    print("[OK] log  :", LOG)

if __name__ == "__main__":
    main()
