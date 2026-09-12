#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
from typing import Dict, List

import pandas as pd
import torch
from torchdrug import models, data
from tqdm import tqdm


def make_key(row: Dict) -> str:
    return f"{row['uniprot']}_{row['pdb']}_{row['chain']}_{row['site_id']}"


def sanitize_mask(mask: str) -> str:
    return "".join([c for c in str(mask).strip() if c in "01"])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="../08_supplementation/final_uniprot_pocket_mask_plus.csv")
    ap.add_argument("--modeldir", default="./model")  # your path for esm_650m_s.pth and esm2_t33_650M_UR50D.pt
    ap.add_argument("--model", default="ESM-2-650M")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--outdir", default="./")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--save_pocket", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "residue_embeddings"), exist_ok=True)

    # 1) Load model
    esm = models.EvolutionaryScaleModeling(
        args.modeldir,
        model=args.model,
        readout="mean"
    )
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location="cpu")
        esm.load_state_dict(sd)

    device = torch.device(
        args.device if ("cuda" not in args.device or torch.cuda.is_available()) else "cpu"
    )
    esm = esm.to(device).eval()

    # 2) Read CSV
    df = pd.read_csv(args.csv, dtype={"mask": str}, keep_default_na=False)
    required_cols = ["uniprot", "pdb", "chain", "site_id", "sequence", "mask"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")

    rows: List[Dict] = df.to_dict(orient="records")
    keys = [make_key(r) for r in rows]
    seqs = [str(r["sequence"]).strip().upper() for r in rows]
    masks = [sanitize_mask(r["mask"]) for r in rows]

    all_protein_feat = []
    meta_path = os.path.join(args.outdir, "meta.jsonl")

    with open(meta_path, "w", encoding="utf-8") as mf:
        pbar = tqdm(
            range(0, len(rows), args.batch_size),
            desc="Embedding batches",
            unit="batch"
        )

        for start in pbar:
            batch_rows = rows[start:start + args.batch_size]
            batch_keys = keys[start:start + args.batch_size]
            batch_seqs = seqs[start:start + args.batch_size]
            batch_masks = masks[start:start + args.batch_size]

            # check mask length
            for k, s, m in zip(batch_keys, batch_seqs, batch_masks):
                if len(m) != len(s):
                    raise ValueError(f"[{k}] mask length {len(m)} != sequence length {len(s)}")

            # Build Protein batch
            proteins = [
                data.Protein.from_sequence(
                    s,
                    atom_feature=None,
                    bond_feature=None,
                    residue_feature="default",
                )
                for s in batch_seqs
            ]
            batch_protein = data.Protein.pack(proteins).to(device)

            out = esm(batch_protein, None)
            graph_feat = out["graph_feature"]        # [B, d]
            residue_feat = out["residue_feature"]    # [sum(L_i), d]

            raw_lengths = batch_protein.num_residues.detach().cpu().tolist()
            total_residue = residue_feat.size(0)

            fixed_lengths = []
            used = 0
            for L in raw_lengths:
                L_used = min(L, total_residue - used)
                fixed_lengths.append(L_used)
                used += L_used

            per_residue = list(torch.split(residue_feat, fixed_lengths, dim=0))


            truncated_cnt = 0

            for r, k, s, m, L_used, rfeat, pfeat in zip(
                batch_rows, batch_keys, batch_seqs, batch_masks,
                fixed_lengths, per_residue, graph_feat
            ):
                truncated = (L_used < len(s))
                if truncated:
                    truncated_cnt += 1
                    s_used = s[:L_used]
                    m_used = m[:L_used]
                else:
                    s_used = s
                    m_used = m

                save_obj = {
                    "key": k,
                    "uniprot": r["uniprot"],
                    "pdb": r["pdb"],
                    "chain": r["chain"],
                    "site_id": r["site_id"],
                    "sequence": s_used,
                    "mask": m_used,
                    "length_used": int(L_used),
                    "truncated": bool(truncated),
                    "protein_embedding": pfeat.detach().cpu(),
                    "residue_embedding": rfeat.detach().cpu(),
                }

                if args.save_pocket:
                    mask_tensor = torch.tensor(
                        [c == "1" for c in m_used], dtype=torch.bool
                    )
                    pocket_idx = torch.nonzero(mask_tensor).view(-1)
                    pocket_r = rfeat[pocket_idx] if pocket_idx.numel() > 0 else rfeat[:0]
                    pocket_p = pocket_r.mean(dim=0) if pocket_r.shape[0] > 0 else torch.zeros_like(pfeat)

                    save_obj.update({
                        "pocket_indices": pocket_idx.detach().cpu(),
                        "pocket_residue_embedding": pocket_r.detach().cpu(),
                        "pocket_protein_embedding": pocket_p.detach().cpu(),
                    })

                torch.save(
                    save_obj,
                    os.path.join(args.outdir, "residue_embeddings", f"{k}.pt")
                )

                mf.write(json.dumps({
                    "key": k,
                    "length_raw": len(s),
                    "length_used": int(L_used),
                    "truncated": bool(truncated),
                    "pocket_size": m_used.count("1"),
                }) + "\n")

            all_protein_feat.append(graph_feat.detach().cpu())

            pbar.set_postfix(
                done=min(start + args.batch_size, len(rows)),
                truncated=truncated_cnt
            )

    protein_emb = torch.cat(all_protein_feat, dim=0)
    torch.save(
        {
            "keys": keys,
            "model": args.model,
            "ckpt": args.ckpt if args.ckpt else None,
            "protein_embedding": protein_emb,
        },
        os.path.join(args.outdir, "protein_embeddings.pt"),
    )

    print(f"[OK] protein-level: {os.path.join(args.outdir, 'protein_embeddings.pt')}")
    print(f"[OK] residue-level: {os.path.join(args.outdir, 'residue_embeddings')}")
    print(f"[OK] meta: {meta_path}")


if __name__ == "__main__":
    main()
