import os, json, glob
from collections import defaultdict

def build_esm_index(residue_embeddings_dir: str, out_json: str, prefix: str):
    idx = defaultdict(list)

    for p in glob.glob(os.path.join(residue_embeddings_dir, "*.pt")):
        fn = os.path.basename(p)
        uniprot = fn.split("_")[0]

        rel_path = os.path.join(prefix, fn)

        idx[uniprot].append(rel_path)

    idx = {k: sorted(v) for k, v in idx.items()}

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(idx, f, indent=2)

    print(f"[OK] indexed uniprot={len(idx)} -> {out_json}")

if __name__ == "__main__":
    build_esm_index(
        residue_embeddings_dir="residue_embeddings",
        out_json="esm_index.json",
        prefix=os.path.join("..", "data", "09_esm", "residue_embeddings")
    )
