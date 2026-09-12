from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pocket_union import merge_pockets


def main():
    base = Path(__file__).resolve().parent
    selection = base.parent / "05_select"
    tables = [pd.read_csv(selection / name, dtype={"site_id": str, "residue_number": str})
              for name in ("selected_pockets.csv", "selected_pocket_residues.csv",
                           "selected_p2rank_pockets.csv", "selected_p2rank_pocket_residues.csv")]
    pockets, residues = merge_pockets(*tables)
    pockets.to_csv(base / "final_pockets.csv", index=False, encoding="utf-8-sig")
    residues.to_csv(base / "final_pocket_residues.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {len(pockets)} protein pocket unions, {len(residues)} residues")


if __name__ == "__main__":
    main()
