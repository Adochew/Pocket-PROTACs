import os
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

def build_mol_from_atomicnums_and_edges(zs, edge_index):
    mol = Chem.RWMol()
    atom_ids = []
    for z in zs:
        a = Chem.Atom(int(z))
        atom_ids.append(mol.AddAtom(a))

    # edge_index is [2,E] with both directions, so deduplicate
    edges = set()
    rows = edge_index[0].tolist()
    cols = edge_index[1].tolist()
    for a,b in zip(rows, cols):
        if a == b:
            continue
        u, v = (a,b) if a < b else (b,a)
        edges.add((u,v))

    for u,v in edges:
        # default to single bond (RDKit needs a bond type; for visualization it's fine)
        try:
            mol.AddBond(int(u), int(v), Chem.BondType.SINGLE)
        except Exception:
            pass

    mol = mol.GetMol()
    Chem.SanitizeMol(mol, catchErrors=True)
    return mol

def main(case_dir, out_pdb="conformers_overlay.pdb"):
    conf_path = os.path.join(case_dir, "conformers_used.pt")
    inp_path  = os.path.join(case_dir, "input_snapshot.json")

    confs = torch.load(conf_path, map_location="cpu")  # list[K] dict(pos,x,edge_index)
    K = len(confs)
    zs = confs[0]["x"].tolist()
    edge_index = confs[0]["edge_index"]

    mol = build_mol_from_atomicnums_and_edges(zs, edge_index)
    mol.RemoveAllConformers()

    for k in range(K):
        pos = confs[k]["pos"].numpy()  # [N,3]
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            x,y,z = map(float, pos[i])
            conf.SetAtomPosition(i, (x,y,z))
        conf.SetId(k)
        mol.AddConformer(conf, assignId=True)

    # 写 multi-model PDB：RDKit会写多个 MODEL
    out_path = os.path.join(case_dir, out_pdb)
    Chem.MolToPDBFile(mol, out_path)
    print("[OK] wrote:", out_path)

if __name__ == "__main__":
    # 例子：python export_case_conformers_pdb.py ../data_case/output/cases/case_xxx
    case_dir = "./"
    out_pdb = "conformers_overlay.pdb"
    main(case_dir, out_pdb)
