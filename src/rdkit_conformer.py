import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem


def smiles_to_conformers_graph(smiles: str, mol_cfg: dict, seed: int):
    K = int(mol_cfg.get("K", 5))
    max_attempts = int(mol_cfg.get("max_attempts", 50))
    uff_max_iters = int(mol_cfg.get("uff_max_iters", 200))
    add_hs = bool(mol_cfg.get("add_hs", True))
    rdkit_threads = int(mol_cfg.get("rdkit_threads", 1))

    use_random_coords = bool(mol_cfg.get("use_random_coords", True))
    enforce_chirality = bool(mol_cfg.get("enforce_chirality", True))
    ignore_smoothing_failures = bool(mol_cfg.get("ignore_smoothing_failures", True))
    prune_rms_thresh = float(mol_cfg.get("prune_rms_thresh", -1.0))
    use_small_ring_torsions = bool(mol_cfg.get("use_small_ring_torsions", True))

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse smiles: {smiles}")

    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass

    if add_hs:
        mol = Chem.AddHs(mol)

    # edges & atom features
    rows, cols = [], []
    for b in mol.GetBonds():
        a1 = b.GetBeginAtomIdx()
        a2 = b.GetEndAtomIdx()
        rows += [a1, a2]
        cols += [a2, a1]
    edge_index = torch.tensor([rows, cols], dtype=torch.long)

    zs = [a.GetAtomicNum() for a in mol.GetAtoms()]
    x = torch.tensor(zs, dtype=torch.long)

    def _build_confs_from_ids(conf_ids):
        conformers = []
        for cid in conf_ids[:K]:
            conf = mol.GetConformer(int(cid))
            N = mol.GetNumAtoms()
            pos = np.zeros((N, 3), dtype=np.float32)
            for i in range(N):
                p = conf.GetAtomPosition(i)
                pos[i] = (p.x, p.y, p.z)
            conformers.append({"pos": torch.from_numpy(pos), "x": x, "edge_index": edge_index})
        return conformers

    def _optimize(conf_ids):
        for cid in conf_ids:
            try:
                AllChem.UFFOptimizeMolecule(mol, confId=int(cid), maxIters=uff_max_iters)
            except Exception:
                pass

    # Strategy A
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    if hasattr(params, "numThreads"):
        params.numThreads = int(max(1, rdkit_threads))
    if hasattr(params, "maxAttempts"):
        params.maxAttempts = int(max_attempts)
    if hasattr(params, "pruneRmsThresh"):
        params.pruneRmsThresh = float(prune_rms_thresh)
    if hasattr(params, "enforceChirality"):
        params.enforceChirality = bool(enforce_chirality)
    if hasattr(params, "useRandomCoords"):
        params.useRandomCoords = False
    if hasattr(params, "ignoreSmoothingFailures"):
        params.ignoreSmoothingFailures = bool(ignore_smoothing_failures)
    if hasattr(params, "useSmallRingTorsions"):
        params.useSmallRingTorsions = bool(use_small_ring_torsions)

    conf_ids = []
    try:
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=K, params=params))
    except Exception:
        conf_ids = []

    if len(conf_ids) > 0:
        _optimize(conf_ids)
        return _build_confs_from_ids(conf_ids)

    # Strategy B
    if use_random_coords:
        paramsB = AllChem.ETKDGv3()
        paramsB.randomSeed = int(seed + 17)
        if hasattr(paramsB, "numThreads"):
            paramsB.numThreads = int(max(1, rdkit_threads))
        if hasattr(paramsB, "maxAttempts"):
            paramsB.maxAttempts = int(max_attempts * 2)
        if hasattr(paramsB, "pruneRmsThresh"):
            paramsB.pruneRmsThresh = float(prune_rms_thresh)
        if hasattr(paramsB, "useRandomCoords"):
            paramsB.useRandomCoords = True
        if hasattr(paramsB, "enforceChirality"):
            paramsB.enforceChirality = False
        if hasattr(paramsB, "ignoreSmoothingFailures"):
            paramsB.ignoreSmoothingFailures = True
        if hasattr(paramsB, "useSmallRingTorsions"):
            paramsB.useSmallRingTorsions = bool(use_small_ring_torsions)

        try:
            conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=K, params=paramsB))
        except Exception:
            conf_ids = []

        if len(conf_ids) > 0:
            _optimize(conf_ids)
            return _build_confs_from_ids(conf_ids)

    # Strategy C
    try:
        conf_ids = list(AllChem.EmbedMultipleConfs(
            mol,
            numConfs=K,
            maxAttempts=int(max_attempts * 3),
            randomSeed=int(seed + 37),
            clearConfs=True,
            useRandomCoords=True,
            pruneRmsThresh=float(prune_rms_thresh),
            enforceChirality=False,
            numThreads=int(max(1, rdkit_threads)),
        ))
    except Exception:
        conf_ids = []

    if len(conf_ids) > 0:
        _optimize(conf_ids)
        return _build_confs_from_ids(conf_ids)

    # Strategy D
    conf_ids = []
    for k in range(K):
        try:
            cid = AllChem.EmbedConformer(
                mol,
                randomSeed=int(seed + 101 * k),
                useRandomCoords=True,
                enforceChirality=False,
            )
            if cid >= 0:
                conf_ids.append(cid)
        except Exception:
            continue

    if len(conf_ids) > 0:
        _optimize(conf_ids)
        return _build_confs_from_ids(conf_ids)

    raise ValueError(f"cannot generate conformers for smiles: {smiles}")
