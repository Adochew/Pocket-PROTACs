# Pocket-PROTACs

An interpretable pocket-aware deep learning framework for predicting PROTAC-induced protein degradation.

![Overview](assets/fig_overview.png)

---

## Environment

We provide a reproducible conda environment file at:

- `assets/environment.yml`

Create and activate the environment:

```bash
conda env create -f assets/environment.yml -n <ENV_NAME>
conda activate <ENV_NAME>
```

(Optional) If you modify dependencies, export your current environment:

```bash
conda env export > assets/environment.yml
```

---

## Repository Structure

* `assets/` : figures, and example case assets
* `configs/` : experiment configurations
* `data/` : data processing pipeline (01–11)
* `runs/` : training logs / checkpoints
* `src/` : training, evaluation, model, and utilities
* `readme.md` : this file

---

## Data Pipeline (01 → 09)

All data processing scripts are organized under `data/` and are intended to run **sequentially**.

> Run each stage from its own directory; the commands below start and finish at the repository root.

### 01_raw — Raw PROTAC table & UniProt list

**Goal:** start from the raw PROTAC table and collect UniProt IDs/pairs.

Files / scripts:

* `data/01_raw/protac_01.csv` : raw curated table
* `data/01_raw/find_uniprot.py` : extract / collect UniProt accessions
* outputs:

  * `unique_uniprot_all.txt`
  * `unique_uniprot_pairs.csv`

Run:

```bash
cd data/01_raw
python find_uniprot.py
cd ../..
```

---

### 02_uniprot — Find representative PDB for each UniProt

**Goal:** map UniProt → best available structure (PDB/mmCIF reference).

Files / scripts:

* `data/02_uniprot/find_pdb.py`
* outputs:

  * `uniprot_best_pdb.csv`
  * `uniprot_no_pdb.log`

Run:

```bash
cd data/02_uniprot
python find_pdb.py
cd ../..
```

---

### 03_pockets_pdbe — Pocket retrieval from PDBe (if available)

**Goal:** fetch pocket annotations from PDBe and produce pocket residue tables.

Files / scripts:

* `data/03_pockets_pdbe/find_pockets.py`
* outputs:

  * `pdb_pockets.csv`
  * `pdb_pocket_residues.csv`
  * `pdb_pocket_fetch.log`

Run:

```bash
cd data/03_pockets_pdbe
python find_pockets.py
cd ../..
```

---

### 04_pockets_p2rank — Pocket prediction using P2Rank

**Goal:** predict pockets with P2Rank for structures lacking reliable PDBe pocket annotations.

Pocket prediction is performed using P2Rank, a structure-based pocket detection tool.

Tool repository:
https://github.com/rdk/p2rank

Set `P2RANK_BIN` to your installed P2Rank launcher, or put `prank` on PATH.

Files / scripts:

* `data/04_pockets_p2rank/run_p2rank.py` : run P2Rank
* `data/04_pockets_p2rank/parse_p2rank.py` : parse results into CSV
* outputs:

  * `p2rank_out/`
  * `p2rank_pockets.csv`
  * `p2rank_pocket_residues.csv`

Run:

```bash
cd data/04_pockets_p2rank
python run_p2rank.py
python parse_p2rank.py
cd ../..
```

---

### 05_select — Select / filter pockets for downstream usage

**Goal:** retain the top 3 candidates per protein from each branch (`TOP_K` in each selection script).

Files / scripts:

* `data/05_select/select_pockets.py` : selection logic (PDBe)
* `data/05_select/select_p2rank_pockets.py` : selection logic (P2Rank)
* outputs:

  * `selected_pockets.csv`
  * `selected_pocket_residues.csv`
  * `selected_p2rank_pockets.csv`
  * `selected_p2rank_pocket_residues.csv`

Run:

```bash
cd data/05_select
python select_pockets.py
python select_p2rank_pockets.py
cd ../..
```

---

### 06_merge — Merge PDBe & P2Rank pockets

**Goal:** union available PDBe and P2Rank candidate residues on the selected chain, deduplicate them, and write one combined pocket per protein.

Files / scripts:

* `data/06_merge/merge_pdbe_p2rank_pockets.py` (calls `src/pocket_union.py`)
* outputs:

  * `final_pockets.csv`
  * `final_pocket_residues.csv`

Run:

```bash
cd data/06_merge
python merge_pdbe_p2rank_pockets.py
cd ../..
```

---

### 07_mask — Build UniProt-level pocket mask

**Goal:** convert pocket residues into sequence-aligned masks for model input.

Files / scripts:

* `data/07_mask/build_uniprot_pocket_mask.py`
* outputs:

  * `final_uniprot_pocket_mask.csv`
  * `final_pocket_mapping_detail.csv`
  * `mask_build_merged.log`

Run:

```bash
cd data/07_mask
python build_uniprot_pocket_mask.py
cd ../..
```

---

### 08_supplementation — Supplement pocket features & cache structures

**Goal:** cache structures and optionally augment pocket-related features.

Files / scripts:

* `data/08_supplementation/cache_structures.py`
* `data/08_supplementation/augment_pocket_features.py`
* outputs:

  * `structures/`
  * `final_uniprot_pocket_mask_plus.csv`
  * `pocket_feature_build.log`

Run:

```bash
cd data/08_supplementation
python cache_structures.py
python augment_pocket_features.py
cd ../..
```

---

### 09_esm — Generate protein embeddings (ESM) and index

**Goal:** compute & store protein embeddings for efficient training.

Protein representations are extracted using a pre-trained ESM protein language model released by Meta AI.

Model repository:
https://github.com/facebookresearch/esm

Files / scripts:

* `data/09_esm/embed_from_csv_esms.py`
* `data/09_esm/make_index.py`
* outputs:

  * `protein_embeddings.pt`
  * `esm_index.json`
  * `meta.jsonl`
  * `residue_embeddings/`

Run:

```bash
cd data/09_esm
python embed_from_csv_esms.py --modeldir /path/to/esm_models --ckpt /path/to/esm_650m_s.pth --save_pocket
python make_index.py
cd ../..
```

---

## Training & Evaluation

Before training, the dataset must be **prepared and split** according to the configuration file.
Training and evaluation are then performed using the main entrypoint. The model uses additive interaction fusion and `BCE + lambda_pocket * mean_valid(1 - pocket_coverage)`, excluding empty pocket masks. The default weight is `0.01`, ramped up over 3 epochs; the former evidence heads and gate are disabled.

---

### Step 1: Data preparation and split

**Entrypoint:**

* `src/data_prepare.py`

This step performs:

* dataset loading
* molecule-disjoint (and optional cold-start) splitting
* construction of training / test sets; if no validation split is present, the loader holds out 12.5% of training SMILES groups for validation and records `splits_used.json`

The splitting strategy and related options (e.g., random seed, split ratio, cold-start setting) are specified in the corresponding **`.toml` configuration file**.

Run:

```bash
cd src
python data_prepare.py --config ../configs/args.toml
cd ..
```

> **Important:** This step must be executed **before** running `main.py`.
> The processed datasets will be saved under `data/11_processed/` and reused during training.

---

### Step 2: Training and evaluation

**Entrypoint:**

* `src/main.py`

Typical usage:

```bash
cd src
python main.py --config ../configs/args.toml
cd ..
```

Outputs (by default) are written under:

* `runs/pocket_coverage_001/`

This includes:

* training logs
* model checkpoints
* evaluation metrics

---

### Runtime note (first epoch)

> **Note:** The first training epoch may be **significantly slower** than subsequent epochs.

This is expected behavior. During the first epoch, the model will:

* generate and cache PROTAC conformers using RDKit
* store the cached conformers under:

  * `data/10_cache/`

Once cached, conformers are reused in later epochs and future runs, resulting in substantially faster training.

---

### Related source files

* `src/data_prepare.py` : dataset preparation and split
* `src/dataset_protac.py` : dataset definition
* `src/data_loaders.py` : PyTorch data loaders
* `src/model_protac.py` : Pocket-PROTACs model
* `src/rdkit_conformer.py` : PROTAC conformer generation and caching
* `src/utils_config.py` : configuration parsing and experiment utilities

---

## Case Study / Visualization

Case study entrypoint (configure paths at the top of `src/case.py`; use a checkpoint trained with the current architecture):

* `src/case.py`

Example:

```bash
cd src
python case.py
cd ..
```

Related case assets are stored under:

* `assets/case_01_idx840_cid1840_P35348_Q96SW2/`

---

## Citation

If you use this work, please cite:

```bibtex
% TODO: add BibTeX after publication / preprint
```

---