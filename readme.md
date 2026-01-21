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
````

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

> Recommended: run scripts from the repository root, so relative paths remain consistent.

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
python data/01_raw/find_uniprot.py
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
python data/02_uniprot/find_pdb.py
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
python data/03_pockets_pdbe/find_pockets.py
```

---

### 04_pockets_p2rank — Pocket prediction using P2Rank

**Goal:** predict pockets with P2Rank for structures lacking reliable PDBe pocket annotations.

Pocket prediction is performed using P2Rank, a structure-based pocket detection tool.

Tool repository:
https://github.com/rdk/p2rank

Files / scripts:

* `data/04_pockets_p2rank/run_p2rank.py` : run P2Rank
* `data/04_pockets_p2rank/parse_p2rank.py` : parse results into CSV
* outputs:

  * `p2rank_out/`
  * `p2rank_pockets.csv`
  * `p2rank_pocket_residues.csv`

Run:

```bash
python data/04_pockets_p2rank/run_p2rank.py
python data/04_pockets_p2rank/parse_p2rank.py
```

---

### 05_select — Select / filter pockets for downstream usage

**Goal:** choose the final pocket candidates used for training.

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
python data/05_select/select_pockets.py
python data/05_select/select_p2rank_pockets.py
```

---

### 06_merge — Merge PDBe & P2Rank pockets

**Goal:** merge pocket sources into a unified final pocket annotation.

Files / scripts:

* `data/06_merge/merge_pdbe_p2rank_pockets.py`
* outputs:

  * `final_pockets.csv`
  * `final_pocket_residues.csv`
  * `uniprot_best_pdb.csv` (merged copy)

Run:

```bash
python data/06_merge/merge_pdbe_p2rank_pockets.py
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
python data/07_mask/build_uniprot_pocket_mask.py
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
python data/08_supplementation/cache_structures.py
python data/08_supplementation/augment_pocket_features.py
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
python data/09_esm/embed_from_csv_esms.py
python data/09_esm/make_index.py
```

---

## Training & Evaluation

Before training, the dataset must be **prepared and split** according to the configuration file.
Training and evaluation are then performed using the main entrypoint.

---

### Step 1: Data preparation and split

**Entrypoint:**

* `src/data_prepare.py`

This step performs:

* dataset loading
* molecule-disjoint (and optional cold-start) splitting
* construction of training / validation / test sets

The splitting strategy and related options (e.g., random seed, split ratio, cold-start setting) are specified in the corresponding **`.toml` configuration file**.

Run:

```bash
python src/data_prepare.py --config configs/your_config.toml
```

> **Important:** This step must be executed **before** running `main.py`.
> The processed datasets will be saved under `data/11_processed/` and reused during training.

---

### Step 2: Training and evaluation

**Entrypoint:**

* `src/main.py`

Typical usage:

```bash
python src/main.py --config configs/your_config.toml
```

Outputs (by default) are written under:

* `runs/`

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

Case study entrypoint:

* `src/case.py`

Example:

```bash
python src/case.py --config configs/your_case_config.toml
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