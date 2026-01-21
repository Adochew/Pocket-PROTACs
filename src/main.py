import os
import json
import argparse
from typing import Dict, Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from utils_config import load_toml
from data_loaders import build_loaders
from model_protac import ProtacFullModel


# -------------------------
# utils
# -------------------------
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy()

def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        from sklearn.metrics import roc_auc_score
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")

def compute_metrics_binary(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    y_true = y_true.astype(np.int64)
    y_pred = (y_score >= threshold).astype(np.int64)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    acc = (tp + tn) / max(1, (tp + tn + fp + fn))
    pre = tp / max(1, (tp + fp))
    rec = tp / max(1, (tp + fn))
    f1 = 2 * pre * rec / max(1e-12, (pre + rec))
    auc = safe_auc(y_true, y_score)

    return {
        "auc": float(auc),
        "acc": float(acc),
        "pre": float(pre),
        "rec": float(rec),
        "f1": float(f1),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }

def find_best_threshold_by_f1(
    y_true: np.ndarray,
    y_score: np.ndarray,
    grid_n: int = 19,
    thr_min: float = 0.05,
    thr_max: float = 0.95
) -> Tuple[float, float]:
    best_thr = 0.5
    best_f1 = -1.0
    if y_true.size == 0:
        return best_thr, best_f1
    thrs = np.linspace(thr_min, thr_max, max(3, int(grid_n)))
    for thr in thrs:
        m = compute_metrics_binary(y_true, y_score, threshold=float(thr))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thr = float(thr)
    return best_thr, best_f1

def save_checkpoint(
    path: str,
    model: nn.Module,
    optim: torch.optim.Optimizer,
    epoch: int,
    best_score: float,
    cfg: dict,
    best_thr: Optional[float] = None
):
    ckpt = {
        "epoch": int(epoch),
        "best_score": float(best_score),
        "best_thr": None if best_thr is None else float(best_thr),
        "model_state": model.state_dict(),
        "optim_state": optim.state_dict(),
        "cfg": cfg,
    }
    torch.save(ckpt, path)


# -------------------------
# loss
# -------------------------
def ramp01(epoch: int, warmup_epochs: int) -> float:
    warmup_epochs = int(warmup_epochs)
    if warmup_epochs <= 1:
        return 1.0
    t = (epoch - 1) / float(warmup_epochs - 1)
    return float(np.clip(t, 0.0, 1.0))

def scheduled_total_loss(
    losses: Dict[str, torch.Tensor],
    model: nn.Module,
    epoch: int,
    align_warmup_epochs: int,
    evid_warmup_epochs: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:

    L_cls = losses["L_cls"]
    L_align = losses["L_align"]
    L_evid = losses["L_evid"]

    lam_align = float(getattr(model, "lambda_align", 0.0))
    lam_evid = float(getattr(model, "lambda_evid", 0.0))

    s_align = ramp01(epoch, align_warmup_epochs) if lam_align != 0.0 else 0.0
    s_evid  = ramp01(epoch, evid_warmup_epochs)  if lam_evid  != 0.0 else 0.0

    w_align = lam_align * s_align
    w_evid  = lam_evid  * s_evid

    L = L_cls + (w_align * L_align) + (w_evid * L_evid)

    meta = {
        "lam_align": lam_align,
        "lam_evid": lam_evid,
        "s_align": float(s_align),
        "s_evid": float(s_evid),
        "w_align": float(w_align),
        "w_evid": float(w_evid),
    }
    return L, meta


# -------------------------
# eval / train loops
# -------------------------
@torch.no_grad()
def run_eval_collect(
    model: nn.Module,
    loader,
    device: torch.device,
    epoch: int,
    align_warmup_epochs: int,
    evid_warmup_epochs: int,
) -> Dict[str, Any]:

    model.eval()
    y_all, p_all = [], []
    loss_sum = 0.0
    n_batches = 0
    last_meta = None

    for batch in loader:
        y = batch["y"].to(device)  # [B,1]
        _, logits, aux = model(batch)

        raw_losses = model.compute_losses(logits, y, aux)
        L, meta = scheduled_total_loss(
            raw_losses, model, epoch,
            align_warmup_epochs=align_warmup_epochs,
            evid_warmup_epochs=evid_warmup_epochs,
        )

        loss_sum += float(L.item())
        n_batches += 1
        last_meta = meta

        y_all.append(to_numpy(y.view(-1)))
        p_all.append(to_numpy(torch.sigmoid(logits).view(-1)))

    y_true = np.concatenate(y_all, axis=0) if len(y_all) else np.array([], dtype=np.float32)
    y_score = np.concatenate(p_all, axis=0) if len(p_all) else np.array([], dtype=np.float32)

    out = {
        "loss": loss_sum / max(1, n_batches),
        "y_true": y_true,
        "y_score": y_score,
    }
    if last_meta is not None:
        out["loss_meta"] = last_meta
    return out

def summarize_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Dict[str, float]:
    return compute_metrics_binary(y_true, y_score, threshold=threshold)

def run_train_one_epoch(
    model: nn.Module,
    loader,
    optim,
    device: torch.device,
    epoch: int,
    log_every: int,
    grad_clip: float,
    align_warmup_epochs: int,
    evid_warmup_epochs: int,
) -> Dict[str, float]:

    model.train()
    loss_sum = 0.0
    n_batches = 0

    cls_sum = 0.0
    align_sum = 0.0
    evid_sum = 0.0

    last_meta = None

    for step, batch in enumerate(loader, start=1):
        y = batch["y"].to(device)
        optim.zero_grad(set_to_none=True)

        _, logits, aux = model(batch)
        raw_losses = model.compute_losses(logits, y, aux)
        loss, meta = scheduled_total_loss(
            raw_losses, model, epoch,
            align_warmup_epochs=align_warmup_epochs,
            evid_warmup_epochs=evid_warmup_epochs,
        )

        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optim.step()

        loss_sum += float(loss.item())
        n_batches += 1
        last_meta = meta

        cls_sum += float(raw_losses["L_cls"].item())
        align_sum += float(raw_losses["L_align"].item())
        evid_sum += float(raw_losses["L_evid"].item())

        if log_every > 0 and (step % log_every == 0):
            print(f"  [epoch {epoch:03d}] step {step:04d} | loss {loss.item():.4f}")

    out = {
        "loss": loss_sum / max(1, n_batches),
        "L_cls": cls_sum / max(1, n_batches),
        "L_align": align_sum / max(1, n_batches),
        "L_evid": evid_sum / max(1, n_batches),
    }
    if last_meta is not None:
        out.update({f"train_{k}": float(v) for k, v in last_meta.items()})
    return out


# -------------------------
# main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="../configs/args.toml")
    ap.add_argument("--profile", type=str, default="windows")
    args = ap.parse_args()

    profile = None if args.profile in ("", "none", "default") else args.profile
    cfg = load_toml(args.config, profile=profile)

    seed = int(cfg.get("project", {}).get("seed", 2025))
    set_seed(seed)

    dev_str = str(cfg.get("project", {}).get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    device = torch.device(dev_str if (dev_str != "cuda" or torch.cuda.is_available()) else "cpu")

    proc_dir = cfg["paths"]["processed_dir"]
    fmt = cfg.get("prepare", {}).get("save_format", "parquet").lower()
    table_path = os.path.join(proc_dir, f"protac_table.{ 'parquet' if fmt=='parquet' else 'csv'}")
    split_path = os.path.join(proc_dir, "splits.json")
    if not os.path.exists(table_path) or not os.path.exists(split_path):
        raise FileNotFoundError(
            f"Missing prepared files.\n"
            f"Expected:\n  {table_path}\n  {split_path}\n"
            f"Please run: python src/data_prepare.py --config {args.config} --profile {args.profile}"
        )

    ds, train_loader, val_loader, test_loader = build_loaders(cfg)
    print(f"[profile] {cfg.get('active_profile')}")
    print(f"[dataset] n={len(ds)} | train={len(train_loader.dataset)} val={len(val_loader.dataset)} test={len(test_loader.dataset)}")
    print(f"[device] {device}")

    model = ProtacFullModel(cfg).to(device)

    tcfg = cfg.get("train", {})
    epochs = int(tcfg.get("epochs", 20))
    lr = float(tcfg.get("lr", 1e-4))
    wd = float(tcfg.get("weight_decay", 1e-4))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    log_every = int(tcfg.get("log_every", 20))

    align_warmup_epochs = int(tcfg.get("align_warmup_epochs", 10))
    evid_warmup_epochs  = int(tcfg.get("evid_warmup_epochs", 20))

    auto_threshold = bool(tcfg.get("auto_threshold", False))
    fixed_threshold = float(tcfg.get("threshold", 0.5))
    threshold_grid = int(tcfg.get("threshold_grid", 19))

    out_dir = str(tcfg.get("out_dir", "../runs/mvp_run"))
    ensure_dir(out_dir)

    save_best_metric = str(tcfg.get("save_best_metric", "val_auc"))
    if save_best_metric not in ("val_auc", "val_f1", "val_acc", "val_rec", "val_pre"):
        raise ValueError("train.save_best_metric must be one of: val_auc/val_f1/val_acc/val_rec/val_pre")

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    best_score = -1e9
    best_thr = None
    best_path = os.path.join(out_dir, "best.pt")
    last_path = os.path.join(out_dir, "last.pt")
    log_path = os.path.join(out_dir, "log.jsonl")

    with open(os.path.join(out_dir, "cfg_used.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(
        f"[train] epochs={epochs} lr={lr} wd={wd} "
        f"auto_thr={auto_threshold}"
    )
    print(f"[save] out_dir={out_dir} best_metric={save_best_metric}")

    for epoch in range(1, epochs + 1):
        tr_pack = run_train_one_epoch(
            model, train_loader, optim, device,
            epoch=epoch, log_every=log_every,
            grad_clip=grad_clip,
            align_warmup_epochs=align_warmup_epochs,
            evid_warmup_epochs=evid_warmup_epochs,
        )
        tr_loss = tr_pack["loss"]

        val_pack = run_eval_collect(
            model, val_loader, device=device,
            epoch=epoch,
            align_warmup_epochs=align_warmup_epochs,
            evid_warmup_epochs=evid_warmup_epochs,
        )
        y_true, y_score = val_pack["y_true"], val_pack["y_score"]

        if auto_threshold:
            cur_thr, _ = find_best_threshold_by_f1(y_true, y_score, grid_n=threshold_grid)
        else:
            cur_thr = fixed_threshold

        val_m = summarize_metrics(y_true, y_score, threshold=cur_thr)
        val_m["loss"] = float(val_pack["loss"])
        val_m["thr"] = float(cur_thr)

        metric_key = save_best_metric.replace("val_", "")
        cur_score = val_m.get(metric_key, float("nan"))
        if np.isnan(cur_score):
            cur_score = val_m.get("f1", float("-inf"))

        is_best = cur_score > best_score
        if is_best:
            best_score = float(cur_score)
            best_thr = float(cur_thr)
            save_checkpoint(best_path, model, optim, epoch, best_score, cfg, best_thr=best_thr)

        save_checkpoint(last_path, model, optim, epoch, best_score, cfg, best_thr=best_thr)

        rec = {
            "epoch": int(epoch),
            "train": {k: float(v) for k, v in tr_pack.items()},
            "val": {k: float(v) for k, v in val_m.items()},
            "best_score": float(best_score),
            "best_thr": None if best_thr is None else float(best_thr),
            "is_best": bool(is_best),
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        meta_line = ""
        if "loss_meta" in val_pack:
            meta = val_pack["loss_meta"]
            meta_line = f" | w_align={meta['w_align']:.4f} w_evid={meta['w_evid']:.4f}"

        print(
            f"[epoch {epoch:03d}] "
            f"train_loss={tr_loss:.4f} "
            f"val_loss={val_m['loss']:.4f} | "
            f"auc={val_m['auc']:.4f} f1={val_m['f1']:.4f} acc={val_m['acc']:.4f} "
            f"pre={val_m['pre']:.4f} rec={val_m['rec']:.4f} thr={val_m['thr']:.2f}"
            f"{meta_line} "
            f"{'| BEST' if is_best else ''}"
        )

    print("\n[final] evaluating best checkpoint on test set...")
    ckpt = torch.load(best_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    best_epoch = int(ckpt.get("epoch", epochs))
    best_thr_ckpt = ckpt.get("best_thr", None)
    if best_thr_ckpt is not None:
        best_thr_used = float(best_thr_ckpt)
    else:
        best_thr_used = float(fixed_threshold)

    test_pack_best = run_eval_collect(
        model, test_loader, device=device,
        epoch=best_epoch,
        align_warmup_epochs=align_warmup_epochs,
        evid_warmup_epochs=evid_warmup_epochs,
    )

    test_m = summarize_metrics(test_pack_best["y_true"], test_pack_best["y_score"], threshold=best_thr_used)
    test_m["loss"] = float(test_pack_best["loss"])
    test_m["thr"] = float(best_thr_used)

    print(
        f"[test] loss={test_m['loss']:.4f} "
        f"auc={test_m['auc']:.4f} f1={test_m['f1']:.4f} acc={test_m['acc']:.4f} "
        f"pre={test_m['pre']:.4f} rec={test_m['rec']:.4f} thr={test_m['thr']:.2f}"
    )

    with open(os.path.join(out_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({k: float(v) for k, v in test_m.items()}, f, ensure_ascii=False, indent=2)

    print(f"[OK] saved best checkpoint: {best_path}")
    print(f"[OK] saved test metrics: {os.path.join(out_dir, 'test_metrics.json')}")
    print(f"[OK] saved logs: {log_path}")


if __name__ == "__main__":
    main()
