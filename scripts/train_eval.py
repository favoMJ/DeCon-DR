import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.nn import functional as F

from decondr.calibration import evaluate_triage
from decondr.losses import coral_loss, joint_ordinal_loss, masked_mean
from decondr.ovla import build_grade_anchors
from decondr.sgmd import DeConDRHead


def load_pack(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def to_tensors(pack: dict, mu: np.ndarray, sd: np.ndarray, device: torch.device):
    op = (pack["op"] - mu) / sd
    arrs = [
        pack["cc"][:, 0] if pack["cc"].ndim == 3 else pack["cc"],
        pack["gm"][:, 0] if pack["gm"].ndim == 3 else pack["gm"],
        pack["lm"][:, 0] if pack["lm"].ndim == 3 else pack["lm"],
        op[:, 0] if op.ndim == 3 else op,
        pack["qc"],
        pack["qm"],
    ]
    return [torch.from_numpy(np.asarray(a, dtype=np.float32)).to(device) for a in arrs]


def pad_folds(indices_list, device: torch.device):
    n_max = max(len(t) for t in indices_list)
    mask = torch.arange(n_max, device=device)[None, :] < torch.tensor([len(t) for t in indices_list], device=device)[:, None]
    padded = torch.stack([F.pad(t, (0, n_max - len(t))) for t in indices_list])
    return padded, mask.float()


def make_splits(y: np.ndarray, groups: np.ndarray, seed: int, n_splits: int = 5):
    if len(np.unique(groups)) == len(groups):
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    else:
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    return list(cv.split(y, y, groups))


def point_metrics(y: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(1)
    return {
        "acc": float(accuracy_score(y, pred) * 100.0),
        "macro_f1": float(f1_score(y, pred, labels=np.arange(5), average="macro", zero_division=0) * 100.0),
        "qwk": float(cohen_kappa_score(y, pred, labels=np.arange(5), weights="quadratic")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-npz", type=Path, required=True)
    ap.add_argument("--cal-npz", type=Path, required=True)
    ap.add_argument("--test-npz", type=Path, required=True)
    ap.add_argument("--unlab-npz", type=Path, default=None)
    ap.add_argument("--concepts", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gamma", type=float, default=1.75)
    ap.add_argument("--severity-weight", type=int, default=3)
    ap.add_argument("--budget", type=float, default=0.10)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    fit, cal, test = load_pack(args.fit_npz), load_pack(args.cal_npz), load_pack(args.test_npz)
    unlab = load_pack(args.unlab_npz) if args.unlab_npz else None

    mu = fit["op"].mean(axis=0, keepdims=True)
    sd = fit["op"].std(axis=0, keepdims=True) + 1e-5
    anchors = build_grade_anchors(np.load(args.concepts))
    splits = make_splits(fit["y"], fit.get("group", np.arange(len(fit["y"]))), args.seed)
    n_fold = len(splits)

    net = DeConDRHead(n_fold, anchors, op_dim=fit["op"].shape[-1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    x_fit = to_tensors(fit, mu, sd, device)
    y_fit = torch.from_numpy(fit["y"]).long().to(device)
    tr_idx = [torch.as_tensor(tr, dtype=torch.long, device=device) for tr, _ in splits]
    va_idx, va_mask = pad_folds([torch.as_tensor(va, dtype=torch.long, device=device) for _, va in splits], device)
    x_val = [a[va_idx] for a in x_fit]
    y_val = y_fit[va_idx]

    x_unlab = to_tensors(unlab, mu, sd, device) if unlab is not None else None
    n_tgt = len(x_unlab[0]) if x_unlab is not None else 0
    w_mom = (2.0 + 2.0 * n_tgt / (n_tgt + 2000.0)) if x_unlab is not None else 0.0

    best_ce = torch.full((n_fold,), float("inf"), device=device)
    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    for ep in range(args.epochs):
        net.train()
        idx, mask = pad_folds([a[torch.randperm(len(a), device=device)] for a in tr_idx], device)
        chunks = math.ceil(idx.size(1) / 128)
        for ii, m in zip(idx.chunk(chunks, 1), mask.chunk(chunks, 1)):
            yb = y_fit[ii]
            lg, z, zn, pn, h_les, _, ha, h_ov = net(*(a[ii] for a in x_fit), return_all=True)
            loss = joint_ordinal_loss(lg, zn, pn, yb, m)
            if x_unlab is not None:
                b_cur = ii.size(1)
                if n_tgt >= b_cur:
                    ti = torch.rand(n_fold, n_tgt, device=device).argsort(1)[:, :b_cur]
                else:
                    ti = torch.randint(0, n_tgt, (n_fold, b_cur), device=device)
                _, zt, _, _, _, style, _, _ = net(*(a[ti] for a in x_unlab), return_all=True)
                loss = loss + w_mom * coral_loss(z, zt, m)
                if ep >= 3:
                    eta = torch.empty((n_fold, ii.size(1), 1), device=device).uniform_(0.10, 0.35)
                    cf = net.fuse_from_lesion(ha, h_les + eta * style.detach(), h_ov)[0]
                    kl = F.kl_div(cf.log_softmax(-1), lg.softmax(-1).detach(), reduction="none").sum(-1)
                    ce_cf = F.cross_entropy(cf.transpose(1, 2), yb, reduction="none")
                    loss = loss + 0.125 * masked_mean(kl + ce_cf, m)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            val_ce = masked_mean(F.cross_entropy(net(*x_val).transpose(1, 2), y_val, reduction="none"), va_mask)
            better = val_ce < best_ce
            if better.any():
                for k, v in net.state_dict().items():
                    best_state[k][better] = v[better]
                best_ce = torch.minimum(best_ce, val_ce)

    net.load_state_dict(best_state)
    net.eval()

    @torch.inference_mode()
    def predict(pack):
        vals = to_tensors(pack, mu, sd, device)
        out = []
        for i in range(0, len(vals[0]), 256):
            batch = [a[i : i + 256].unsqueeze(0).expand(n_fold, *a[i : i + 256].shape) for a in vals]
            out.append(net(*batch).mean(0).cpu())
        return torch.cat(out).softmax(-1).numpy()

    p_cal, p_test = predict(cal), predict(test)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "predictions.npz", p_cal=p_cal, y_cal=cal["y"], p_test=p_test, y_test=test["y"])
    summary = {
        "point": point_metrics(test["y"], p_test),
        "triage": evaluate_triage(
            p_cal, cal["y"], p_test, test["y"],
            gamma=args.gamma, severity_weight=args.severity_weight, budget=args.budget,
        ),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
