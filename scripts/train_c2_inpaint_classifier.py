#!/usr/bin/env python
"""Train the C2 interim diffusion-inpainting classifier (ROADMAP C2).

User-authorized decision (2026-07-14, docs/audit/ROADMAP.md): train a lean
CNN on B2's existing classical `inpaint` family (`cv2.INPAINT_TELEA`) rather
than downloading a diffusion model to generate real diffusion-inpainted
training data on this machine (CLAUDE.md §0/§7: no new weights/GPU download
in this environment). This is explicitly an INTERIM PROXY: TELEA inpainting
artifacts (blur/smear from a classical exemplar-based fill) are not the same
signal as real diffusion-model inpainting (Photoshop Generative Fill, Gemini,
Stable Diffusion), so the classifier may not transfer to real AI-inpainted
documents. A follow-on data request to the training partner (real
diffusion-inpainted images, generated on their unconstrained 4060) is the
planned path to close that gap — see ROADMAP.md's C2 decision note. This
script's checkpoint is meant to be re-trained on that data once it lands,
with zero changes to this script beyond the corpus source.

Data: eval_results/locked_benchmark/fit_pool.json entries with
family in {"inpaint", "authentic"} — 87 forged (53 png + 34 jpeg) + 347
authentic (132 png + 215 jpeg) at the time this was written. Disjoint from
the locked benchmark BY CONSTRUCTION (fit_pool.json's whole purpose) and
verified again here via scripts/benchmark_guard.py, mirroring the same
governance rule this repo holds the training partner to
(training/CLAUDE.md rule 1) -- it applies to this script too.

Split: 80/20 train/val, stratified by (label, format) so both splits see
both formats and both classes proportionally. No test-time use of the locked
benchmark during training OR model selection (early stopping watches val AUC
on the fit-pool val split only) -- the locked benchmark is reserved entirely
for the post-hoc A/B this checkpoint must pass before earning fusion weight
(governance rule 2), evaluated separately by
scripts/eval_c2_inpaint_classifier.py.

Usage:
  .venv/bin/python scripts/train_c2_inpaint_classifier.py \
      [--epochs 40] [--batch-size 16] [--seed 20260715] \
      [--output src/fdp/models/weights/c2_inpaint/checkpoint.pth]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIT_POOL = REPO / "eval_results" / "locked_benchmark" / "fit_pool.json"
DEFAULT_OUTPUT = REPO / "src" / "fdp" / "models" / "weights" / "c2_inpaint" / "checkpoint.pth"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))


def _load_entries() -> tuple[list[dict], Path]:
    pool = json.loads(FIT_POOL.read_text())
    root = Path(pool["dataset_root"]).expanduser()
    entries = [e for e in pool["entries"] if e["family"] in ("inpaint", "authentic")]

    from benchmark_guard import assert_fit_pool_disjoint  # noqa: E402

    assert_fit_pool_disjoint(entries, context="train_c2_inpaint_classifier")
    return entries, root


def _stratified_split(entries: list[dict], val_frac: float, seed: int
                       ) -> tuple[list[dict], list[dict]]:
    import random

    rng = random.Random(seed)
    groups: dict[tuple[str, str], list[dict]] = {}
    for e in entries:
        groups.setdefault((e["family"], e["format"]), []).append(e)

    train: list[dict] = []
    val: list[dict] = []
    for key, group in groups.items():
        group = list(group)
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val_frac))
        val.extend(group[:n_val])
        train.extend(group[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def _make_dataset(entries: list[dict], root: Path, train: bool):
    import cv2
    import numpy as np
    import torch
    from torch.utils.data import Dataset

    from fdp.models.c2_net import preprocess_rgb

    class _Ds(Dataset):
        def __len__(self) -> int:
            return len(entries)

        def __getitem__(self, idx: int):
            e = entries[idx]
            path = root / e["path"]
            img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                # Corrupt/unreadable file in the corpus -- skip via a zero
                # image rather than crashing an epoch; extremely rare.
                img_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
            else:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                if train:
                    img_rgb = _augment(img_rgb)
            tensor = preprocess_rgb(img_rgb)
            label = 1.0 if e["family"] == "inpaint" else 0.0
            return tensor, torch.tensor(label, dtype=torch.float32)

    def _augment(img: "np.ndarray") -> "np.ndarray":
        if rng_aug.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1, :])
        if rng_aug.random() < 0.5:
            img = np.ascontiguousarray(img[::-1, :, :])
        if rng_aug.random() < 0.3:
            angle = rng_aug.uniform(-10, 10)
            h, w = img.shape[:2]
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)
        if rng_aug.random() < 0.3:
            jitter = rng_aug.uniform(0.85, 1.15)
            img = np.clip(img.astype(np.float32) * jitter, 0, 255).astype(np.uint8)
        return img

    rng_aug = np.random.default_rng(20260715)
    return _Ds()


def _auc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return float("nan")
    both = sorted((v, 1) for v in pos) + sorted((v, 0) for v in neg)
    both.sort(key=lambda t: t[0])
    ranks: dict[int, float] = {}
    i = 0
    while i < len(both):
        j = i
        while j < len(both) and both[j][0] == both[i][0]:
            j += 1
        avg_rank = (i + j + 1) / 2
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    rank_sum_pos = sum(ranks[k] for k, (_, lbl) in enumerate(both) if lbl == 1)
    n_pos, n_neg = len(pos), len(neg)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2
    return u / (n_pos * n_neg)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=20260715)
    ap.add_argument("--patience", type=int, default=8,
                     help="early-stop patience on val AUC (epochs with no improvement)")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader

    from fdp.models.c2_net import build_model

    torch.manual_seed(args.seed)

    entries, root = _load_entries()
    train_entries, val_entries = _stratified_split(entries, args.val_frac, args.seed)
    n_train_pos = sum(1 for e in train_entries if e["family"] == "inpaint")
    n_val_pos = sum(1 for e in val_entries if e["family"] == "inpaint")
    print(f"train: {len(train_entries)} ({n_train_pos} forged, "
          f"{len(train_entries) - n_train_pos} authentic)")
    print(f"val:   {len(val_entries)} ({n_val_pos} forged, "
          f"{len(val_entries) - n_val_pos} authentic)")

    train_ds = _make_dataset(train_entries, root, train=True)
    val_ds = _make_dataset(val_entries, root, train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=0)

    device = "cpu"  # MPS unavailable on this machine (macOS < 14); CPU is fine
    # for a model this small (~1.1M params) on ~430 training images.
    model = build_model().to(device)

    n_pos = sum(1 for e in entries if e["family"] == "inpaint")
    n_neg = len(entries) - n_pos
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                   weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_auc = -1.0
    best_epoch = -1
    epochs_no_improve = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x).squeeze(1)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_ds)
        scheduler.step()

        model.eval()
        val_scores: list[float] = []
        val_labels: list[int] = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                logits = model(x).squeeze(1)
                probs = torch.sigmoid(logits).cpu().tolist()
                val_scores.extend(probs)
                val_labels.extend(y.tolist())
        val_auc = _auc(val_scores, val_labels)

        print(f"epoch {epoch + 1:3d}/{args.epochs}  train_loss={train_loss:.4f}  "
              f"val_auc={val_auc:.4f}  ({time.time() - t0:.0f}s)")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch + 1
            epochs_no_improve = 0
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(),
                        "epoch": best_epoch, "val_auc": best_val_auc}, args.output)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"early stopping at epoch {epoch + 1} "
                      f"(no val_auc improvement for {args.patience} epochs)")
                break

    print(f"\nbest val_auc={best_val_auc:.4f} at epoch {best_epoch} -> {args.output}")

    try:
        checkpoint_rel = str(args.output.relative_to(REPO))
    except ValueError:
        checkpoint_rel = str(args.output)

    spec = {
        "model": "C2 interim diffusion-inpainting classifier",
        "architecture": "4-block from-scratch CNN, ~1.1M params (fdp.models.c2_net.build_model)",
        "checkpoint_file": checkpoint_rel,
        "training_data": {
            "corpus_sources": ["b2_synthetic_claims (fit-pool subset)",
                                "synthetic_png_forgeries (fit-pool subset)"],
            "family": "inpaint (cv2.INPAINT_TELEA, classical -- NOT real diffusion)",
            "n_train": len(train_entries), "n_val": len(val_entries),
            "n_forged_total": n_pos, "n_authentic_total": n_neg,
            "seed": args.seed,
            "blocklist_checked": True,
            "blocklist_check_result": "OK: assert_fit_pool_disjoint() passed, "
                                       "zero overlap with locked_benchmark/manifest.json",
        },
        "training_config": {
            "epochs_run": epoch + 1, "epochs_configured": args.epochs,
            "batch_size": args.batch_size, "lr": args.lr,
            "weight_decay": args.weight_decay, "optimizer": "AdamW",
            "lr_schedule": "CosineAnnealingLR", "loss": "BCEWithLogitsLoss (pos_weight balanced)",
            "device": device, "early_stop_patience": args.patience,
        },
        "val_metrics": {"val_auc": round(best_val_auc, 4), "best_epoch": best_epoch},
        "known_limitation": (
            "Trained on classical cv2.INPAINT_TELEA artifacts, not real diffusion "
            "output (Photoshop Generative Fill / Stable Diffusion / Gemini). May not "
            "transfer to real AI-inpainted documents -- explicitly an interim proxy "
            "per ROADMAP.md's C2 decision. Real-diffusion training data is a planned "
            "follow-on request to the training partner."
        ),
    }
    spec_path = args.output.with_suffix(".spec.json")
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    print(f"wrote {spec_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
