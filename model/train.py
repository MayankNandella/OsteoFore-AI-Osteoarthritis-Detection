"""
Train gait-based OA risk classifier on extracted pose sequences.

Uses a subject-level train / val / test split (no subject appears in more than
one split). Validation picks the best checkpoint; test is evaluated once at end.

Run:
    venv\\Scripts\\python train.py
    venv\\Scripts\\python train.py --epochs 30 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (
    CHECKPOINT_DIR,
    CHECKPOINT_PATH,
    CLASS_LABELS,
    CLASS_NAMES,
    MANIFEST_PATH,
    NUM_CLASSES,
    RANDOM_SEED,
    SPLIT_PATH,
    TEST_SUBJECT_RATIO,
    VAL_SUBJECT_RATIO,
)
from src.dataset import PoseSequenceDataset, load_manifest_rows
from src.model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_weights(samples: list[dict], device: torch.device) -> torch.Tensor:
    counts = Counter(s["label_idx"] for s in samples)
    n = len(samples)
    weights = [n / (NUM_CLASSES * max(counts.get(i, 1), 1)) for i in range(NUM_CLASSES)]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _group_split(
    rows: list[dict], test_size: float, seed: int
) -> tuple[list[dict], list[dict]]:
    subjects = np.array([r["subject_id"] for r in rows])
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    left_idx, right_idx = next(splitter.split(rows, groups=subjects))
    left = [rows[i] for i in left_idx]
    right = [rows[i] for i in right_idx]
    return left, right


def split_by_subject_three_way(
    rows: list[dict],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split videos into train / val / test by subject_id (no leakage)."""
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be less than 1.0")

    subjects = {r["subject_id"] for r in rows}
    if len(subjects) < 3:
        n = len(rows)
        n_test = max(1, int(n * test_ratio))
        n_val = max(1, int(n * val_ratio))
        n_train = max(1, n - n_test - n_val)
        train = rows[:n_train]
        val = rows[n_train : n_train + n_val]
        test = rows[n_train + n_val :]
        return train, val, test

    train_val_rows, test_rows = _group_split(rows, test_ratio, seed)
    val_fraction = val_ratio / (1.0 - test_ratio)
    train_rows, val_rows = _group_split(train_val_rows, val_fraction, seed)

    if not train_rows or not val_rows or not test_rows:
        raise RuntimeError("Subject split produced an empty partition.")

    return train_rows, val_rows, test_rows


def save_subject_split(
    split_path: Path,
    train_rows: list[dict],
    val_rows: list[dict],
    test_rows: list[dict],
    seed: int,
    val_ratio: float,
    test_ratio: float,
) -> None:
    payload = {
        "seed": seed,
        "val_subject_ratio": val_ratio,
        "test_subject_ratio": test_ratio,
        "train_subjects": sorted({r["subject_id"] for r in train_rows}),
        "val_subjects": sorted({r["subject_id"] for r in val_rows}),
        "test_subjects": sorted({r["subject_id"] for r in test_rows}),
        "train_videos": len(train_rows),
        "val_videos": len(val_rows),
        "test_videos": len(test_rows),
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def print_split_summary(
    train_rows: list[dict], val_rows: list[dict], test_rows: list[dict]
) -> None:
    def _line(name: str, rows: list[dict]) -> str:
        labels = Counter(r["label"] for r in rows)
        subjects = len({r["subject_id"] for r in rows})
        label_str = ", ".join(f"{k}:{v}" for k, v in sorted(labels.items()))
        return (
            f"{name:5s}: {len(rows):3d} videos | {subjects:2d} subjects | {label_str}"
        )

    print(_line("Train", train_rows))
    print(_line("Val  ", val_rows))
    print(_line("Test ", test_rows))


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, list[int], list[int]]:
    model.eval()
    correct = 0
    total = 0
    y_true, y_pred = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        y_true.extend(y.cpu().tolist())
        y_pred.extend(pred.cpu().tolist())
    return correct / max(total, 1), y_true, y_pred


def print_classification_report(y_true: list[int], y_pred: list[int], title: str) -> None:
    target_names = [CLASS_LABELS[c] for c in CLASS_NAMES]
    print(f"\n{title}")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=target_names,
            zero_division=0,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--split-path", type=Path, default=SPLIT_PATH)
    args = parser.parse_args()

    if not args.manifest.exists():
        print(
            f"Manifest not found: {args.manifest}\n"
            "Run extract_poses.py first.",
            file=sys.stderr,
        )
        return 1

    set_seed(RANDOM_SEED)
    rows = load_manifest_rows(args.manifest)
    train_rows, val_rows, test_rows = split_by_subject_three_way(
        rows, VAL_SUBJECT_RATIO, TEST_SUBJECT_RATIO, RANDOM_SEED
    )
    save_subject_split(
        args.split_path,
        train_rows,
        val_rows,
        test_rows,
        RANDOM_SEED,
        VAL_SUBJECT_RATIO,
        TEST_SUBJECT_RATIO,
    )

    print(f"Total samples: {len(rows)} (subject-level split)")
    print_split_summary(train_rows, val_rows, test_rows)
    print(f"Split saved to: {args.split_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = PoseSequenceDataset(train_rows)
    val_ds = PoseSequenceDataset(val_rows)
    test_ds = PoseSequenceDataset(test_rows)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = build_model(hidden_dim=args.hidden_dim).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_rows, device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0
    best_val_true: list[int] = []
    best_val_pred: list[int] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        n = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * y.size(0)
            n += y.size(0)
            pbar.set_postfix(loss=f"{running / n:.4f}")

        acc, y_true, y_pred = evaluate(model, val_loader, device)
        print(f"  val accuracy: {acc:.3f}")
        if acc >= best_acc:
            best_acc = acc
            best_val_true, best_val_pred = y_true, y_pred
            meta = {
                "class_names": list(CLASS_NAMES),
                "class_labels": CLASS_LABELS,
                "val_acc": acc,
                "hidden_dim": args.hidden_dim,
                "split_path": str(args.split_path),
            }
            torch.save(
                {"state_dict": model.state_dict(), "meta": meta},
                CHECKPOINT_PATH,
            )
            print(f"  saved {CHECKPOINT_PATH}")

    print(f"\nBest validation accuracy: {best_acc:.3f}")
    print_classification_report(best_val_true, best_val_pred, "Validation report (best checkpoint)")

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_acc, test_true, test_pred = evaluate(model, test_loader, device)
    print(f"\nTest accuracy (held-out subjects): {test_acc:.3f}")
    print_classification_report(test_true, test_pred, "Test report (held-out subjects)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
