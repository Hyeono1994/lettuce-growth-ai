"""Single-class (0: lettuce) YOLO-Seg training and isolated holdout test evaluation.

Rules enforced by this script:
- Training and best-checkpoint selection use ONLY 1st-season train/val splits.
- 2nd-season holdout test evaluation is strictly separated behind --eval-test,
  runs once on a fixed checkpoint, and refuses to overwrite an existing test report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def validate_dataset_yaml(data_yaml: Path) -> tuple[dict, Path]:
    """Validate single-class data.yaml and verify 2nd season is never in train/val."""
    yaml_path = Path(data_yaml).resolve()
    if not yaml_path.is_file():
        raise ValueError(f"data.yaml not found: {yaml_path}")
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("data.yaml must be a YAML mapping")
    names = cfg.get("names")
    if isinstance(names, list):
        names = dict(enumerate(names))
    if cfg.get("nc") != 1 or names != {0: "lettuce"}:
        raise ValueError(f"single-class dataset (nc=1, 0: lettuce) required; got nc={cfg.get('nc')}, names={names}")

    base = Path(cfg.get("path", "."))
    root = base.resolve() if base.is_absolute() else (yaml_path.parent / base).resolve()

    for split_name in ("train", "val"):
        rel = cfg.get(split_name)
        if not rel:
            raise ValueError(f"missing {split_name} path in data.yaml")
        split_dir = (root / rel).resolve()
        if not split_dir.is_dir():
            raise ValueError(f"{split_name} directory not found: {split_dir}")
        leaked = [p for p in split_dir.rglob("*") if p.is_file() and "2nd" in p.relative_to(split_dir).parts]
        if leaked:
            raise ValueError(f"2nd-season files leaked into {split_name}: {len(leaked)} files")

    summary_path = root / "split_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        integrity = summary.get("integrity", {})
        if integrity.get("second_season_in_train_or_val") is not False:
            raise ValueError("split_summary.json reports 2nd season in train/val")
        if integrity.get("train_val_date_overlap", 1) != 0:
            raise ValueError("split_summary.json reports train/val date overlap")

    return cfg, root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/yolo_single_class/data.yaml", help="Path to single-class data.yaml")
    parser.add_argument("--model", default="yolo11s-seg.pt", help="Base YOLO-Seg weights (default: yolo11s-seg.pt)")
    parser.add_argument("--imgsz", type=int, default=1024, help="Input image size (default: 1024)")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--device", default="0", help="CUDA device id or 'cpu' (default: 0)")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers (default: 0 for Windows stability)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--project", default="runs/yolo_seg", help="Output project directory (Git-ignored)")
    parser.add_argument("--name", default="lettuce_seg", help="Run name under project directory")
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="Run ONE-TIME holdout evaluation on 2nd-season test split only (no training)",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Fixed checkpoint path for --eval-test (e.g. runs/yolo_seg/lettuce_seg/weights/best.pt)",
    )
    return parser


def run_train(args: argparse.Namespace) -> dict:
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32:
        raise ValueError("epochs, batch, and imgsz must be positive")
    data_yaml = Path(args.data).resolve()
    validate_dataset_yaml(data_yaml)

    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.train(
        data=str(data_yaml),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=False,
    )
    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    summary = {
        "mode": "train_first_season_only",
        "second_season_test_evaluated": False,
        "model": args.model,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "device": args.device,
        "save_dir": str(save_dir),
        "best_weights_exists": best_pt.is_file(),
        "last_weights_exists": last_pt.is_file(),
    }
    (save_dir / "train-protocol.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def run_eval_test(args: argparse.Namespace) -> dict:
    if not args.weights:
        raise ValueError("--eval-test requires explicit --weights path to a frozen checkpoint")
    weights_path = Path(args.weights).resolve()
    if not weights_path.is_file():
        raise ValueError(f"checkpoint not found: {weights_path}")

    data_yaml = Path(args.data).resolve()
    cfg, root = validate_dataset_yaml(data_yaml)
    test_rel = cfg.get("test")
    if not test_rel or not (root / test_rel).is_dir():
        raise ValueError("holdout test directory missing in data.yaml")

    report_dir = Path(args.project).resolve() / f"{args.name}_holdout_test"
    report_file = report_dir / "test-eval-metrics.json"
    if report_file.exists():
        raise ValueError(
            f"holdout test evaluation already exists ({report_file}); "
            "do not re-run or tune on 2nd-season test split"
        )

    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(Path(args.project).resolve()),
        name=f"{args.name}_holdout_test",
        exist_ok=False,
    )
    save_dir = Path(metrics.save_dir)
    payload = {
        "mode": "holdout_second_season_test_once",
        "weights": str(weights_path),
        "imgsz": args.imgsz,
        "box_map50": float(metrics.box.map50),
        "box_map50_95": float(metrics.box.map),
        "mask_map50": float(metrics.seg.map50),
        "mask_map50_95": float(metrics.seg.map),
        "warning": "2nd-season holdout test evaluated; do not tune model/hyperparameters using this result.",
    }
    (save_dir / "test-eval-metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.eval_test:
        run_eval_test(args)
    else:
        run_train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
