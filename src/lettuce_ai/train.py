"""Local GPU baseline training and separately invoked held-out evaluation."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from .data import digest, write_json
from .training_data import PreparedDataset, collate, load_bundle, unverified_stage_label_sources


def train(args):
    import torch
    import torchvision
    from torch.utils.data import DataLoader
    from torchvision.models.detection import maskrcnn_resnet50_fpn
    from .evaluation import evaluate

    cfg, split_data, sources = load_bundle(args.config)
    binary = cfg.get("training_task") == "lettuce_instance_segmentation"
    if args.check_data:
        # Decode every train/validation mask without allocating a model.
        for part in ("train", "val"):
            ds = PreparedDataset(split_data[part], sources, single_class=binary)
            for index in range(len(ds)):
                ds[index]
        print(json.dumps({"status": "data_preflight_passed", "train": len(split_data["train"]),
                          "val": len(split_data["val"]), "external_test_not_evaluated": True}))
        return
    if not torch.cuda.is_available():
        raise ValueError("CUDA GPU is required for this local training preset")
    if not binary and unverified_stage_label_sources(cfg):
        raise ValueError("date/folder labels are not verified individual growth-stage ground truth; review per-plant labels before more three-stage training")
    if int(cfg["epochs"]) < 1 or int(cfg["batch_size"]) < 1 or cfg["workers"] != 0:
        raise ValueError("epochs/batch_size must be positive; this Windows preset uses workers=0")
    if cfg.get("pretrained_weights") is not None:
        raise ValueError("pretrained weights require a separate provenance/license-reviewed configuration")
    if cfg.get("model_kwargs", {}) != {}:
        raise ValueError("baseline model defaults are fixed for inference compatibility")
    run = Path(cfg["run_dir"])
    if run.exists():
        raise ValueError("run directory already exists; choose a new run id")
    random.seed(int(cfg["seed"]))
    torch.manual_seed(int(cfg["seed"]))
    torch.cuda.manual_seed_all(int(cfg["seed"]))
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False
    dataset = PreparedDataset(split_data["train"], sources, augment=True, single_class=binary)
    val = PreparedDataset(split_data["val"], sources, single_class=binary)
    loader = DataLoader(dataset, batch_size=int(cfg["batch_size"]), shuffle=True,
                        num_workers=0, collate_fn=collate, pin_memory=True)
    # This initial research baseline starts from random initialization.
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2 if binary else 4)
    warm_start = None
    if cfg.get("local_initial_weights"):
        from .model_transfer import collapse_local_stage_head
        if not binary:
            raise ValueError("local head transfer is supported only for binary lettuce segmentation")
        initial = Path(cfg["local_initial_weights"])
        source_card = json.loads(initial.with_suffix(".model-card.json").read_text(encoding="utf-8"))
        if (source_card.get("weights_sha256") != digest(initial) or source_card.get("trained") is not True or
                source_card.get("classes") != {"1": "VG", "2": "HI", "3": "HE"} or
                source_card.get("split_sha256") != digest(Path(cfg["split_file"])) or
                source_card.get("dataset_fingerprints") != cfg["dataset_fingerprints"]):
            raise ValueError("local initial weights do not match the verified pilot data/split")
        source_state = torch.load(initial, map_location="cpu", weights_only=True)
        model.load_state_dict(collapse_local_stage_head(source_state, model.state_dict()), strict=True)
        warm_start = {"weights_sha256": digest(initial), "model_version": source_card["model_version"],
                      "mapping": "old background 0 -> 0; old geometry-dominant head 3 -> lettuce 1",
                      "optimizer_resumed": False}
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=float(cfg["learning_rate"]),
                                momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    if cfg["amp"] and not torch.cuda.is_bf16_supported():
        raise ValueError("optional mixed precision requires BF16 support; use amp=false")
    run.mkdir(parents=True)
    config_hash = digest(Path(args.config))
    split_hash = digest(Path(cfg["split_file"]))
    write_json(run / "config.json", cfg)
    write_json(run / "environment.json", {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                                          "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                                          "split_sha256": split_hash, "config_sha256": config_hash})
    best = -math.inf
    if binary:
        initial_metrics = evaluate(model, val, device, float(cfg["score_threshold"]), float(cfg["iou_threshold"]), class_agnostic=True)
        write_json(run / "initial-validation.json", initial_metrics)
        print(json.dumps({"initial_binary_mask_ap": initial_metrics["mask_ap_50_95"]}), flush=True)
    for epoch in range(1, int(cfg["epochs"]) + 1):
        started = time.perf_counter()
        model.train()
        totals, steps = {}, 0
        torch.cuda.reset_peak_memory_stats()
        for images, targets in loader:
            images = [image.to(device) for image in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            optimizer.zero_grad(set_to_none=True)
            # BF16 avoids FP16 overflow with the randomly initialized mask head.
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bool(cfg["amp"])):
                losses = model(images, targets)
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss; run stopped")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach())
            if steps % 10 == 0 or steps == len(loader):
                print(json.dumps({"epoch": epoch, "step": steps, "total_steps": len(loader),
                                  "loss": round(float(loss.detach()), 4)}), flush=True)
        scheduler.step()
        # Select checkpoints with validation mask AP; never use external test here.
        metrics = evaluate(model, val, device, float(cfg["score_threshold"]), float(cfg["iou_threshold"]), class_agnostic=binary)
        weights = run / "last.pth"
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(state, weights)
        if metrics["mask_ap_50_95"] > best:
            best = metrics["mask_ap_50_95"]
            torch.save(state, run / "best.pth")
            write_json(run / "best-validation.json", metrics)
            write_json(run / "best.model-card.json", {
                "architecture": "torchvision_maskrcnn_resnet50_fpn", "classes": {"1": "lettuce"} if binary else {"1": "VG", "2": "HI", "3": "HE"},
                "training_task": "lettuce_instance_segmentation" if binary else "individual_growth_stage",
                "trained": True, "delivery_license_reviewed": False,
                "weights_sha256": digest(run / "best.pth"), "model_version": f"{run.name}-epoch{epoch}",
                "pretrained_weights": None, "split_sha256": split_hash, "config_sha256": config_hash,
                "warm_start": warm_start, "individual_growth_stage_evaluated": False if binary else None,
                "experiment_kind": cfg.get("experiment_kind", "formal"),
                "formal_evaluation_approved": False,
                "dataset_fingerprints": cfg["dataset_fingerprints"],
                "selection_metric": "validation_mask_ap_50_95", "validation": metrics,
                "external_test_evaluated": False, "age_model_trained": False,
                "limitations": "pilot polygon masks; no verified growth-stage labels; delivery review pending" if binary else "random-initialization baseline; research checkpoint; delivery review pending"})
        record = {"epoch": epoch, "train_loss": {k: v / steps for k, v in totals.items()},
                  "validation": metrics, "seconds": round(time.perf_counter() - started, 3),
                  "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
        with (run / "history.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps({"epoch": epoch, "val_mask_ap": metrics["mask_ap_50_95"], "seconds": record["seconds"]}), flush=True)
    print(f"Training complete: {run}. External test and age regression have not been run.")


def evaluate_checkpoint(args):
    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn
    from .evaluation import evaluate

    cfg, split_data, sources = load_bundle(args.config, verify_sources=False)
    weights = Path(args.weights)
    card = json.loads(weights.with_suffix(".model-card.json").read_text(encoding="utf-8"))
    binary = card.get("training_task") == "lettuce_instance_segmentation"
    agnostic = bool(getattr(args, "class_agnostic", False)) or binary
    if unverified_stage_label_sources(cfg) and not agnostic:
        raise ValueError("known date/folder labels cannot validate individual growth stages; use --class-agnostic for mask geometry only")
    if (card.get("weights_sha256") != digest(weights) or
            card.get("split_sha256") != digest(Path(cfg["split_file"])) or
            card.get("dataset_fingerprints") != cfg["dataset_fingerprints"] or
            card.get("config_sha256") != digest(Path(args.config)) or card.get("trained") is not True):
        raise ValueError("checkpoint does not belong to this fixed configuration and split")
    out = Path(args.out)
    if out.exists():
        raise ValueError("evaluation report exists; do not overwrite held-out results")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2 if binary else 4)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval()
    dataset = PreparedDataset(split_data[args.split], sources, single_class=binary)
    metrics = evaluate(model, dataset, device, float(cfg["score_threshold"]), float(cfg["iou_threshold"]), class_agnostic=agnostic)
    metrics.update({"split": args.split, "weights_sha256": digest(weights), "split_sha256": card["split_sha256"],
                    "model_version": card["model_version"], "scope_note": "2nd crop is annotated only through mid-HE; late-HE generalization unverified" if args.split == "test" else "validation"})
    write_json(out, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--config", required=True)
    p.add_argument("--check-data", action="store_true")
    p = sub.add_parser("evaluate")
    p.add_argument("--config", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--out", required=True)
    p.add_argument("--class-agnostic", action="store_true")
    args = parser.parse_args()
    try:
        train(args) if args.command == "train" else evaluate_checkpoint(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"Local training stopped: {exc}\n")


if __name__ == "__main__":
    main()
