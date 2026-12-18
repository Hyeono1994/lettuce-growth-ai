"""Actual CUDA and Mask R-CNN smoke tests, using generated data only."""
from __future__ import annotations

import argparse
import json
import time

from .data import write_json


def check(mask_model=True):
    import torch
    import torchvision
    from torchvision.ops import nms, roi_align

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available; verify driver and CUDA-enabled torch wheel")
    device = torch.device("cuda:0")
    result = {"purpose": "synthetic_hardware_smoke_test_not_crop_training",
              "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
              "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
              "capability": list(torch.cuda.get_device_capability(0)),
              "memory_total_mib": round(torch.cuda.get_device_properties(0).total_memory / 2**20)}
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    x = torch.randn(512, 512, device=device, requires_grad=True)
    loss = (x @ x.T).square().mean()
    loss.backward()
    if not torch.isfinite(loss) or not torch.isfinite(x.grad).all():
        raise RuntimeError("non-finite CUDA matrix/gradient result")
    boxes = torch.tensor([[0, 0, 16, 16], [1, 1, 15, 15]], dtype=torch.float32, device=device)
    kept = nms(boxes, torch.tensor([0.9, 0.8], device=device), 0.5)
    if kept.tolist() != [0]:
        raise RuntimeError("CUDA torchvision NMS result mismatch")
    roi_align(torch.rand(1, 4, 32, 32, device=device), [boxes], output_size=(7, 7))
    result["cuda_matmul_backward"] = "passed"
    result["torchvision_cuda_ops"] = "passed"
    if mask_model:
        from torchvision.models.detection import maskrcnn_resnet50_fpn

        model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=4,
                                      min_size=96, max_size=128,
                                      rpn_pre_nms_top_n_train=64, rpn_post_nms_top_n_train=32,
                                      rpn_pre_nms_top_n_test=32, rpn_post_nms_top_n_test=16,
                                      box_detections_per_img=10).to(device)
        image = torch.rand(3, 96, 128, device=device)
        masks = torch.zeros((1, 96, 128), dtype=torch.uint8, device=device)
        masks[:, 20:70, 30:90] = 1
        target = {"boxes": torch.tensor([[30, 20, 90, 70]], dtype=torch.float32, device=device),
                  "labels": torch.tensor([1], device=device), "masks": masks}
        model.train()
        losses = model([image], [target])
        total = sum(losses.values())
        if not torch.isfinite(total):
            raise RuntimeError("Mask R-CNN returned non-finite loss")
        total.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise RuntimeError("Mask R-CNN non-finite gradient")
        result["maskrcnn_forward_backward"] = "passed"
        result["synthetic_losses"] = {k: float(v.detach()) for k, v in losses.items()}
        model.eval()
        with torch.inference_mode():
            output = model([image])[0]
        result["maskrcnn_inference"] = "passed" if set(("boxes", "labels", "scores", "masks")) <= set(output) else "failed"
        if result["maskrcnn_inference"] != "passed":
            raise RuntimeError("Mask R-CNN output contract mismatch")
    torch.cuda.synchronize()
    result["elapsed_seconds"] = round(time.perf_counter() - start, 3)
    result["gpu_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    result["weights_saved"] = False
    result["real_training_started"] = False
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/gpu-check.json")
    parser.add_argument("--ops-only", action="store_true")
    args = parser.parse_args()
    result = check(not args.ops_only)
    write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
