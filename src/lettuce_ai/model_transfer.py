"""Reuse local pilot geometry for a binary lettuce model, without stage outputs."""


def collapse_local_stage_head(source, target, foreground=3):
    """Copy compatible tensors and map background 0 / local foreground to 0 / 1."""
    import torch

    mapping = {
        "roi_heads.box_predictor.cls_score.weight": [0, foreground],
        "roi_heads.box_predictor.cls_score.bias": [0, foreground],
        "roi_heads.box_predictor.bbox_pred.weight": list(range(4)) + list(range(4*foreground, 4*foreground+4)),
        "roi_heads.box_predictor.bbox_pred.bias": list(range(4)) + list(range(4*foreground, 4*foreground+4)),
        "roi_heads.mask_predictor.mask_fcn_logits.weight": [0, foreground],
        "roi_heads.mask_predictor.mask_fcn_logits.bias": [0, foreground],
    }
    result = {}
    for key, tensor in target.items():
        if key not in source:
            raise ValueError(f"missing transfer tensor: {key}")
        value = source[key]
        if key in mapping:
            value = value.index_select(0, torch.tensor(mapping[key], dtype=torch.long))
        if value.shape != tensor.shape:
            raise ValueError(f"transfer shape mismatch: {key}")
        result[key] = value
    return result
