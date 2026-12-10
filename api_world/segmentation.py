"""SAM3 image masks associated with persistent Godot instances."""
import gc
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from .common import write_json

def checkpoint_path():
    return Path(os.environ.get("API_WORLD_SAM3_CHECKPOINT") or os.environ.get("SAM3_CHECKPOINT")
                or "checkpoints/sam3.pt").expanduser()


def as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def associate(masks, targets):
    """One-to-one IoU assignment with ambiguity rejection."""
    from scipy.optimize import linear_sum_assignment
    names = list(targets)
    if not names or not len(masks):
        return {}
    scores = np.zeros((len(names), len(masks)))
    for i, name in enumerate(names):
        for j, mask in enumerate(masks):
            union = np.count_nonzero(mask | targets[name])
            scores[i, j] = np.count_nonzero(mask & targets[name]) / max(union, 1)
    rows, columns = linear_sum_assignment(-scores)
    result = {}
    for i, j in zip(rows, columns):
        others = np.delete(scores[i], j)
        competing = np.delete(scores[:, j], i)
        runner_up = max(others.max(initial=0), competing.max(initial=0))
        if scores[i, j] < 0.1 or scores[i, j] < runner_up + 0.05 - 1e-12:
            continue
        result[names[i]] = masks[j]
    return result


def segment(images, targets, objects, directory):
    """Segment independent observations with one model load; no video tracking."""
    checkpoint = checkpoint_path()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM 3 checkpoint missing: {checkpoint}")
    try:
        import torch
    except ImportError as error:
        raise ValueError("SAM 3 segmentation requires PyTorch with CUDA support.") from error
    if not torch.cuda.is_available():
        raise ValueError("SAM 3 segmentation requires CUDA.")
    source = os.environ.get("API_WORLD_SAM3_SOURCE")
    if source:
        path = Path(source).expanduser()
        if path.is_dir() and str(path.resolve()) not in sys.path:
            sys.path.insert(0, str(path.resolve()))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    groups = {}
    for identity, record in objects.items():
        groups.setdefault(record["label"], []).append(identity)
    result = [{} for _ in images]
    model = processor = None
    try:
        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as error:
            raise ValueError("Install SAM 3 or set API_WORLD_SAM3_SOURCE to its source directory.") from error
        model = build_sam3_image_model(checkpoint_path=str(checkpoint), load_from_HF=False)
        processor = Sam3Processor(model)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i, path in enumerate(images):
                with Image.open(path) as image:
                    state = processor.set_image(image.convert("RGB"))
                for label, names in groups.items():
                    if not any(targets[i][name].any() for name in names):
                        continue
                    processor.reset_all_prompts(state)
                    output = processor.set_text_prompt(prompt=label, state=state)
                    masks = as_numpy(output["masks"]).reshape(-1, *targets[i][names[0]].shape).astype(bool)
                    result[i].update(associate(masks, {name: targets[i][name] for name in names}))
        # Different semantic prompts can overlap. Keep only unambiguous pixels.
        for matched in result:
            if matched:
                count = np.sum(list(matched.values()), axis=0)
                for name in matched:
                    matched[name] = matched[name] & (count == 1)
        write_json(directory / "report.json", {"model": str(checkpoint), "frames": [
            {identity: int(mask.sum()) for identity, mask in frame.items()} for frame in result]})
        return result
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()
