"""Audit PSL annotations and pose files against the current MSKA S2G pipeline."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re

import numpy as np
import yaml


# These are enforced by recognition.py and datasets.py, independently of YAML.
STREAM_WIDTHS = {"left": 27, "right": 27, "face": 26, "body": 79}
CHANNELS = 3
CLIP_LIMIT = 400
COLLATE_STRIDE = 4


def sentence_id(value):
    match = re.fullmatch(r"(?:sentence)?([0-9]+)", str(value).strip(), re.IGNORECASE)
    if not match:
        raise ValueError(f"expected a numeric sentence ID, got {value!r}")
    return str(int(match[1]))


def annotation_rows(path, sheet):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as source:
            yield from csv.reader(source)
    elif path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            yield from (workbook[sheet] if sheet else workbook.worksheets[0]).values
        finally:
            workbook.close()
    else:
        raise ValueError("Annotations must be a .csv or .xlsx file")


def read_annotations(path, sheet, lower_case, issue):
    rows = annotation_rows(path, sheet)
    headers = [str(value).strip().casefold() for value in next(rows, ())]
    if any(headers.count(column) != 1 for column in ("id", "gloss", "text")):
        raise ValueError("Annotation header must contain one each of id, gloss, and text")
    indices = [headers.index(column) for column in ("id", "gloss", "text")]
    annotations = {}
    for number, row in enumerate(rows, start=2):
        if not any(value is not None and str(value).strip() for value in row):
            continue
        try:
            raw_id, gloss, text = (row[index] if index < len(row) else None for index in indices)
            key = sentence_id(raw_id)
            if key in annotations:
                raise ValueError(f"duplicate sentence ID {key}")
            if not isinstance(gloss, str) or not gloss.strip():
                raise ValueError("missing gloss sequence")
            if not isinstance(text, str) or not text.strip():
                issue("warning", "missing_text", f"annotation row {number}")
            tokens = (gloss.lower() if lower_case else gloss).split()
            annotations[key] = len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))
        except ValueError as error:
            issue("error", "invalid_annotation", f"row {number}: {error}")
    if not annotations:
        issue("error", "no_annotations", str(path))
    return annotations


def read_pose(path):
    pose = np.load(path, mmap_mode="r", allow_pickle=False)
    if pose.ndim not in (2, 3) or 0 in pose.shape:
        raise ValueError(f"expected [V,C] or [T,V,C], got {pose.shape}")
    if pose.dtype.kind not in "iuf":
        raise ValueError(f"expected real numeric values, got {pose.dtype}")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(pose, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("contains NaN, infinity, or values outside float32 range")
    return pose.shape, str(pose.dtype), bool(np.any(np.all(values == 0, axis=-1)))


def audit(args):
    issues = {}

    def issue(level, code, detail):
        entry = issues.setdefault(code, {"level": level, "count": 0, "examples": []})
        entry["count"] += 1
        if len(entry["examples"]) < 10:
            entry["examples"].append(detail)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    recognition = config["model"]["RecognitionNetwork"]
    dsta = recognition["DSTA-Net"]
    strides = [layer[4] for layer in dsta["net"]]
    model_stride = math.prod(strides)
    if model_stride != COLLATE_STRIDE:
        issue("error", "stride_mismatch", f"model stride {model_stride}, collator stride 4")
    if config["task"] != "S2G" or recognition["input_type"] != "keypoint":
        issue("error", "unsupported_config", "Use a keypoint S2G config for this audit")
    max_joint = -1
    for name, width in STREAM_WIDTHS.items():
        indices = dsta[name]
        if len(indices) != width or len(set(indices)) != len(indices) or min(indices, default=-1) < 0:
            issue("error", "invalid_stream", f"{name}: expected {width} distinct nonnegative indices")
        max_joint = max(max_joint, *indices) if indices else max_joint

    loader_lower_case = config["gloss"].get("lower_case", True)
    model_lower_case = recognition["GlossTokenizer"].get("lower_case", True)
    if loader_lower_case != model_lower_case:
        issue("error", "gloss_case_mismatch", "Loader and model tokenizer must use the same case rules")
    annotations = read_annotations(args.annotations, args.sheet, loader_lower_case, issue)
    matched, signers = set(), set()
    layouts, lengths, shapes, dtypes = Counter(), Counter(), Counter(), Counter()
    raw_feature_widths = Counter()
    folders = 0
    for folder in sorted(args.root.glob("signer*/sentence*")):
        if not folder.is_dir():
            continue
        folders += 1
        location = folder.relative_to(args.root).as_posix()
        signers.add(folder.parent.name)
        try:
            key = sentence_id(folder.name)
        except ValueError as error:
            issue("error", "invalid_sentence_folder", f"{location}: {error}")
            continue
        if key in annotations:
            matched.add(key)
        else:
            issue("error", "missing_annotation", location)

        files = sorted(folder.glob("*.npy"))
        if not files:
            issue("error", "empty_folder", location)
            continue
        poses = []
        for file in files:
            label = file.relative_to(args.root).as_posix()
            try:
                shape, dtype, has_zeros = read_pose(file)
            except (OSError, ValueError, EOFError) as error:
                issue("error", "invalid_pose", f"{label}: {error}")
                continue
            flattened = len(shape) == 2 and shape[1] == 1662
            if flattened:
                raw_feature_widths[shape[1]] += 1
            else:
                shapes["x".join(map(str, shape[-2:]))] += 1
                if shape[-2] <= max_joint or shape[-1] != CHANNELS:
                    issue("error", "pose_shape_mismatch", f"{label}: {shape}")
            dtypes[dtype] += 1
            poses.append((label, shape))
            if has_zeros:
                issue("warning", "all_zero_pose_rows" if flattened else "all_zero_landmarks", label)
        ranks = {len(shape) for _, shape in poses}
        if len(ranks) > 1:
            issue("error", "mixed_array_ranks", location)
        if len(poses) != len(files) or len(ranks) != 1:
            continue
        flattened_count = sum(len(shape) == 2 and shape[1] == 1662 for _, shape in poses)
        if flattened_count:
            if flattened_count != len(poses):
                issue("error", "mixed_flattened_layouts", location)
                continue
            layouts["flattened_take_files"] += 1
            clips = [(label, shape[0]) for label, shape in poses]
        elif ranks == {2}:
            layouts["frame_files"] += 1
            if len({shape for _, shape in poses}) != 1:
                issue("error", "inconsistent_frame_shapes", location)
            frame_numbers = [re.search(r"_(\d+)$", file.stem) for file in files]
            if not all(frame_numbers):
                issue("warning", "unverified_frame_order", location)
            else:
                numbers = sorted(int(match[1]) for match in frame_numbers)
                if len(set(numbers)) != len(numbers):
                    issue("error", "duplicate_frame_number", location)
                elif numbers[-1] - numbers[0] + 1 != len(numbers):
                    issue("warning", "frame_number_gaps", location)
            clips = [(location, len(files))]
        else:
            layouts["clip_files"] += 1
            clips = [(label, shape[0]) for label, shape in poses]

        for label, length in clips:
            lengths[length] += 1
            if length > CLIP_LIMIT:
                issue("warning", "center_crop", f"{label}: {length} frames")
            eval_steps = min(length, CLIP_LIMIT) // COLLATE_STRIDE
            if eval_steps == 0:
                issue("error", "zero_eval_steps", f"{label}: {length} frames")
            # get_selected_index samples this inclusive raw range, then rounds up.
            train_min = (min(length // 2, CLIP_LIMIT) + 3) // COLLATE_STRIDE
            train_max = (min(3 * length // 2, CLIP_LIMIT) + 3) // COLLATE_STRIDE
            if train_min == 0:
                issue("error", "possible_empty_train_clip", label)
            required = annotations.get(key)
            if required is not None:
                if eval_steps < required:
                    issue("error", "eval_ctc_infeasible", f"{label}: {eval_steps} steps, needs {required}")
                if train_max < required:
                    issue("error", "train_ctc_infeasible", f"{label}: at most {train_max} steps, needs {required}")
                elif train_min < required:
                    issue("warning", "train_ctc_sampling_risk", f"{label}: minimum {train_min} steps, needs {required}")

    if not folders:
        issue("error", "no_sentence_folders", str(args.root))
    for key in sorted(annotations.keys() - matched, key=int):
        issue("warning", "annotation_without_pose_folder", key)
    if len(layouts) > 1:
        issue("warning", "multiple_layouts_in_dataset", "Verify grouping before preparing training records")
    return {
        "config": str(args.config),
        "directly_loadable_by_mska": False,
        "numeric_checks_passed": not any(item["level"] == "error" for item in issues.values()),
        "minimum_joints_from_config": max_joint + 1,
        "required_channels": CHANNELS,
        "model_temporal_stride": model_stride,
        "signers": sorted(signers),
        "annotation_ids": len(annotations),
        "matched_annotation_ids": len(matched),
        "sentence_folders": folders,
        "inferred_clips": sum(lengths.values()),
        "folder_layout_counts": layouts,
        "joint_channel_shape_file_counts": shapes,
        "raw_feature_width_file_counts": raw_feature_widths,
        "dtype_file_counts": dtypes,
        "frame_count_clip_histogram": dict(sorted(lengths.items())),
        "issues": issues,
        "manual_checks": [
            "Verify MSKA joint and channel counts after mapping the raw 1662-feature takes.",
            "For rank-3 inputs, confirm each array is a complete take.",
            "Confirm landmark identities/order, left/right semantics, coordinate units and third channel.",
            "Confirm FPS, frame numbering and whether zero landmarks indicate missing detections.",
            "Verify signer/session split leakage and train-vocabulary coverage after defining splits.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="PSL root containing signer directories")
    parser.add_argument("annotations", type=Path, help="CSV or XLSX with id, gloss, text")
    parser.add_argument("--sheet", help="XLSX sheet name, defaults to the first")
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/phoenix-2014t_s2g.yaml")
    args = parser.parse_args()
    try:
        report = audit(args)
    except (OSError, ValueError, KeyError, ImportError, yaml.YAMLError) as error:
        parser.exit(2, f"Audit could not run: {error}\n")
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if report["numeric_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
