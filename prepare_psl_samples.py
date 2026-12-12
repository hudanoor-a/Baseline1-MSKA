"""Convert selected PSL takes to MSKA records and render a pose preview."""

import argparse
import csv
import json
import pickle
from pathlib import Path
import re

import numpy as np
import yaml


def load_labels(path, sheet):
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            rows = list((workbook[sheet] if sheet else workbook.worksheets[0]).values)
        finally:
            workbook.close()
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.reader(source))
    else:
        raise ValueError("Expected an XLSX or CSV annotation table")
    header = [str(value).strip().lower() for value in rows[0]] if rows else []
    if any(header.count(name) != 1 for name in ("id", "gloss", "text")):
        raise ValueError("Expected unique id, gloss, and text columns")
    id_col, gloss_col, text_col = (header.index(name) for name in ("id", "gloss", "text"))
    labels = {}
    for row_number, row in enumerate(rows[1:], start=2):
        if not any(value is not None and str(value).strip() for value in row):
            continue
        try:
            raw_id, gloss, text = row[id_col], row[gloss_col], row[text_col]
            match = re.fullmatch(r"(?:sentence)?([0-9]+)", str(raw_id).strip(), re.IGNORECASE)
            if not match or not isinstance(gloss, str) or not gloss.strip():
                raise ValueError("expected a numeric sentence ID and a gloss sequence")
            key = int(match[1])
            if key in labels:
                raise ValueError(f"duplicate sentence ID {key}")
            labels[key] = (" ".join(gloss.split()), "" if text is None else str(text))
        except (IndexError, ValueError) as error:
            raise ValueError(f"Annotation row {row_number}: {error}") from error
    return labels


def mapping_for_config(schema, streams):
    width = schema["feature_width"]
    mappings = schema["joints"]
    required = sorted({joint for indices in streams.values() for joint in indices})
    missing = [joint for joint in required if str(joint) not in mappings]
    if missing:
        raise ValueError(f"Mapping is missing MSKA joint IDs: {missing}")
    mode = schema["xy_mode"]
    if mode == "pixel":
        scale = np.array([schema["source_width"], schema["source_height"]], dtype=np.float32)
        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Pixel coordinates require positive source dimensions")
    elif mode == "unit":
        scale = np.ones(2, dtype=np.float32)
    else:
        raise ValueError("Set xy_mode to unit or pixel after checking the exporter")
    if schema["y_axis"] not in ("down", "up"):
        raise ValueError("Set y_axis to down or up")
    for joint in required:
        columns = mappings[str(joint)]
        if not isinstance(columns, list) or len(columns) != 3 or any(
            type(column) is not int or not 0 <= column < width
            for column in columns[:2] + ([] if columns[2] is None else [columns[2]])
        ):
            raise ValueError(f"Joint {joint}: expected [x_column, y_column, third_column_or_null]")
        if columns[2] is None and not np.isfinite(float(schema["third_fill"])):
            raise ValueError("Set a finite third_fill for joints without a third column")
    return required, scale


def make_pose(source, schema, required, scale, *, verbose=True):
    raw = np.load(source, mmap_mode="r", allow_pickle=False)
    if raw.ndim != 2 or raw.shape[1] != schema["feature_width"] or raw.shape[0] < 4:
        raise ValueError(f"{source}: expected [T, {schema['feature_width']}] with T >= 4, got {raw.shape}")
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{source}: expected real numeric features")
    pose = np.zeros((raw.shape[0], max(required) + 1, 3), dtype=np.float32)
    for joint in required:
        x, y, third = schema["joints"][str(joint)]
        pose[:, joint, :2] = np.asarray(raw[:, [x, y]], dtype=np.float32) / scale
        pose[:, joint, 2] = float(schema["third_fill"]) if third is None else raw[:, third]
    if not np.isfinite(pose).all():
        raise ValueError(f"{source}: selected columns contain invalid float32 values")
    # The exporter zero-fills a missing part. Infer absence at block level
    # rather than treating a single zero-valued joint as missing.
    blocks = schema.get("source_blocks", {})
    observed = np.ones(pose.shape[:2], dtype=bool)
    for part, (start, stop) in blocks.items():
        if not 0 <= start < stop <= raw.shape[1]:
            raise ValueError(f"Invalid source block {part}: {start}:{stop}")
        joints = [
            joint for joint in required if start <= schema["joints"][str(joint)][0] < stop
        ]
        absent = np.all(raw[:, start:stop] == 0, axis=1)
        observed[np.ix_(absent, joints)] = False
        if verbose and absent.any():
            print(f"{source.name}: {part} block is all zero in {absent.sum()} frames")
    xy = pose[:, required, :2]
    available = observed[:, required]
    outside = available & np.any((xy < 0) | (xy > 1), axis=-1)
    if verbose:
        print(f"{source.name}: {len(raw)} frames, {outside.sum()}/{available.sum()} present XY pairs outside [0, 1]")
    if schema["y_axis"] == "up":
        pose[:, required, 1] = 1 - pose[:, required, 1]
    # Midpoint virtual pixels map to zero XY in MSKA evaluation preprocessing.
    pose[~observed] = (0.5, 0.5, 0.0)
    pose[:, :, :2] *= (210, 260)
    return pose, observed


def preview(path, pose, observed, frame, streams, image_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not 0 <= frame < len(pose):
        raise ValueError(f"Preview frame {frame} is outside [0, {len(pose) - 1}]")
    image = plt.imread(image_path) if image_path else None
    visible = pose[frame, :, :2] / (210, 260)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    for ax, (name, joints) in zip(axes.flat, streams.items()):
        if image is not None:
            ax.imshow(image, extent=(0, 1, 1, 0), aspect="auto")
        valid_joints = [joint for joint in joints if observed[frame, joint]]
        points = visible[valid_joints]
        ax.scatter(points[:, 0], points[:, 1], s=14)
        if name != "body":
            for joint, (x, y) in zip(valid_joints, points):
                ax.annotate(str(joint), (x, y), fontsize=6)
        ax.set_xlim(min(-0.03, points[:, 0].min(initial=0)), max(1.03, points[:, 0].max(initial=1)))
        ax.set_ylim(max(1.03, points[:, 1].max(initial=1)), min(-0.03, points[:, 1].min(initial=0)))
        ax.set_title(f"{name} ({len(valid_joints)}/{len(joints)} present)")
    fig.suptitle(f"Frame {frame} | normalized image coordinates, y down")
    try:
        with path.open("xb") as output:
            fig.savefig(output, format="png", dpi=140)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("schema", type=Path)
    parser.add_argument("output", type=Path, help="New MSKA-format pickle")
    parser.add_argument("clips", type=Path, nargs="+", help="Explicit .npy paths, one complete take per file")
    parser.add_argument("--sheet")
    parser.add_argument("--preview-dir", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0, help="Zero-based frame to preview in each clip")
    parser.add_argument("--frame-image", type=Path, help="Matching RGB frame for a single clip")
    args = parser.parse_args()
    if args.frame_image and len(args.clips) != 1:
        parser.error("--frame-image requires exactly one clip")
    try:
        import torch

        root = Path(__file__).resolve().parent
        config = yaml.safe_load((root / "configs/phoenix-2014t_s2g.yaml").read_text(encoding="utf-8"))
        dsta = config["model"]["RecognitionNetwork"]["DSTA-Net"]
        streams = {name: dsta[name] for name in ("left", "right", "face", "body")}
        schema = json.loads(args.schema.read_text(encoding="utf-8"))
        required, scale = mapping_for_config(schema, streams)
        labels = load_labels(args.annotations, args.sheet)
        records = {}
        detections = {}
        for path in args.clips:
            match = re.fullmatch(r"sentence([0-9]+)", path.parent.name, re.IGNORECASE)
            if not match or not path.parent.parent.name.lower().startswith("signer"):
                raise ValueError(f"{path}: expected signer*/sentence*/take.npy")
            gloss, text = labels[int(match[1])]
            name = f"{path.parent.parent.name}__{path.parent.name}__{path.stem}"
            if name in records:
                raise ValueError(f"Duplicate clip name {name}")
            pose, detections[name] = make_pose(path, schema, required, scale)
            lower = config["gloss"].get("lower_case", True)
            tokens = (gloss.lower() if lower else gloss).split()
            required_steps = len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))
            eval_steps = min(len(pose), 400) // 4
            print(f"{path.name}: CTC needs {required_steps} steps, current eval sampler gives {eval_steps}")
            records[name] = {
                "name": name, "gloss": gloss, "text": text,
                "num_frames": len(pose), "keypoint": torch.from_numpy(pose),
            }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        destinations = [args.output, *(args.preview_dir / f"{name}.png" for name in records)]
        for destination in destinations:
            if destination.exists():
                raise FileExistsError(destination)
        for name, record in records.items():
            preview(args.preview_dir / f"{name}.png", record["keypoint"].numpy(),
                    detections[name], args.frame, streams, args.frame_image)
        with args.output.open("xb") as output:
            pickle.dump(records, output, protocol=4)
        print(f"Wrote {len(records)} sample records to {args.output}")
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        parser.exit(2, f"Conversion failed: {error}\n")


if __name__ == "__main__":
    main()

