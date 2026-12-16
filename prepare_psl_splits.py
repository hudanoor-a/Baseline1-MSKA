"""Build signer-disjoint MSKA S2G split files from the PSL take dataset."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import re
from tempfile import TemporaryDirectory

import torch
import yaml

from prepare_psl_samples import load_labels, make_pose, mapping_for_config


SPLITS = ("train", "dev", "test")
RESERVED = {"<s>": 0, "<pad>": 1, "<unk>": 2}
REPO = Path(__file__).resolve().parent


def index_takes(root, labels, split_signers):
    assigned = [name for names in split_signers.values() for name in names]
    present = {path.name for path in root.glob("signer*") if path.is_dir()}
    if len(assigned) != len(set(assigned)):
        raise ValueError("Signer lists overlap or contain duplicates")
    if set(assigned) != present:
        raise ValueError(f"Signer mismatch: unassigned {sorted(present - set(assigned))}, "
                         f"missing {sorted(set(assigned) - present)}")
    takes = {}
    for split, signers in split_signers.items():
        clips = []
        for signer in sorted(signers):
            paths = sorted((root / signer).glob("sentence*/*.npy"))
            if not paths:
                raise ValueError(f"No takes found for {signer}")
            for path in paths:
                match = re.fullmatch(r"sentence([0-9]+)", path.parent.name)
                if not match or int(match[1]) not in labels:
                    raise ValueError(f"No sentence annotation for {path}")
                clips.append((path, int(match[1])))
        takes[split] = clips
    return takes


def prepare(args):
    labels = load_labels(args.annotations, args.sheet)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dsta = config["model"]["RecognitionNetwork"]["DSTA-Net"]
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    streams = {name: dsta[name] for name in ("left", "right", "face", "body")}
    required, scale = mapping_for_config(schema, streams)
    split_signers = {split: getattr(args, f"{split}_signers") for split in SPLITS}
    if args.fold is not None:
        fold_spec = json.loads((REPO / "configs/psl_signer_folds.json").read_text(encoding="utf-8"))
        split_signers = fold_spec[str(args.fold)]
    takes = index_takes(args.root, labels, split_signers)
    excluded_training = []
    if args.fold is not None:
        rules = json.loads((REPO / "configs/psl_verification_exclusions.json").read_text(encoding="utf-8"))
        retained = []
        for path, sentence in takes["train"]:
            signer = path.parent.parent.name
            reasons = [reason for reason, signers in rules.items() if sentence in signers.get(signer, [])]
            if reasons:
                excluded_training.append({"take_id": f"{signer}__{path.parent.name}__{path.stem}",
                                          "reasons": reasons})
            else:
                retained.append((path, sentence))
        takes["train"] = retained
    lower = config["gloss"].get("lower_case", True)

    def normalized(gloss):
        return (gloss.lower() if lower else gloss).split()

    train_ids = {sentence for _, sentence in takes["train"]}
    train_tokens = {token for sentence in train_ids for token in normalized(labels[sentence][0])}
    invalid = train_tokens & (RESERVED.keys() | {"<si>"})
    if invalid:
        raise ValueError(f"Reserved glossary tokens in training annotations: {sorted(invalid)}")
    vocabulary = {**RESERVED, **{token: i for i, token in enumerate(sorted(train_tokens), len(RESERVED))}}
    summary = {"fold": args.fold, "vocabulary_size_including_specials": len(vocabulary), "lower_case": lower, "splits": {}}

    summary["training_excluded_count"] = len(excluded_training)
    summary["training_exclusions"] = excluded_training
    if not takes["train"]:
        raise ValueError("No training takes remain after exclusions.")

    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".psl-build-") as work:
        staging = Path(work) / "ready"
        staging.mkdir()
        with (staging / "gloss2ids.pkl").open("wb") as output:
            pickle.dump(vocabulary, output, protocol=4)
        for split, clips in takes.items():
            records = {}
            oov = Counter()
            for index, (path, sentence) in enumerate(clips, start=1):
                gloss, text = labels[sentence]
                tokens = normalized(gloss)
                oov.update(token for token in tokens if token not in vocabulary)
                ids = [vocabulary.get(token, RESERVED["<unk>"]) for token in tokens]
                needed = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
                pose, _ = make_pose(path, schema, required, scale, verbose=False)
                frames = len(pose)
                available = ((min(400, 3 * frames // 2) + 3) // 4
                             if split == "train" else min(400, frames) // 4)
                if available < needed:
                    raise ValueError(f"{path}: {split} CTC needs {needed} steps, only {available} possible")
                name = f"{path.parent.parent.name}__{path.parent.name}__{path.stem}"
                if name in records:
                    raise ValueError(f"Duplicate record name {name}")
                records[name] = {
                    "name": name, "gloss": gloss, "text": text, "num_frames": frames,
                    "keypoint": torch.from_numpy(pose),
                }
                if index % 1000 == 0 or index == len(clips):
                    print(f"{split}: converted {index}/{len(clips)} takes", flush=True)
            with (staging / f"psl.{split}").open("wb") as output:
                pickle.dump(records, output, protocol=4)
            summary["splits"][split] = {
                "signers": sorted(split_signers[split]), "takes": len(records),
                "sentence_ids": len({sentence for _, sentence in clips}), "oov_gloss_counts": dict(oov),
            }
            del records
        (staging / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.output)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--sheet")
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), help="Use the published three-fold signer assignments")
    parser.add_argument("--output", type=Path, default=Path("data/PSL"))
    parser.add_argument("--schema", type=Path, default=REPO / "psl_pose_schema.json")
    parser.add_argument("--config", type=Path, default=REPO / "configs/psl_s2g.yaml")
    parser.add_argument("--train-signers", nargs="+", default=[f"signer{i:02d}" for i in range(1, 9)])
    parser.add_argument("--dev-signers", nargs="+", default=["signer09", "signer10"])
    parser.add_argument("--test-signers", nargs="+", default=["signer11", "signer12"])
    args = parser.parse_args()
    try:
        prepare(args)
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(2, f"PSL preparation failed: {error}\n")


if __name__ == "__main__":
    main()

