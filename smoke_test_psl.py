"""Smoke-test the real MSKA collator and optionally one GPU training step."""

import argparse
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace


def check_batch(batch, samples, torch):
    names, _, glosses, _, _ = zip(*samples)
    lengths = batch["new_src_lengths"]
    pose = batch["keypoint"]
    if batch["name"] != list(names) or batch["gloss"] != list(glosses):
        raise RuntimeError("Batch clip names and glosses are misaligned")
    expected_shape = (len(samples), 3, int(batch["src_length"].max()), 133)
    if tuple(pose.shape) != expected_shape or not torch.isfinite(pose).all():
        raise RuntimeError(f"Invalid pose batch, expected {expected_shape}, got {tuple(pose.shape)}")
    if not torch.equal(batch["src_length"] // 4, lengths):
        raise RuntimeError("Output lengths did not match stride 4")
    expected_mask = torch.arange(int(lengths.max()))[None, None, :] < lengths[:, None, None]
    if not torch.equal(expected_mask, batch["mask"]):
        raise RuntimeError("Mask does not match the output lengths")
    targets = batch["gloss_input"]
    margins = []
    for available, labels, count in zip(lengths, targets["gloss_labels"], targets["gls_lengths"]):
        ids = labels[:count]
        required = int(count) + int((ids[1:] == ids[:-1]).sum())
        if (ids == 0).any() or int(available) < required:
            raise RuntimeError(f"Invalid CTC target or alignment: {available} steps, needs {required}")
        margins.append(int(available) - required)
    return margins


def run(args, vocab_path):
    import numpy as np
    import torch
    import yaml

    from datasets import S2T_Dataset
    from Tokenizer import GlossTokenizer_S2G

    if args.gpu and not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU accelerator before running with --gpu")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    recognition = config["model"]["RecognitionNetwork"]
    stride = np.prod([layer[-1] for layer in recognition["DSTA-Net"]["net"]])
    if config["task"] != "S2G" or stride != 4:
        raise ValueError("This pilot expects MSKA S2G with stride 4")

    # Reuse the loader's pickle contract to derive vocabulary for the pilot only.
    with args.pickle.open("rb") as source:
        records = pickle.load(source)
    if not records:
        raise ValueError("Pilot pickle is empty")
    lower = config["gloss"].get("lower_case", True)
    vocabulary = {"<s>": 0, "<pad>": 1, "<unk>": 2}
    for record in records.values():
        gloss = record["gloss"].lower() if lower else record["gloss"]
        for token in gloss.split():
            if token in {"<s>", "<si>", "<pad>", "<unk>"}:
                raise ValueError(f"Reserved token {token!r} appears in the annotations")
            vocabulary.setdefault(token, len(vocabulary))
    with vocab_path.open("wb") as output:
        pickle.dump(vocabulary, output)
    config["gloss"] = {"gloss2id_file": str(vocab_path), "lower_case": lower}
    config["data"].update(dataset_name="PSL", ctc_safe_sampling=True)
    recognition["GlossTokenizer"] = config["gloss"].copy()
    recognition.pop("pretrained_path", None)
    tokenizer = GlossTokenizer_S2G(config["gloss"])
    model_args = SimpleNamespace()

    for phase in ("val", "train"):
        dataset = S2T_Dataset(str(args.pickle), tokenizer, config, model_args, phase)
        samples = [dataset[index] for index in range(len(dataset))]
        minimum = [float("inf")] * len(samples)
        for _ in range(1 if phase == "val" else args.train_checks):
            batch = dataset.collate_fn(samples)
            margins = check_batch(batch, samples, torch)
            minimum = [min(prior, current) for prior, current in zip(minimum, margins)]
        print(f"{phase}: batch {tuple(batch['keypoint'].shape)}, mask {tuple(batch['mask'].shape)}")
        for sample, margin in zip(samples, minimum):
            print(f"  {sample[0]}: {sample[-1]} original frames, minimum CTC margin {margin}")
            if phase == "val" and sample[-1] > dataset.clip_len:
                start = (sample[-1] - dataset.clip_len) // 2
                print(f"    Center crop keeps zero-based frames {start}–{start + dataset.clip_len - 1}")

    if args.gpu:
        from recognition import Recognition

        # Use the shortest two takes to limit GPU memory for this first step.
        gpu_samples = sorted(samples, key=lambda sample: sample[-1])[:2]
        gpu_batch = dataset.collate_fn(gpu_samples)
        check_batch(gpu_batch, gpu_samples, torch)
        model = Recognition(recognition, model_args).cuda().train()
        outputs = model(gpu_batch)
        if outputs["fuse_gloss_logits"].shape[1] != gpu_batch["mask"].shape[-1]:
            raise RuntimeError("Model output time axis does not match the collator mask")
        loss = outputs["recognition_loss"]
        if not torch.isfinite(loss):
            raise RuntimeError("Recognition loss is nonfinite")
        loss.backward()
        grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        if not grads or any(not torch.isfinite(grad).all() for grad in grads):
            raise RuntimeError("Missing or nonfinite gradients")
        if not any(torch.count_nonzero(grad).item() for grad in grads):
            raise RuntimeError("All gradients are zero")
        print(f"GPU forward/backward passed. Recognition loss: {loss.item():.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pickle", type=Path, help="Trusted pickle from prepare_psl_samples.py")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "configs/phoenix-2014t_s2g.yaml")
    parser.add_argument("--train-checks", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", action="store_true", help="Also run one recognition forward/backward pass")
    args = parser.parse_args()
    if args.train_checks < 1:
        parser.error("--train-checks must be positive")
    with tempfile.TemporaryDirectory() as directory:
        run(args, Path(directory) / "pilot_vocab.pkl")


if __name__ == "__main__":
    main()

