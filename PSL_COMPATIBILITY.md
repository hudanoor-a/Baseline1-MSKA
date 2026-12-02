# PSL compatibility with MSKA S2G

The source layout requires an adapter. MSKA currently opens one pickle per
split and expects a mapping of samples, each with `name`, `keypoint`,
`num_frames`, and `gloss`. The keypoint must be a PyTorch tensor in
`[frames, joints, channels]` order. Preserve Urdu `text` for future S2T work.

## Run the audit

Use the MSKA environment with NumPy and PyYAML. Install `openpyxl` if the
annotation table is XLSX. Run from the repository root.

```powershell
python audit_psl.py path/to/psl path/to/annotations.csv --config configs/phoenix-2014t_s2g.yaml > psl_audit.json
```

The CSV or XLSX headers are `id`, `gloss`, and `text`. For XLSX, use
`--sheet` to select a named worksheet. The audit matches numeric IDs such as
`1` or `0001` to `sentence0001` across signers and assumes gloss tokens are
whitespace-separated. It scans `signer*/sentence*/*.npy`. Exit codes are
0 for no detected errors, 1 for audit errors, and 2 if the audit could not run.
The JSON includes issue counts, examples, and inferred frame-count and shape
histograms. Passing the automated checks still requires the manual checks below.

## Changes to make after the audit

| Finding or requirement | Adaptation |
| --- | --- |
| Arrays are rank 2 `[V,C]` | Confirm that the numbered files are successive frames of one recording. Stack by numeric frame suffix after resolving duplicates or gaps. |
| Arrays are rank 3 `[T,V,C]` | Confirm that each array is an independent take before treating it as one clip. If arrays are chunks, recover clip boundaries and chunk order from source metadata. Resolve mixed ranks or other layouts explicitly. |
| Missing labels or mismatched IDs | Reconcile sentence IDs and annotation coverage. Use a unique training record name containing signer, sentence, and take where applicable. |
| Too few joints, incorrect axes, or different landmark order | Inspect the extractor schema and overlay representative frames. Map anatomical landmarks to the configured indices. The default config uses indices through 132, with 27 left, 27 right, 26 face, and 79 body nodes. If equivalent landmarks cannot be mapped, make node counts and stream indices configurable in `recognition.py` and review fusion and head dimensions if removing a stream. |
| Different coordinate units, channel semantics, or zero landmarks | Confirm axis direction, image dimensions, confidence versus depth, and missing-value conventions. The current loader applies a Phoenix pixel transform using 210 × 260 for a new PSL dataset name, and recognition expects three channels. Add explicit PSL normalization and missing-landmark handling, and configure input channels if the chosen representation requires it. |
| CTC errors, potential empty clips, or cropping | Ensure sampled output length is at least the number of gloss tokens plus adjacent identical token pairs. The current collator uses a 400-frame cap, center crops in evaluation, and reduces temporal length by a factor of four. Adjust sampling, cap, or stride if needed and keep masks and actual output lengths synchronized. Inspect long clips to confirm the crop preserves the annotated content. Validate repeated-gloss decoding because the beam decoder is followed by an additional collapse. |
| PSL train, dev, and test preparation | Decide the split protocol before generating files. When evaluating unseen signers, split by signer and check source-session and recording overlap. Build the vocabulary from train only, reserve blank ID 0, include padding and unknown tokens, and report unseen glosses. Point both tokenizer config sections at the same vocabulary. |
| PSL training and evaluation | Add a PSL S2G config referencing the three generated split files or implement a direct loader with the same contract. Add PSL handling in `train.py` so WER uses consistent normalization on both references and hypotheses. Initialize from scratch for the selected baseline and verify a forward/backward batch, validation, and checkpoint reload before a full run. |

## Deferred pose-quality review

Proceed with the signer-disjoint S2G baseline using the pilot mapping and
the existing 400-frame evaluation crop. If training or evaluation results
look unreliable, review the original video overlays and source
`part_detected` masks for missing hands and facial landmarks. Check whether
evaluation crops remove annotated signing in takes longer than 400 frames.
Use `pose_sources.csv` to locate the source archives.
