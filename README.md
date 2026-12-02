# Tahoe-x1 Cell Type Classifier (fine-tune)

Fine-tune [Tahoe-x1](https://github.com/tahoebio/tahoe-x1) to classify the cell types of your own labelled single-cell RNA-seq
data on Tamarind, watch the loss curves live, compare runs in Experiments, and use the trained model to label new count
matrices. Open source; fork it to change the training.

## What it trains

A linear classifier head on the Tahoe-x1 cell (`<cls>`) embedding and, optionally, the last few transformer blocks (and the
final norm), with the rest of the backbone frozen. AdamW (head 1e-3, blocks 2e-5, weight decay 0.01), one-cycle schedule,
gradient clipping at 1, inverse-frequency class weights, bf16 autocast on a GPU, a 10% stratified validation split. The
epoch with the best validation macro-F1 is the model. Only the head and the trained blocks are saved (`classifier.pt`); the
frozen backbone is in the image.

You supply:

- **Count matrix** (`countsFile`): human single-cell counts, raw (not normalized): an `.h5ad`, a 10x `.h5` or a zipped 10x
  MTX folder. Up to 5 GB and 100,000 cells. Training reads each cell's type from `obs`, so it needs an `.h5ad`. Raw integer
  counts are found in `layers[countsLayer]`, `X`, `layers["counts"]` or `.raw`, in that order. Genes are Ensembl IDs or
  symbols (`geneColumn` names a `var` column; otherwise the gene names are used); at least 500 must be in the vocabulary.
- **Cell type column** (`labelColumn`): the `obs` column with each cell's type. Cells with no value are left out. At least 2
  types, at most 1,000, each with at least 5 cells.
- **Model size** (`modelSize`): `1b` (1.3B parameters, default) or `70m`. The 3B model is not in this image, see below.
- Optional `geneColumn` and `countsLayer`.

## Settings (hyperparameters)

| Setting | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `epochs` | int | 5 | 1-20 | Passes over the training cells |
| `trainLayers` | int | 2 | 0-4 | How many of the last transformer blocks are trained along with the head (0: head only) |

Fixed as in the built-in tool: learning rates, weight decay, per-size batch sizes (train 64 / 32, embed 128 / 64 for 70m / 1b),
the 10% validation split, seed 0.

## What it reports

- Live: `train/loss` (per batch, thinned to at most ~2,000 points), `train/lr`, `train/epoch_loss`, `val/accuracy`,
  `val/macro_f1`, `epoch`. Validation runs once per epoch. The built-in tool computes no validation loss, so there is no
  `val/loss`.
- Checkpoints: one whenever `val/macro_f1` improves (the built-in tool keeps the same epoch). The best by `val/macro_f1`
  (max) is registered as the model; each checkpoint directory is complete (`classifier.pt` with the head, the trained blocks,
  the class order and the model size; `tamarind_sidecar.json` with the same facts as text).
- Final: the best epoch's validation metrics, logged at its step so the model card carries them, and as `final/*`.
- Datasets: `train` and `validation`, fingerprinted by cell id.

**There is no held-out test split.** The validation set chooses the epoch and is also the score, so the reported accuracy and
macro-F1 are optimistic (same as the built-in tool).

## Serving the model

`@tm.predictor`: inputs `countsFile` (`.h5ad`, 10x `.h5` or zipped 10x folder), `geneColumn`, `countsLayer`; outputs
`predictions.csv` with one row per cell: `cell_id`, `umap_1`, `umap_2`, `tahoe_x1_label`, `tahoe_x1_label_score` (softmax
confidence, 0-1). It also writes `results.h5ad` (your cells with the Tahoe-x1 embedding, UMAP and labels), `embeddings.npy`,
`cells.csv` and `summary.json` into the job's output folder. As in the built-in tool, a cell with no gene in the vocabulary
is still embedded and labelled. The model size comes from the trained classifier.

Models trained by this tool only. Embeddings from a base Tahoe-x1 checkpoint stay on the built-in Tamarind `tahoe-x1` tool.

## Differences from the built-in Tamarind tool

Only what the platform forces or tracking needs:

- **Resources are one declaration.** The built-in picked the GPU and memory by `modelSize` (70m: L4 / 24Gi; 1b: L40S / 32Gi;
  3b: L40S / 64Gi, plus 60Gi of disk). A decorator takes one value, so training and serving declare **L40S / 32Gi**, the
  size-safe maximum for the two baked sizes (70m therefore uses a bigger GPU than it needs). The 60Gi disk cannot be set; the
  custom-tool default (20Gi) applies, which is enough because the checkpoints are in the image, not staged to disk.
  Time limit 16 h (the built-in set none, so the platform default of 16 h applied).
- **No 3B by default.** The checkpoints are baked into the image (the runtime has no network; the built-in fetched them from a
  private bucket at job start). The 3B checkpoint is 10.9 GB, and with the 1B (5.4 GB) it would take the image past the 20 GB
  the custom-tool template says images should stay under. `modelSize` therefore offers `70m` and `1b`. To add 3B: build with
  `--build-arg TAHOE_SIZES=70m,1b,3b`, add `"3b"` to the `modelSize` options in `config.json`, and raise `memory` to `64Gi`
  in `train.py` and `config.json` (the built-in's 3B memory).
- The best epoch is saved through `tm.checkpoint` as it happens and the registered model is that checkpoint directory
  (`model/classifier.pt` inside it; the built-in registered a single file `classifier.pt`, and the SDK needs a directory).
- The training job reports the best epoch's validation metrics. It does **not** embed and label every cell afterwards, and writes
  no `results.h5ad`, `embeddings.npy`, `cells.csv`, viewer store, `metrics.json` or `history.json` (it writes
  `training_summary.json`). Run the predictor on the same file to get those. The built-in also set the job's `Score` and
  `Info` fields after registering the model; a custom tool cannot.
- The serving job writes `predictions.csv` (the SDK's file) as well as the built-in's `cells.csv`; `results.h5ad`,
  `embeddings.npy` and `summary.json` are not declared as `producedOutputs` (a hand-written block that differs from the
  decorators fails the platform build).
- Two fixes to inputs the built-in mishandled; every other run behaves as before. (1) The label check (at least 2 cell types, at
  least 5 cells each) counts labels after stripping whitespace, as the training does: the built-in counted `alpha` and ` alpha`
  as two types and then trained them as one. (2) A run of exactly 10 optimizer steps (for example 5 epochs of 2 batches) used
  to crash building the learning-rate schedule (PyTorch divides by zero for a zero-length warmup at that total); it now
  uses a warmup share of 0.11 instead of 0.1 for that one total.
- Input errors print the built-in's `TamarindInputError:` message and exit 2.

## Build notes

The image installs the same pinned stack as the built-in image (`constraints.txt`, upstream's release-image versions), the
upstream `tahoe_x1` package from commit `167cc19fce5888c7738b0f73f61cb4a8d3d1d457` (its `tahoe_x1/` tree is identical to the
one in Tamarind's built-in image) and flash-attn's compiled extension copied out of upstream's public release image
(`ghcr.io/tahoebio/tahoe-x1@sha256:d6975338...`, anonymous pull works). `bake_weights.py` downloads the checkpoints and builds
the gene-symbol table at build time, verifying each file against `weights_manifest.json` (size and sha256). The build needs the
network; the running tool does not.

## Upstream and licences

- Code: [tahoebio/tahoe-x1](https://github.com/tahoebio/tahoe-x1) @ `167cc19fce5888c7738b0f73f61cb4a8d3d1d457`,
  **Apache-2.0**. The data-reading code in `tahoe_tool/` is Tamarind's own, vendored from `tamarind-utils` @ `902329d6`
  (file headers say which lines).
- Weights: [tahoebio/Tahoe-x1](https://huggingface.co/tahoebio/Tahoe-x1) on Hugging Face @
  `d218a580b9c2500ae9dfc8367a398545e6f017a8`; the model card declares **apache-2.0** (the owner's own repo; the weights are
  not described separately).
- Gene symbols: GENCODE v44 (basic annotation) with HGNC symbols filling unnamed IDs, as the built-in table. The HGNC file is the
  2026-10-06 monthly archive (pinned by sha256); the built-in table used an HGNC snapshot that is not in the archive, so this
  table names 43,763 of the 62,710 vocabulary genes where the built-in names 43,796 (33 antisense/lncRNA symbols missing).
  Only a file that names its genes by symbol is affected; Ensembl IDs map directly.

## Develop locally (CPU, no Docker)

```bash
uv venv --python 3.11 .venv
grep -v -i -E "^(torch|torchvision|triton|nvidia-)" constraints.txt > /tmp/constraints-cpu.txt
uv pip install --python .venv/bin/python -c /tmp/constraints-cpu.txt torch==2.5.1 llm-foundry mosaicml mosaicml-streaming \
  transformers scanpy anndata h5py umap-learn scikit-learn safetensors omegaconf boto3 pandas numpy scipy einops pytest "setuptools<81" \
  https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz
uv pip install --python .venv/bin/python --no-deps https://github.com/tahoebio/tahoe-x1/archive/167cc19fce5888c7738b0f73f61cb4a8d3d1d457.tar.gz
.venv/bin/python -m pytest tests -q
```

The tests generate a tiny random-weight checkpoint in the real upstream architecture and a small labelled matrix in code,
train for a few epochs, serve the artifact, and run `dev/check_conformance.py`. They replace flash-attn (GPU only) with PyTorch
attention. `tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
