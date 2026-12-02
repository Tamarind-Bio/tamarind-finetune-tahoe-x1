"""Tahoe-x1 cell-type classifier: model loading, data preparation, the training loop and inference.

Source: tamarind-utils run_scripts/run_tahoe_x1.py at 902329d6fde8543587ff656785029af3b68cfbf8 (Tamarind's own code),
ported from the built-in tahoe-x1-finetune and tahoe-x1-inference tools. The helpers below that are carried from that file
(log, seed_everything, load_configs, build_model, gene_table, tokenize, make_loader, _seed_worker, cls_embeddings,
embed_and_classify, trainable_names, make_head, prepare, gpu_stats, _split, _macro_f1, _evaluate) are verbatim. Changes
are marked "tamarind-finetune:":
  * the embed mode (base-model embeddings) stays on the built-in tahoe-x1 tool and is not carried;
  * the base checkpoint is read from the image (baked at build time) instead of being fetched from a private bucket;
  * the training loop reports through tm_track and saves a checkpoint when the validation macro-F1 improves;
  * run_finetune / run_inference are re-shaped as train() and the predictor class (train.py calls both).
tahoe_x1 (upstream, Apache-2.0) is installed in the image from a pinned commit and imported lazily.
"""
import math
import os
import random
import time
import types

import numpy as np
import pandas as pd

from . import singlecell_io as scio

TOOL = "tahoe-x1"
# One output key for every size, so results.h5ad / cells.csv columns are fixed (X_tahoe_x1,
# tahoe_x1_label, tahoe_x1_label_score); summary.json carries model_size.
MODEL_KEY = "tahoe_x1"
MODEL_SIZES = ("70m", "1b", "3b")
# tamarind-finetune: the checkpoints are baked into the image (Dockerfile, bake_weights.py), not fetched at run time.
WEIGHTS_ROOT = os.environ.get("TAHOE_X1_WEIGHTS", "/opt/tahoe-x1/weights")
GENE_TABLE = os.environ.get("TAHOE_X1_GENE_TABLE", "/opt/tahoe-x1/gene_symbols.tsv")
CLASSIFIER_FILE = "classifier.pt"
CLASSIFIER_FORMAT = 1
SEED = 0
MIN_GENES = 500
# Caps checked from the file's headers before anything loads, as for Geneformer. Sized to the smallest
# T2 pod (24Gi, the 70M model on an L4): loading keeps the uploaded matrix, its raw-counts copy and the
# gene-mapped copy at once, and embedding keeps every cell's 2048-dim vector (plus a concatenated copy)
# until results.h5ad is written. 20k PBMCs ran well inside it on staging.
MAX_CELLS = 100_000
MAX_INPUT_BYTES = 6 * 1024**3
# Per-size batch sizes, chosen so the largest context (2048 tokens for 3B) fits a 48 GB L40S
# with the activations of the trained blocks kept for backward.
EMBED_BATCH = {"70m": 128, "1b": 64, "3b": 32}
TRAIN_BATCH = {"70m": 64, "1b": 32, "3b": 16}
VALIDATION_FRACTION = 0.1
HEAD_LR = 1e-3
BLOCK_LR = 2e-5


def log(msg):
    print(f"[tahoe-x1] {msg}", flush=True)


def seed_everything(seed=SEED):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_configs(model_dir):
    """(vocab, model config, collator config) as ComposerTX.from_hf sets them up for inference.

    Read before the model is built, so a matrix the model cannot read fails in seconds.
    """
    from omegaconf import OmegaConf as om
    from tahoe_x1.tokenizer import GeneVocab

    vocab = GeneVocab.from_file(os.path.join(model_dir, "vocab.json"))
    collator_config = om.load(os.path.join(model_dir, "collator_config.yml"))
    model_config = om.load(os.path.join(model_dir, "model_config.yml"))
    if model_config["attn_config"]["attn_impl"] == "triton":
        model_config["attn_config"]["attn_impl"] = "flash"
        model_config["attn_config"]["use_attn_mask"] = False
    model_config["do_mlm"] = False
    model_config["return_gene_embeddings"] = False
    # The 3B checkpoint was trained with a drug token. Customer data carries no drug, so it is
    # dropped exactly as from_hf(use_chem_inf=False) does.
    if collator_config.get("use_chem_token", False):
        collator_config["use_chem_token"] = False
        del model_config["chemical_encoder"]
        del collator_config["drug_to_id_path"]
    return vocab, model_config, collator_config


def build_model(model_dir, model_config, collator_config):
    import torch
    from safetensors.torch import load_file
    from tahoe_x1.model import ComposerTX

    model = ComposerTX(model_config=model_config, collator_config=collator_config)
    # strict=False only to drop the 3B checkpoint's chemical-encoder weights, which load_configs
    # removed from the architecture; anything else missing is an error.
    result = model.load_state_dict(load_file(os.path.join(model_dir, "model.safetensors")), strict=False)
    if result.missing_keys or any(not k.startswith("model.chem_encoder.") for k in result.unexpected_keys):
        raise RuntimeError(f"checkpoint does not match the model: {result}")
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval()
    return model


def gene_table(vocab, symbols_path=None):
    """map_genes' vocabulary: the model's Ensembl IDs, with GENCODE / HGNC symbols where known."""
    symbols_path = symbols_path or GENE_TABLE
    ids = [g for g in vocab.get_stoi() if g.startswith("ENSG")]
    table = pd.DataFrame({"ensembl_id": ids})
    if os.path.exists(symbols_path):
        symbols = pd.read_csv(symbols_path, sep="\t", dtype=str).dropna()
        table = table.merge(symbols[["ensembl_id", "symbol"]].drop_duplicates("ensembl_id"), on="ensembl_id", how="left")
    return table


def tokenize(mapped, vocab):
    """Vocabulary ids for the mapped genes (var_names are Ensembl IDs after map_genes)."""
    ids = np.array([vocab[g] for g in mapped.var_names], dtype=int)
    if (ids < 0).any():
        raise RuntimeError("map_genes returned a gene outside the model vocabulary")
    return ids


def make_loader(counts, gene_ids, vocab, collator_cfg, batch_size, shuffle=False):
    import torch
    from tahoe_x1.data import CountDataset, DataCollator

    dataset = CountDataset(counts, gene_ids, cls_token_id=vocab["<cls>"], pad_value=collator_cfg["pad_value"])
    collate = DataCollator(
        vocab=vocab,
        drug_to_id_path=collator_cfg.get("drug_to_id_path", None),
        do_padding=collator_cfg.get("do_padding", True),
        unexp_padding=False,
        pad_token_id=collator_cfg.pad_token_id,
        pad_value=collator_cfg.pad_value,
        do_mlm=False,
        do_binning=collator_cfg.get("do_binning", True),
        log_transform=collator_cfg.get("log_transform", False),
        target_sum=collator_cfg.get("target_sum"),
        mlm_probability=collator_cfg.mlm_probability,
        mask_value=collator_cfg.mask_value,
        max_length=collator_cfg.get("max_length", 1024),
        sampling=collator_cfg.sampling,
        num_bins=collator_cfg.get("num_bins", 51),
        right_binning=collator_cfg.get("right_binning", False),
        keep_first_n_tokens=collator_cfg.get("keep_first_n_tokens", 1),
        use_chem_token=collator_cfg.get("use_chem_token", False),
        # Each cell's row index in `counts`, so a shuffled training batch can find its labels.
        reserve_keys=["id"],
    )
    generator = torch.Generator()
    generator.manual_seed(SEED)
    workers = min(4, os.cpu_count() or 1)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, collate_fn=collate, shuffle=shuffle, drop_last=False,
        num_workers=workers, pin_memory=True, prefetch_factor=4 if workers else None,
        generator=generator, worker_init_fn=_seed_worker, persistent_workers=False,
    )


def _seed_worker(worker_id):
    import torch

    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def cls_embeddings(model, batch, collator_cfg):
    """Raw (unnormalized) CLS embeddings for one collated batch."""
    import torch

    device = next(model.parameters()).device
    genes = batch["gene"].to(device)
    out = model.model(
        genes=genes,
        values=batch["expr"].to(device),
        gen_masks=batch["gen_mask"].to(device),
        key_padding_mask=~genes.eq(collator_cfg["pad_token_id"]),
        skip_decoders=True,
    )
    return out["cell_emb"].to(torch.float32)


def embed_and_classify(model, loader, collator_cfg, head=None):
    """L2-normalized cell embeddings (upstream's convention) and, with a head, class probabilities."""
    import torch

    embs, probs = [], []
    model.eval()
    if head is not None:
        head.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        for i, batch in enumerate(loader):
            emb = cls_embeddings(model, batch, collator_cfg)
            if head is not None:
                probs.append(torch.softmax(head(emb).float(), dim=-1).cpu())
            embs.append(emb.cpu())
            if i % 50 == 0:
                log(f"embedded {min((i + 1) * loader.batch_size, len(loader.dataset))}/{len(loader.dataset)} cells")
    emb = torch.cat(embs).numpy()
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    return emb.astype(np.float32), (torch.cat(probs).numpy() if probs else None)


def trainable_names(model, train_layers):
    """Names of the backbone parameters fine-tuning updates: the last `train_layers` blocks + final norm."""
    if train_layers == 0:
        return []
    encoder = model.model.transformer_encoder
    n = len(encoder.layers)
    prefixes = [f"model.transformer_encoder.layers.{i}." for i in range(n - train_layers, n)]
    if getattr(encoder, "use_norm", False):
        prefixes.append("model.transformer_encoder.norm.")
    return [name for name, _ in model.named_parameters() if name.startswith(tuple(prefixes))]


def make_head(d_model, n_classes):
    import torch.nn as nn

    return nn.Sequential(nn.Dropout(0.1), nn.Linear(d_model, n_classes))


def prepare(job, vocab, collator_cfg):
    """(original AnnData, mapped AnnData, gene ids, gene stats). Raises scio.InputError."""
    original, working = scio.load_job_input(job, max_cells=MAX_CELLS, max_bytes=MAX_INPUT_BYTES)
    mapped, stats = scio.map_genes(working, gene_table(vocab), target="ensembl",
                                   gene_column=job.get("gene_column"), min_genes=MIN_GENES, species="human")
    stats["counts_source"] = working.uns.get("tamarind_counts_source", "X")
    expressed = np.diff(mapped.X.indptr)
    stats["median_genes_per_cell"] = int(np.median(expressed))
    stats["cells_without_genes"] = int((expressed == 0).sum())
    if stats["cells_without_genes"] == mapped.n_obs:
        raise scio.InputError("No cell expresses any of the genes this model knows. Check the gene IDs.")
    stats["context_length"] = int(collator_cfg.get("max_length", 1024))
    return original, mapped, tokenize(mapped, vocab), stats


def gpu_stats(started):
    import torch

    stats = {"runtime_seconds": round(time.time() - started, 1)}
    if torch.cuda.is_available():
        stats["gpu"] = torch.cuda.get_device_name(0)
        stats["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    return stats


def _split(labels, fraction=VALIDATION_FRACTION, seed=SEED):
    """Stratified train/validation indices; every class keeps at least one training cell."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    for cls in pd.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        n_val = int(round(len(idx) * fraction))
        n_val = min(max(n_val, 1), len(idx) - 1)
        val.extend(idx[:n_val])
        train.extend(idx[n_val:])
    return np.sort(np.array(train)), np.sort(np.array(val))


def _macro_f1(y_true, y_pred, n_classes):
    scores = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        if tp + fp + fn:
            scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)) if scores else 0.0


def _evaluate(model, head, loader, collator_cfg, targets, n_classes):
    _, probs = embed_and_classify(model, loader, collator_cfg, head)
    pred = probs.argmax(1)
    return {"accuracy": float(np.mean(pred == targets)), "macro_f1": _macro_f1(targets, pred, n_classes)}


# ---------------------------------------------------------------------------------------------
# tamarind-finetune: baked weights, settings, training loop with reporting, inference
# ---------------------------------------------------------------------------------------------

SINGLECELL_MAX_INPUT_BYTES = 5 * 1024**3  # the built-in's upload ceiling (singlecell_inputs.py:27)
INPUT_EXTENSIONS = (".h5ad", ".h5", ".zip")
SETTING_BOUNDS = {"epochs": (1, 20), "trainLayers": (0, 4)}  # job_settings.js tahoe-x1-finetune at the website pin


def baked_sizes():
    """The model sizes whose checkpoint is in this image (the Dockerfile's TAHOE_SIZES build argument)."""
    return [s for s in MODEL_SIZES if os.path.isfile(os.path.join(WEIGHTS_ROOT, f"{s}-model", "model.safetensors"))]


def stage_weights(size):
    """The local folder holding the `size` checkpoint.

    tamarind-finetune: the built-in fetched it from a private bucket at job start (models_fetch.stage_model); here it
    was baked into the image at build time, so this only checks that it is there.
    """
    local = os.path.join(WEIGHTS_ROOT, f"{size}-model")
    if not os.path.isfile(os.path.join(local, "model.safetensors")):
        raise scio.InputError(
            f"The {size} Tahoe-x1 checkpoint is not in this tool's image (it has: {', '.join(baked_sizes()) or 'none'}). "
            "Choose one of those, or rebuild the image with the size added (see README).")
    # Nothing below may reach the Hub; the pod has no egress to it.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return local


def check_settings(model_size, hp):
    """The built-in's get_inputs validation (choice_setting / whole_number_setting)."""
    size = model_size or "1b"
    if size not in MODEL_SIZES:
        raise scio.InputError(f"Model size must be one of {', '.join(MODEL_SIZES)}, got {size!r}.")
    out = {"modelSize": size}
    for key, (low, high) in SETTING_BOUNDS.items():
        number = float(hp[key])
        if not math.isfinite(number) or number != int(number) or not low <= number <= high:
            raise scio.InputError(f"{key} must be a whole number from {low} to {high}, got {hp[key]!r}.")
        out[key] = int(number)
    return out


def resolve_input_file(value, name, extensions=INPUT_EXTENSIONS):
    """The staged file for input `name`. `value` is the input's value (a path, or a name under /app/inputs/)."""
    from pathlib import Path

    value = (value or os.environ.get(name) or "").strip()
    inputs_dir = Path(os.environ.get("TAMARIND_INPUTS_DIR", "/app/inputs"))
    path = None
    for candidate in ([Path(value), inputs_dir / value, inputs_dir / Path(value).name] if value else []):
        if candidate.is_file():
            path = candidate
            break
    if path is None and inputs_dir.is_dir():
        found = sorted(p for p in inputs_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
        named = [p for p in found if p.name.startswith(name)]
        path = (named or found or [None])[0]
    if path is None:
        raise scio.InputError("Upload a count matrix: an .h5ad file, a 10x .h5 matrix, or a zipped 10x MTX folder.")
    if path.suffix.lower() not in extensions:
        raise scio.InputError(f"Unsupported file type {path.suffix.lower() or '(none)'} for the count matrix. "
                              "Upload an .h5ad file, a 10x .h5 matrix, or a zipped 10x MTX folder (.zip).")
    size = path.stat().st_size
    if size == 0:
        raise scio.InputError("The count-matrix file is empty.")
    if size > SINGLECELL_MAX_INPUT_BYTES:
        raise scio.InputError("The count-matrix file is larger than 5 GB.")
    return str(path)


def column_name(value, label):
    """A metadata column or layer name: a short plain string, or None when blank (singlecell_inputs.column_name_setting)."""
    import re

    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    value = str(value).strip()
    if len(value) > 128 or re.search(r"[\x00-\x1f\x7f]", value):
        raise scio.InputError(f"The {label} must be a plain column name of at most 128 characters.")
    return value


def make_job(path, gene_column=None, counts_layer=None, label_column=None):
    """The job dict the built-in's staging wrote to sc_input/job.json, for load_job_input / prepare."""
    return {"input_path": path, "input_format": scio.detect_format(path), "gene_column": gene_column,
            "counts_layer": counts_layer, "label_column": label_column}


ONE_CYCLE_PCT_START = 0.1  # the built-in's warmup share (run_tahoe_x1.py:369)


def one_cycle_pct_start(total_steps, pct_start=ONE_CYCLE_PCT_START):
    """OneCycleLR's pct_start for a run of `total_steps` optimizer steps: the built-in's 0.1, except where that crashes.

    PyTorch (2.5.1) ends the warmup at pct_start * total_steps - 1. With exactly 10 total steps that is step 0, a
    zero-length phase, and building the scheduler divides by zero, so a run of 10 steps (5 epochs of 2 batches, say) failed
    before its first batch. For that one total the share is 0.11 (a warmup of a tenth of a step); every other run keeps 0.1.
    """
    if abs(pct_start * total_steps - 1) < 1e-9:
        return pct_start + 0.01
    return pct_start


def check_labels(labels, label_col):
    """The built-in's class-count validation (check_obs_column: 2 or more labels, 5 or more cells each), run on the labels
    as they are TRAINED on, i.e. after whitespace normalization (strip), whichever spelling `labels` arrives in.

    The built-in ran it on the raw column, so "alpha" and " alpha" counted as two labels (and passed a 2-class check) and then
    collapsed into one class in train(), or a class split by whitespace fell below the 5-cell minimum.
    """
    normalized = pd.Series(labels, dtype=object).astype(str).str.strip()
    holder = types.SimpleNamespace(obs=pd.DataFrame({label_col: normalized}))  # check_obs_column reads .obs only
    scio.check_obs_column(holder, label_col, "label", min_classes=2, min_per_class=5)


def classifier_state(best_state, size, train_layers, classes, label_col):
    """The dict run_finetune saved as classifier.pt (run_tahoe_x1.py:410-418), which run_inference reads."""
    return {"format": CLASSIFIER_FORMAT, "model_size": size, "train_layers": train_layers, "classes": classes,
            "label_column": label_col, "head": best_state["head"], "backbone": best_state["backbone"]}


def train(*, counts_file, label_column, model_size, gene_column, counts_layer, hp, ckpt_writer=None):
    """The built-in's run_finetune (run_tahoe_x1.py:327-435) with reporting; no final scoring of every cell.

    ckpt_writer(step, metrics, save_fn, sidecar, sidecar_name): tm_track.save_checkpoint, injected for tests.
    """
    import torch

    import tm_track

    s = check_settings(model_size, hp)
    size, epochs, train_layers = s["modelSize"], s["epochs"], s["trainLayers"]
    if not label_column:
        raise scio.InputError("Choose the cell metadata column that holds the cell types to learn.")
    job = make_job(resolve_input_file(counts_file, "countsFile"), gene_column, counts_layer, label_column)
    seed_everything()
    model_dir = stage_weights(size)
    vocab, model_cfg, coll_cfg = load_configs(model_dir)
    original, mapped, gene_ids, stats = prepare(job, vocab, coll_cfg)
    del original  # the built-in kept it for results.h5ad; training writes none
    label_col = job["label_column"]
    if label_col not in mapped.obs.columns:
        raise scio.InputError(f"The label column '{label_col}' is not in the cell metadata (obs).")
    raw = mapped.obs[label_col]
    labelled = raw.notna() & (raw.astype(str).str.strip() != "")
    labels = raw[labelled].astype(str).str.strip().values
    classes = sorted(pd.unique(labels).tolist())
    check_labels(labels, label_col)
    if len(classes) > 1000:
        raise scio.InputError(f"The label column '{label_col}' has {len(classes)} labels; train on at most 1000.")
    class_index = {c: i for i, c in enumerate(classes)}
    targets_all = np.array([class_index[c] for c in labels])
    rows = np.flatnonzero(labelled.values)
    train_idx, val_idx = _split(targets_all)
    log(f"{len(classes)} labels, {len(train_idx)} training and {len(val_idx)} validation cells")
    # Which cells were trained and validated on, by cell id (a DataFrame's index is not fingerprinted).
    ids = pd.DataFrame({"cell_id": mapped.obs_names.astype(str)[rows]})
    tm_track.log_dataset_safe(ids.iloc[train_idx], "train", name="tahoe-x1 train cells", key="cell_id")
    tm_track.log_dataset_safe(ids.iloc[val_idx], "validation", name="tahoe-x1 validation cells", key="cell_id")
    model = build_model(model_dir, model_cfg, coll_cfg)

    counts = mapped.X.tocsr()
    train_loader = make_loader(counts[rows[train_idx]], gene_ids, vocab, coll_cfg, TRAIN_BATCH[size], shuffle=True)
    val_loader = make_loader(counts[rows[val_idx]], gene_ids, vocab, coll_cfg, EMBED_BATCH[size])
    y_train = torch.as_tensor(targets_all[train_idx])

    device = next(model.parameters()).device
    head = make_head(model.model.d_model, len(classes)).to(device)
    names = set(trainable_names(model, train_layers))
    for name, param in model.named_parameters():
        param.requires_grad = name in names
    blocks = [p for n, p in model.named_parameters() if n in names]
    groups = [{"params": list(head.parameters()), "lr": HEAD_LR}]
    if blocks:
        groups.append({"params": blocks, "lr": BLOCK_LR})
    params = list(head.parameters()) + blocks
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in groups], total_steps=max(steps, 1),
        pct_start=one_cycle_pct_start(max(steps, 1)))
    # Inverse-frequency weights so a rare cell type still moves the loss.
    freq = np.bincount(targets_all[train_idx], minlength=len(classes)).astype(np.float32)
    weights = torch.as_tensor(freq.sum() / (len(classes) * np.maximum(freq, 1)), device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    save = ckpt_writer or tm_track.save_checkpoint
    stride = tm_track.Stride(total_steps=steps)
    tracker = tm_track.Best("val/macro_f1", "max")
    best, best_state, history, step = None, None, [], 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        # The backbone stays in eval mode (no dropout), trained blocks included; only the head drops out.
        model.eval()
        head.train()
        seen, total = 0, 0.0
        for batch in train_loader:
            idx = torch.as_tensor(batch["id"])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                logits = head(cls_embeddings(model, batch, coll_cfg))
            loss = loss_fn(logits.float(), y_train[idx].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            loss_value = float(loss)
            seen += len(idx)
            total += loss_value * len(idx)
            step += 1
            if stride(step):
                tm_track.log({"train/loss": loss_value, "train/lr": lr}, step=step)
        metrics = _evaluate(model, head, val_loader, coll_cfg, targets_all[val_idx], len(classes))
        metrics.update(epoch=epoch, train_loss=total / max(seen, 1))
        history.append(metrics)
        log(f"epoch {epoch}/{epochs}: loss {metrics['train_loss']:.4f}, "
            f"validation accuracy {metrics['accuracy']:.4f}, macro F1 {metrics['macro_f1']:.4f}")
        logged = {"train/epoch_loss": metrics["train_loss"], "val/accuracy": metrics["accuracy"],
                  "val/macro_f1": metrics["macro_f1"], "epoch": epoch}
        tm_track.log(logged, step=step)
        if best is None or metrics["macro_f1"] > best["macro_f1"]:
            best = metrics
            best_state = {
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                "backbone": {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in names},
            }
            tracker.update(logged, step)
            meta = {"model_size": size, "train_layers": train_layers, "classes": classes, "label_column": label_col,
                    "best_epoch": epoch}
            state = classifier_state(best_state, size, train_layers, classes, label_col)

            def write(path, state=state):
                os.makedirs(path, exist_ok=True)
                torch.save(state, os.path.join(path, CLASSIFIER_FILE))

            # The platform registers only the winning checkpoint directory: it holds the whole classifier.
            save(step, logged, write, sidecar=meta)
    return {"best_step": tracker.step, "best_epoch": best["epoch"],
            "best_metrics": {"val/accuracy": best["accuracy"], "val/macro_f1": best["macro_f1"]},
            "classes": classes, "history": history, "train_cells": int(len(train_idx)),
            "validation_cells": int(len(val_idx)), "train_layers": train_layers, "model_size": size, "epochs": epochs,
            "train_seconds": round(time.time() - t0, 1), "stats": stats}


class Classifier:
    """The built-in tahoe-x1-inference (run_tahoe_x1.py:438-467) behind load() / predict()."""

    def load(self, artifact_dir):
        import torch

        path = os.path.join(str(artifact_dir), CLASSIFIER_FILE)
        try:
            saved = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise scio.InputError(f"The trained model could not be read ({scio._short(exc)}). Train it again.")
        if not isinstance(saved, dict) or saved.get("format") != CLASSIFIER_FORMAT or saved.get("model_size") not in MODEL_SIZES:
            raise scio.InputError("This trained model was not made by Tahoe-x1 fine-tuning. Pick a Tahoe-x1 model.")
        self.size, self.classes = saved["model_size"], list(saved["classes"])
        self.label_column = saved.get("label_column")
        seed_everything()
        model_dir = stage_weights(self.size)
        self.vocab, model_cfg, self.coll_cfg = load_configs(model_dir)
        self.model = build_model(model_dir, model_cfg, self.coll_cfg)
        missing = set(saved["backbone"]) - {n for n, _ in self.model.named_parameters()}
        if missing:
            raise RuntimeError(f"classifier carries parameters the {self.size} model lacks: {sorted(missing)[:5]}")
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if n in saved["backbone"]:
                    p.copy_(saved["backbone"][n].to(p.device, p.dtype))
        self.head = make_head(self.model.model.d_model, len(self.classes)).to(next(self.model.parameters()).device)
        self.head.load_state_dict(saved["head"])

    def predict(self, counts_file, gene_column=None, counts_layer=None, out_dir="."):
        """Rows: cell_id, umap_1, umap_2, tahoe_x1_label, tahoe_x1_label_score; files written to out_dir."""
        started = time.time()
        job = make_job(resolve_input_file(counts_file, "countsFile"),
                       column_name(gene_column, "gene column"), column_name(counts_layer, "counts layer"))
        original, mapped, gene_ids, stats = prepare(job, self.vocab, self.coll_cfg)
        loader = make_loader(mapped.X, gene_ids, self.vocab, self.coll_cfg, EMBED_BATCH[self.size])
        embedding, probs = embed_and_classify(self.model, loader, self.coll_cfg, self.head)
        stats.update(model_size=self.size, classes=len(self.classes), trained_on=self.label_column, **gpu_stats(started))
        _, table = scio.write_outputs(original, out_dir, TOOL, MODEL_KEY, embedding=embedding,
                                      labels=np.array(self.classes)[probs.argmax(1)], label_scores=probs.max(1),
                                      extra_summary=stats)
        return table.to_dict("records")
