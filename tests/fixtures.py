"""Fixtures built in code (no data file is committed): a tiny random-weight Tahoe-x1 checkpoint folder in the layout the
image bakes (model.safetensors, vocab.json, model_config.yml, collator_config.yml), and a small labelled count matrix.

The model is the real upstream architecture (tahoe_x1.model.ComposerTX) at toy size with PyTorch attention (the released
checkpoints use flash-attn, which needs a GPU)."""

import json
import os
from pathlib import Path

import numpy as np

N_GENES = 640
SPECIALS = ["<pad>", "<cls>", "<eoc>"]
COLLATOR = """do_mlm: true
num_bins: 51
sampling: true
pad_value: -2
data_style: both
do_binning: true
do_padding: true
mask_value: -1
max_length: 96
right_binning: false
mlm_probability: 0.5
use_junk_tokens: false
pad_token_id: 0
"""
MODEL = """mvc:
  arch_style: inner product
  query_activation: sigmoid
  scaled_dot_product: true
name: vevo_scgpt
d_model: 32
n_heads: 2
use_glu: false
n_layers: 3
attn_config:
  attn_impl: torch
  use_attn_mask: false
  attn_type: grouped_query_attention
  kv_nheads: 2
  attn_pdrop: 0
init_device: cpu
norm_config:
  eps: 1.0e-05
  norm_type: layernorm
norm_scheme: pre
gene_encoder:
  use_norm: true
cell_emb_style: cls
expansion_ratio: 2
expression_decoder:
  n_layers: 1
  n_outputs: 1
  activation: leaky_relu
expression_encoder:
  dropout: 0.1
  use_norm: true
  max_value: 512
  activation: relu
  input_emb_style: continuous
standard_scale_outputs: false
transformer_activation: relu
use_generative_training: false
use_cell_conditioned_generation: false
vocab_size: {vocab_size}
precision: fp32
"""


def ensembl_ids():
    return [f"ENSG{i + 1:011d}" for i in range(N_GENES)]


def symbols():
    return [f"GENE{i:04d}" for i in range(N_GENES)]


def write_weights(root, size="70m"):
    """root/<size>-model/{vocab.json, collator_config.yml, model_config.yml, model.safetensors}; returns the folder."""
    import torch
    from omegaconf import OmegaConf as om
    from safetensors.torch import save_file
    from tahoe_x1.model import ComposerTX

    folder = Path(root) / f"{size}-model"
    folder.mkdir(parents=True, exist_ok=True)
    vocab = {g: i for i, g in enumerate(SPECIALS + ensembl_ids())}
    (folder / "vocab.json").write_text(json.dumps(vocab))
    (folder / "collator_config.yml").write_text(COLLATOR)
    (folder / "model_config.yml").write_text(MODEL.format(vocab_size=len(vocab)))
    torch.manual_seed(7)
    model = ComposerTX(model_config=om.load(folder / "model_config.yml"), collator_config=om.load(folder / "collator_config.yml"))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(folder / "model.safetensors"))
    return folder


def write_gene_table(path):
    rows = ["ensembl_id\tsymbol"] + [f"{e}\t{s}" for e, s in zip(ensembl_ids(), symbols())]
    Path(path).write_text("\n".join(rows) + "\n")
    return str(path)


def write_counts(path, n_cells=150, seed=0, by_symbol=False, labelled=True, labels=None):
    """An .h5ad of raw integer counts: 3 cell types, each with its own block of high genes.

    `labels`: the obs cell_type column as written (default: the 3 types), e.g. with stray whitespace."""
    import anndata
    import pandas as pd
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    types = np.array(["alpha", "beta", "gamma"])[np.arange(n_cells) % 3]
    base = rng.poisson(0.4, size=(n_cells, N_GENES))
    block = N_GENES // 3
    for k, t in enumerate(["alpha", "beta", "gamma"]):
        base[np.ix_(types == t, np.arange(k * block, (k + 1) * block))] += rng.poisson(4, size=((types == t).sum(), block))
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(n_cells)])
    if labelled:
        obs["cell_type"] = types if labels is None else np.asarray(labels)
    genes = symbols() if by_symbol else ensembl_ids()
    anndata.AnnData(X=sp.csr_matrix(base.astype(np.float32)), obs=obs, var=pd.DataFrame(index=genes)).write_h5ad(path)
    return str(path)


def env(monkeypatch, weights_dir, run_dir, counts, **extra):
    from tahoe_tool import core

    gene_table = write_gene_table(Path(weights_dir) / "gene_symbols.tsv")
    monkeypatch.setattr(core, "WEIGHTS_ROOT", str(weights_dir))
    monkeypatch.setattr(core, "GENE_TABLE", gene_table)
    monkeypatch.setenv("TAHOE_X1_WEIGHTS", str(weights_dir))
    monkeypatch.setenv("TAHOE_X1_GENE_TABLE", gene_table)
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(run_dir))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.setenv("countsFile", str(counts))
    monkeypatch.setenv("labelColumn", "cell_type")
    monkeypatch.setenv("modelSize", "70m")
    for key, value in extra.items():
        monkeypatch.setenv(key, str(value))
    os.environ.pop("TAMARIND_MODE", None)
