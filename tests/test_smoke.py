"""CPU smoke: the REAL training path (gene mapping, the real upstream DataCollator and ComposerTX, the training loop,
checkpoints, tm_track) on a tiny generated dataset with a tiny random-weight checkpoint (the released ones are 0.3-11 GB and
use flash-attn), then the REAL predictor on the artifact the platform would register, then the conformance checker.

What is stubbed: only the pretrained weights (random, a 3-layer d_model-32 model) and the attention backend (PyTorch's, since
the released configs ask for flash-attn, which needs a GPU). Everything else is the code that runs on the platform.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("tahoe_x1")
pytest.importorskip("anndata")

import fixtures  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    fixtures.write_weights(weights)
    counts = fixtures.write_counts(tmp_path / "counts.h5ad")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fixtures.env(monkeypatch, weights, run_dir, counts, epochs=3, trainLayers=1)
    monkeypatch.chdir(ROOT)
    return {"weights": weights, "counts": counts, "run": run_dir, "tmp": tmp_path}


def _records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _registered_dir(run_dir):
    """The directory the worker registers: the best tm.checkpoint by the objective (val/macro_f1, max)."""
    records = _records(run_dir / "checkpoints.jsonl")
    return Path(max(records, key=lambda r: r["metrics"]["val/macro_f1"])["path"])


def test_training_run_reports_what_the_platform_reads(workspace):
    import train

    train.main()
    run = workspace["run"]
    steps = [r for r in _records(run / "metrics.jsonl") if "step" in r]
    assert {"train/loss", "val/macro_f1", "val/accuracy", "train/epoch_loss"} <= {k for r in steps for k in r}
    datasets = {r["role"]: r for r in _records(run / "datasets.jsonl")}
    assert set(datasets) == {"train", "validation"} and datasets["validation"]["rows"] > 0
    out = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run), "--objective", "val/macro_f1:max",
         "--require-file", "classifier.pt", "--require-file", "tamarind_sidecar.json", "--source", "train.py"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_predictor_serves_the_registered_artifact(workspace):
    import train

    train.main()
    run, tmp = workspace["run"], workspace["tmp"]
    artifact = _registered_dir(run)
    meta = json.loads((artifact / "tamarind_sidecar.json").read_text())
    assert meta["classes"] == ["alpha", "beta", "gamma"] and meta["model_size"] == "70m" and meta["train_layers"] == 1
    predictions = tmp / "predictions.csv"
    # In process (not python -m tamarind.finetune predict) so conftest's flash-attn stand-in applies; the SDK's own run() is used.
    from tamarind.finetune import predict as sdk_predict

    os.environ["TAMARIND_PREDICTIONS_FILE"] = str(predictions)
    try:
        sdk_predict.run("train.py:TahoeX1Classifier", weights_dir=artifact, inputs={"countsFile": workspace["counts"]},
                        out=predictions)
    finally:
        os.environ.pop("TAMARIND_PREDICTIONS_FILE", None)
    check = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run), "--objective", "val/macro_f1:max", "--predictions", str(predictions),
         "--columns", "cell_id,tahoe_x1_label,tahoe_x1_label_score", "--source", "train.py"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    import numpy as np
    import pandas as pd

    rows = pd.read_csv(predictions)
    assert len(rows) == 150 and set(rows["tahoe_x1_label"]) <= set(meta["classes"])  # every cell is labelled, as built-in
    assert rows["tahoe_x1_label_score"].between(0, 1).all() and {"umap_1", "umap_2"} <= set(rows.columns)
    for name in ("results.h5ad", "embeddings.npy", "cells.csv", "summary.json"):
        assert (predictions.parent / name).is_file(), name
    assert np.load(predictions.parent / "embeddings.npy").shape == (150, 32)


def test_symbol_named_genes_go_through_the_gene_table(workspace, monkeypatch):
    import train

    monkeypatch.setenv("countsFile", fixtures.write_counts(workspace["tmp"] / "symbols.h5ad", by_symbol=True))
    monkeypatch.setenv("epochs", "1")
    train.main()
    summary = json.loads((workspace["run"] / "training_summary.json").read_text())
    assert summary["stats"]["gene_id_kind"] == "symbol" and summary["stats"]["genes_used"] == fixtures.N_GENES


@pytest.mark.parametrize("variant, message", [
    ("missing_column", "not in the cell metadata"),
    # alpha / " alpha" are one class after stripping: the built-in counted them as two and trained a one-class model
    ("labels_collapse_after_stripping", "at least 2 distinct values"),
])
def test_input_errors_leave_with_the_marker_and_exit_2(workspace, monkeypatch, capsys, variant, message):
    import train

    if variant == "missing_column":
        monkeypatch.setenv("labelColumn", "no_such_column")
    else:
        labels = ["alpha" if i % 2 else " alpha" for i in range(150)]
        monkeypatch.setenv("countsFile", fixtures.write_counts(workspace["tmp"] / "collapse.h5ad", labels=labels))
        monkeypatch.setenv("epochs", "1")  # keeps the run short if the check ever lets it through
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "TamarindInputError: " in err and message in err


def test_training_runs_when_epochs_times_batches_is_ten(workspace, monkeypatch):
    """90 cells give 81 training cells = 2 batches of 64 per epoch; 5 epochs = 10 optimizer steps, where OneCycleLR's 0.1
    warmup is a zero-length phase and the scheduler divided by zero before the first batch."""
    import train

    monkeypatch.setenv("countsFile", fixtures.write_counts(workspace["tmp"] / "ninety.h5ad", n_cells=90))
    monkeypatch.setenv("epochs", "5")
    train.main()
    steps = [r["step"] for r in _records(workspace["run"] / "metrics.jsonl") if "step" in r and "val/macro_f1" in r]
    assert sorted(set(steps)) == [2, 4, 6, 8, 10]  # five epochs of two steps; log_final repeats the best step once more
