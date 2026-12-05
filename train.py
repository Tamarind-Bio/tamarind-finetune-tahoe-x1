"""Tahoe-x1 cell-type classifier: fine-tune on your own labelled cells, watch the curves, serve the model.

Port of the built-in tahoe-x1-finetune (training) and tahoe-x1-inference (serving) tools, tamarind-utils @ 902329d6
(run_scripts/run_tahoe_x1.py), reporting through tm_track. The algorithm, defaults and data preparation are the built-in's;
see README.md for the differences. Inputs arrive as environment variables (and /app/inputs/), hyperparameters through
tm.hyperparameters(). Decorator arguments are literals: the platform reads this file without importing it.
"""

import json
import os
import sys
from pathlib import Path

import tamarind as tm

import tm_track
from tahoe_tool import core
from tahoe_tool import singlecell_io as scio


@tm.training_run(
    gpu="L40S",          # the size-safe maximum for the baked sizes (70m, 1b): the built-in's default for 1b is L40S / 32Gi
    memory="32Gi",
    cpu=4,
    timeout_hours=16,    # the built-in sets no hard timeout, so the platform default of 16 h applied
    hyperparameters={
        # The form settings of the built-in tahoe-x1-finetune (job_settings.js at the website pin): same names, defaults, bounds.
        "epochs": tm.Int(5, 1, 20, display_name="Epochs",
                         description="Passes over the training cells. The model kept is the epoch with the best score on a 10% hold-out."),
        "trainLayers": tm.Int(2, 0, 4, display_name="Layers to finetune",
                              description="How many of the model's last layers to train along with the classifier. 0 trains the classifier only."),
    },
    objective=("val/macro_f1", "max"),   # the built-in keeps the epoch with the best validation macro-F1
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/macro_f1"},
        {"type": "curve", "metric": "val/accuracy"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "curve", "metric": "train/epoch_loss"},
        {"type": "distribution", "metric": "val/macro_f1"},
        {"type": "distribution", "metric": "val/accuracy"},
        {"type": "scatter", "metric": "val/macro_f1", "x": "trainLayers"},
        {"type": "scatter", "metric": "val/macro_f1", "x": "epochs"},
    ],
)
def main():
    hp = tm.hyperparameters()
    try:
        result = core.train(
            counts_file=os.environ.get("countsFile", ""),
            label_column=core.column_name(os.environ.get("labelColumn"), "label column"),
            model_size=os.environ.get("modelSize") or "1b",
            gene_column=core.column_name(os.environ.get("geneColumn"), "gene column"),
            counts_layer=core.column_name(os.environ.get("countsLayer"), "counts layer"),
            hp=hp,
        )
    except scio.InputError as exc:
        scio.fail(exc)
    # The pretrained checkpoint this run started from, spelled as the public Hugging Face repository the image bakes it
    # from does (weights_manifest.json, bake_weights.py), not as the form labels it.
    tm.base_model(f"tahoebio/Tahoe-x1/{result['model_size']}-model")
    # Final numbers at the best checkpoint's step, so the registered model carries them (step-less scores do not).
    tm_track.log_final(result["best_metrics"], result["best_step"])
    summary = {k: result[k] for k in ("best_epoch", "best_step", "model_size", "epochs", "train_layers", "classes",
                                      "train_cells", "validation_cells", "train_seconds", "history", "stats")}
    with open(tm.run_dir() / "training_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(json.dumps({"best_epoch": result["best_epoch"], "train_cells": result["train_cells"],
                      "validation_cells": result["validation_cells"], **result["best_metrics"]}), flush=True)


@tm.predictor(
    gpu="L40S",          # tahoe-x1-inference's base resources: L40S, 32Gi (the built-in's per-size conditions cannot be expressed)
    memory="32Gi",
    inputs=[
        {"name": "countsFile", "type": "file", "extension": ["h5ad", "h5", "zip"], "required": True, "displayName": "Count matrix",
         "descr": "Single-cell counts as an .h5ad file, a 10x .h5 file, or a zipped 10x MTX folder. Up to 5 GB and 100,000 cells. Use raw counts, not normalized values."},
        {"name": "geneColumn", "type": "text", "required": False, "displayName": "Gene ID column",
         "descr": "Gene-metadata column that holds Ensembl IDs or gene symbols, if the gene names don't. Tahoe-x1 reads human genes."},
        {"name": "countsLayer", "type": "text", "required": False, "displayName": "Counts layer",
         "descr": "Layer that holds the raw counts, if the main matrix holds normalized values."},
    ],
    outputs={"cell_id": "string", "tahoe_x1_label": "string", "tahoe_x1_label_score": "number"},
)
class TahoeX1Classifier:
    """Labels every cell of a count matrix with the classifier this tool trained (the built-in tahoe-x1-inference)."""

    def load(self, artifact_dir):
        self.classifier = core.Classifier()
        self.classifier.load(artifact_dir)

    def predict(self, inputs):
        # Non-file inputs arrive in inputs.json; fall back to the environment variable of the same name.
        def value(name):
            return inputs.get(name) or os.environ.get(name)

        predictions = os.environ.get("TAMARIND_PREDICTIONS_FILE")
        out_dir = Path(predictions).parent if predictions else tm.run_dir()
        # Beside predictions.csv: results.h5ad, embeddings.npy, cells.csv, summary.json (the built-in's files).
        return self.classifier.predict(value("countsFile"), value("geneColumn"), value("countsLayer"), out_dir=str(out_dir))


if __name__ == "__main__":
    sys.exit(main())
