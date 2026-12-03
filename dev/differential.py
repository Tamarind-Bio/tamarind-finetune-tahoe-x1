"""Differential check: this repo's training against the built-in run_tahoe_x1.py, on the same tiny generated input.

The built-in source is not in this repo (it is Tamarind-internal). Put the two pinned files in a directory:

    U=902329d6fde8543587ff656785029af3b68cfbf8
    git -C <tamarind-utils clone> show ${U}:run_scripts/run_tahoe_x1.py   > /tmp/builtin/run_tahoe_x1.py
    git -C <tamarind-utils clone> show ${U}:run_scripts/singlecell_io.py  > /tmp/builtin/singlecell_io.py
    TAMARIND_SC_VIEWER_STORE=0 python dev/differential.py /tmp/builtin

It trains the built-in twice and this repo once with the same settings (tiny random-weight model, PyTorch attention, CPU) and
compares every epoch's train loss, validation accuracy and macro-F1, the cell counts, and the saved classifier. The built-in is
not bit-reproducible against itself on this machine, so ours must agree to within a few times that spread (rtol 1e-5);
accuracy, macro-F1 and the counts must be exactly equal. Exit 0 when all hold.
"""

import importlib
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


def main(builtin_dir):
    import torch

    import fixtures

    work = Path(tempfile.mkdtemp(prefix="tahoe-differential-"))
    weights = work / "weights"
    fixtures.write_weights(weights)
    fixtures.write_gene_table(weights / "gene_symbols.tsv")
    counts = fixtures.write_counts(work / "counts.h5ad", n_cells=150)
    os.environ["TAMARIND_RUN_DIR"] = str(work / "run")
    os.environ["TAMARIND_HYPERPARAMETERS"] = ""
    from tahoe_x1.model import blocks

    blocks.gen_flash_attn_padding_info = lambda *args, **kwargs: {}  # flash-attn is GPU only; the test model uses torch attention

    sys.path.insert(0, builtin_dir)
    builtin = importlib.import_module("run_tahoe_x1")
    builtin.stage_weights = lambda size: str(weights / f"{size}-model")
    builtin.GENE_TABLE = str(weights / "gene_symbols.tsv")
    job = {"input_path": counts, "input_format": "h5ad", "gene_column": None, "counts_layer": None, "label_column": "cell_type",
           "settings": {"modelSize": "70m", "epochs": 3, "trainLayers": 1}}
    runs = []
    for tag in ("a", "b"):
        out = work / f"builtin-{tag}"
        out.mkdir()
        builtin.seed_everything()
        builtin.run_finetune(job, str(out))
        import json

        runs.append((json.loads((out / "metrics.json").read_text()), torch.load(out / "classifier.pt", weights_only=True)))
    (expected, expected_state), (again, _) = runs
    spread = max(abs(a["train_loss"] - b["train_loss"]) / abs(a["train_loss"]) for a, b in zip(expected["history"], again["history"]))
    print(f"built-in against itself: max relative train-loss difference {spread:.2e}")

    from tahoe_tool import core

    core.WEIGHTS_ROOT = str(weights)
    core.GENE_TABLE = str(weights / "gene_symbols.tsv")
    saved = {}
    ours = core.train(counts_file=counts, label_column="cell_type", model_size="70m", gene_column=None, counts_layer=None,
                      hp={"epochs": 3, "trainLayers": 1},
                      ckpt_writer=lambda step, metrics, save_fn, sidecar=None, sidecar_name=None: saved.update(save=save_fn))
    last = work / "ours-model"
    saved["save"](last)
    got_state = torch.load(last / "classifier.pt", weights_only=True)

    problems = []
    if len(expected["history"]) != len(ours["history"]):
        problems.append("epochs differ")
    for want, have in zip(expected["history"], ours["history"]):
        for key in ("epoch", "accuracy", "macro_f1"):
            if want[key] != have[key]:
                problems.append(f"epoch {want['epoch']} {key}: built-in {want[key]!r} vs ours {have[key]!r}")
        if abs(want["train_loss"] - have["train_loss"]) > 1e-5 * abs(want["train_loss"]):
            problems.append(f"epoch {want['epoch']} train_loss: built-in {want['train_loss']!r} vs ours {have['train_loss']!r}")
    for key in ("training_cells", "validation_cells"):
        mine = ours["train_cells" if key == "training_cells" else "validation_cells"]
        if expected[key] != mine:
            problems.append(f"{key}: built-in {expected[key]} vs ours {mine}")
    for key in ("format", "model_size", "train_layers", "classes", "label_column"):
        if expected_state[key] != got_state[key]:
            problems.append(f"classifier.pt {key}: {expected_state[key]!r} vs {got_state[key]!r}")
    worst = max(float((expected_state["head"][k] - got_state["head"][k]).abs().max()) for k in expected_state["head"])
    worst_b = max(float((expected_state["backbone"][k] - got_state["backbone"][k]).abs().max()) for k in expected_state["backbone"])
    print(f"classifier.pt: max absolute difference head {worst:.2e}, trained blocks {worst_b:.2e}")
    if max(worst, worst_b) > 1e-4:
        problems.append("classifier.pt weights differ by more than 1e-4")
    print("built-in:", [(r["epoch"], round(r["train_loss"], 6), round(r["macro_f1"], 4)) for r in expected["history"]])
    print("ours    :", [(r["epoch"], round(r["train_loss"], 6), round(r["macro_f1"], 4)) for r in ours["history"]])
    for problem in problems:
        print("DIFFERENT:", problem)
    print("IDENTICAL" if not problems else f"{len(problems)} difference(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
