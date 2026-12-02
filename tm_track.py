"""tm_track v1: reporting helpers shared by the Tamarind finetuning repos.

Canonical copy: ~/tamarind-repos/finetune/_shared/tm_track.py. Every repo carries an IDENTICAL copy at its
root (bash _shared/sync.sh <repo-dir>); change it in the canonical place, never in one repo.

It depends only on the `tamarind` SDK and the standard library. torch, transformers and lightning are
imported lazily inside the adapters that need them, so importing this module is cheap and safe in a
predictor-only or CPU-only process.

What it enforces, because the platform does:
  * metric names match ^[A-Za-z0-9_./:-]{1,100}$ and values are finite numbers (the UI drops the rest);
  * a series stays under 20,000 points (use Stride for per-batch logs);
  * the platform registers exactly ONE directory as the model, the best tm.checkpoint directory that holds a
    file, so save_checkpoint raises when the directory it was asked to fill is empty.

Adapters (hf_callback, lightning_callback) are verified against fakes in _shared/tests; the first real-framework
runs are the pilot (HF) and each repo's own CPU smoke (Lightning). Anything the fakes cannot show is in the ledgers.
"""

from __future__ import annotations

import csv
import importlib
import io
import json
import math
import os
import re
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import tamarind as tm

__version__ = "1"

MAX_POINTS_PER_SERIES = 20000  # the UI's cap per series (tamarind-website src/lib/finetuning/runs.js)

_BAD_CHARS = re.compile(r"[^A-Za-z0-9_./:-]+")
_NAME_OK = re.compile(r"^[A-Za-z0-9_./:-]{1,100}$")


def _warn(message: str) -> None:
    print(f"[tm_track] {message}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------- names, numbers

def metric_name(raw: Any) -> str:
    """Sanitise to the platform's metric-name regex: 'val loss' -> 'val_loss'. Never empty."""
    text = _BAD_CHARS.sub("_", str(raw).strip())
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:100] or "metric"


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    item = getattr(value, "item", None)  # numpy / torch scalars; an array of several values raises
    if callable(item):
        try:
            value = item()
        except Exception:  # noqa: BLE001
            return None
        if isinstance(value, bool):
            return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def numeric(metrics: Mapping[str, Any] | None, prefix: str = "") -> dict[str, float]:
    """The finite numbers of `metrics` under sanitised names (non-numeric and non-finite values are dropped)."""
    out: dict[str, float] = {}
    for key, value in (metrics or {}).items():
        number = _as_float(value)
        if number is None:
            continue
        out[metric_name(f"{prefix}{key}")] = number
    return out


# --------------------------------------------------------------------------------------------- logging

def log(metrics: Mapping[str, Any] | None, step: int | None = None, prefix: str = "") -> None:
    """tm.log(numeric(metrics), step=step). Never raises: a logging problem must not end a training run."""
    try:
        clean = numeric(metrics, prefix)
        if clean:
            tm.log(clean, step=None if step is None else int(step))
    except Exception as exc:  # noqa: BLE001
        _warn(f"could not log metrics: {exc}")


def log_final(metrics: Mapping[str, Any] | None, best_step: int | None = None, prefix: str = "") -> None:
    """Final scores (test metrics, say), reported so the registered model carries them.

    A step-less tm.log line is only a summary on the run page: it does NOT reach the model card when a
    checkpoint is chosen. So the metrics are logged twice: AT `best_step` (the chosen checkpoint's step, so
    they label the weights they describe) and as a step-less `final/*` summary together with `final/best_step`.
    """
    try:
        clean = numeric(metrics, prefix)
        if not clean:
            return
        if best_step is not None:
            tm.log(clean, step=int(best_step))
        summary = {metric_name(f"final/{key}"): value for key, value in clean.items()}
        if best_step is not None:
            summary["final/best_step"] = float(best_step)
        tm.log(summary)
    except Exception as exc:  # noqa: BLE001
        _warn(f"could not log final metrics: {exc}")


def log_dataset_safe(rows: Any, role: str, name: str | None = None, key: Any = None) -> None:
    """tm.log_dataset (records which rows a run trained, validated or tested on); a no-op with a note if the
    installed SDK predates it (PyPI 0.7.1 does). Never raises."""
    fn = getattr(tm, "log_dataset", None)
    if fn is None:
        _warn("this SDK has no tm.log_dataset; the dataset is not recorded (install the pinned tamarind-cli commit)")
        return
    kwargs: dict[str, Any] = {"role": role}
    if name is not None:
        kwargs["name"] = name
    if key is not None:
        kwargs["key"] = key
    try:
        fn(rows, **kwargs)
    except Exception as exc:  # noqa: BLE001
        _warn(f"tm.log_dataset({role}) failed: {exc}")


# --------------------------------------------------------------------------------------------- small helpers

class Best:
    """Tracks the best value of one objective metric. `update` is True when this observation beats the best."""

    def __init__(self, metric: str, mode: str = "max") -> None:
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")
        self.metric = metric
        self.mode = mode
        self.value: float | None = None
        self.step: int | None = None

    def update(self, metrics: Mapping[str, Any], step: int | None = None) -> bool:
        number = _as_float(metrics.get(self.metric))
        if number is None:
            return False
        better = (
            self.value is None
            or (number > self.value if self.mode == "max" else number < self.value)
        )
        if better:
            self.value = number
            self.step = step
        return better


class StepClock:
    """One increasing step axis across sub-runs that restart their own counters (replicates, CV folds, members).

        clock = StepClock()
        for replicate in replicates:
            ... tm_track.log(m, step=clock.step(local_step))
            clock.next_segment()
    """

    def __init__(self) -> None:
        self._base = 0
        self._max = -1

    def step(self, local: int) -> int:
        value = self._base + int(local)
        self._max = max(self._max, value)
        return value

    def next_segment(self) -> int:
        self._base = self._max + 1 if self._max >= 0 else 0
        return self._base


class Stride:
    """Decimation: `stride(step)` is True on every Nth step so a per-batch series stays well under the UI's
    20,000-point cap. Pass the expected number of steps; unknown totals log every step (check the cap yourself)."""

    def __init__(self, total_steps: int | None = None, max_points: int = 2000) -> None:
        self.every = max(1, math.ceil(total_steps / max_points)) if total_steps and total_steps > 0 else 1

    def __call__(self, step: int) -> bool:
        return int(step) % self.every == 0


# --------------------------------------------------------------------------------------------- checkpoints

def _holds_file(path: Path) -> bool:
    try:
        if path.is_symlink() or not path.is_dir():
            return False
        for root, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
            for name in files:
                full = os.path.join(root, name)
                if os.path.isfile(full) and not os.path.islink(full):
                    return True
    except OSError:
        return False
    return False


def write_sidecar(directory: str | os.PathLike[str], payload: Mapping[str, Any], name: str = "tamarind_sidecar.json") -> Path:
    """Write the metadata a predictor needs (what the built-in tool read from the model row) into the artifact."""
    target = Path(directory) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, default=str))
    return target


def save_checkpoint(
    step: int,
    metrics: Mapping[str, Any],
    save_fn: Callable[[Path], None],
    sidecar: Mapping[str, Any] | None = None,
    sidecar_name: str = "tamarind_sidecar.json",
) -> Path:
    """Record a checkpoint the platform can register as the model.

    tm.checkpoint(step, metrics) hands back a fresh directory; `save_fn(path)` MUST write the complete, loadable
    artifact into it (weights, every file the predictor reads, every ensemble member), because if this directory
    wins on the objective it is the ONLY directory registered. A directory holding only a sidecar would win and
    register a model-less directory, so this raises when nothing was written.
    """
    path = Path(tm.checkpoint(step=int(step), metrics=numeric(metrics)))
    save_fn(path)
    if sidecar:
        write_sidecar(path, sidecar, sidecar_name)
    if not _holds_file(path):
        raise RuntimeError(f"checkpoint {path} holds no file: save_fn must write the complete artifact into it")
    return path


# --------------------------------------------------------------------------------------------- adapters

# HF Trainer logs these at the end of training or per eval; they are summaries, not curve points.
_HF_SKIP_TRAIN = {"total_flos", "train_runtime", "train_samples_per_second", "train_steps_per_second", "train_loss"}
_HF_SKIP_EVAL = {"runtime", "samples_per_second", "steps_per_second", "model_preparation_time"}
_HF_TRAIN_NAMES = {"loss": "train/loss", "learning_rate": "train/lr", "grad_norm": "train/grad_norm", "epoch": "epoch"}


def hf_callback(
    *,
    objective: tuple[str, str],
    save_fn: Callable[[Any, Any, Path], None],
    sidecar: Mapping[str, Any] | None = None,
    metric_map: Mapping[str, str] | None = None,
    stride: Stride | None = None,
    clock: StepClock | None = None,
):
    """A transformers.TrainerCallback.

    on_log        training logs      -> train/* (loss, lr, grad_norm, epoch), decimated by `stride`
    on_evaluate   eval_* metrics     -> val/*  (eval_runtime and friends are dropped)
    On every evaluation where `objective` (a METRIC NAME AS LOGGED, e.g. ("val/spearman", "max")) improves, a
    checkpoint is recorded with save_fn(model, tokenizer, path); if the objective is absent from an evaluation,
    that evaluation is checkpointed anyway so the run always has one. `metric_map` renames raw HF keys
    ({"eval_spearmanr": "val/spearman"}) and overrides the defaults.
    """
    from transformers import TrainerCallback  # lazy

    mapping = dict(metric_map or {})
    clock = clock or StepClock()
    best = Best(*objective)

    class TamarindCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or any(str(k).startswith("eval_") for k in logs):
                return  # evaluation logs are handled in on_evaluate
            if stride is not None and not stride(state.global_step):
                return
            out = {}
            for key, value in logs.items():
                if key in _HF_SKIP_TRAIN:
                    continue
                out[mapping.get(key) or _HF_TRAIN_NAMES.get(key) or f"train/{key}"] = value
            log(out, step=clock.step(state.global_step))

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not metrics:
                return
            out = {}
            for key, value in metrics.items():
                if key in mapping:
                    out[mapping[key]] = value
                elif str(key).startswith("eval_"):
                    base = str(key)[5:]
                    if base not in _HF_SKIP_EVAL:
                        out[f"val/{base}"] = value
            step = clock.step(state.global_step)
            log(out, step=step)
            clean = numeric(out)
            if best.metric in clean and not best.update(clean, step):
                return
            model = kwargs.get("model")
            tokenizer = kwargs.get("processing_class") or kwargs.get("tokenizer")
            save_checkpoint(step, clean, lambda path: save_fn(model, tokenizer, path), sidecar)

    return TamarindCallback()


def lightning_callback(
    *,
    module: str,
    objective: tuple[str, str],
    save_fn: Callable[[Any, Any, Path], None],
    sidecar: Mapping[str, Any] | None = None,
    metric_map: Mapping[str, str] | None = None,
    stride: Stride | None = None,
    clock: StepClock | None = None,
    train_prefixes: tuple[str, ...] = ("train_", "train/"),
    val_prefixes: tuple[str, ...] = ("val_", "val/", "validation_"),
):
    """A Lightning Callback. `module` is the import name the repo trains with ("lightning.pytorch",
    "pytorch_lightning" or "lightning"): the namespaces have separate class hierarchies, so the callback must
    subclass the matching one.

    on_train_batch_end  trainer.callback_metrics keys starting with a train prefix -> train/<rest>, decimated.
    on_validation_end   keys starting with a val prefix -> val/<rest>; checkpoint when `objective` improves (or
                        when it is absent), with save_fn(trainer, pl_module, path). Uses on_validation_end like
                        ModelCheckpoint does, because that is where the logged validation metrics are final.
    `metric_map` maps a raw logged key to the name to report and wins over the prefix rules.
    """
    pl = importlib.import_module(module)  # lazy; ImportError names the module the repo got wrong
    mapping = dict(metric_map or {})
    clock = clock or StepClock()
    best = Best(*objective)

    def _renamed(raw: str, prefixes: tuple[str, ...], namespace: str) -> str | None:
        if raw in mapping:
            return mapping[raw]
        for prefix in prefixes:
            if raw.startswith(prefix):
                return f"{namespace}/{raw[len(prefix):]}"
        return None

    class TamarindCallback(pl.Callback):
        def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
            step = int(getattr(trainer, "global_step", 0))
            if stride is not None and not stride(step):
                return
            out = {}
            for raw, value in dict(trainer.callback_metrics).items():
                name = _renamed(str(raw), train_prefixes, "train")
                if name is not None:
                    out[name] = value
            log(out, step=clock.step(step))

        def on_validation_end(self, trainer, pl_module, *args, **kwargs):
            if getattr(trainer, "sanity_checking", False):
                return
            out = {}
            for raw, value in dict(trainer.callback_metrics).items():
                name = _renamed(str(raw), val_prefixes, "val")
                if name is not None:
                    out[name] = value
            step = clock.step(int(getattr(trainer, "global_step", 0)))
            log(out, step=step)
            clean = numeric(out)
            if best.metric in clean and not best.update(clean, step):
                return
            save_checkpoint(step, clean, lambda path: save_fn(trainer, pl_module, path), sidecar)

    return TamarindCallback()


class CsvTailer:
    """Follows a growing CSV (chemprop's and AlphaBind's Lightning metrics.csv) and logs each new row.

    `columns` maps CSV header -> metric name; empty cells are skipped (Lightning's CSVLogger writes sparse rows).
    The step is `step_column` when given and present, else the row's index; it goes through `clock`.
    A thread polls every `poll_seconds`; `stop()` does a last pass. A half-written last line is left for the next pass.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        columns: Mapping[str, str],
        step_column: str | None = None,
        clock: StepClock | None = None,
        poll_seconds: float = 10.0,
    ) -> None:
        self.path = Path(path)
        self.columns = dict(columns)
        self.step_column = step_column
        self.clock = clock or StepClock()
        self.poll_seconds = poll_seconds
        self._consumed = 0  # data rows already logged
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _rows(self) -> list[dict[str, str]]:
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError:
            return []
        lines = text.split("\n")
        if not text.endswith("\n"):
            lines = lines[:-1]  # the writer is mid-line
        if len(lines) < 2:
            return []
        return list(csv.DictReader(io.StringIO("\n".join(lines))))

    def poll(self) -> int:
        """Log the rows that appeared since the last call; returns how many were consumed."""
        rows = self._rows()
        new = rows[self._consumed:]
        for offset, row in enumerate(new):
            index = self._consumed + offset
            out = {name: row.get(header) for header, name in self.columns.items() if (row.get(header) or "").strip()}
            out = {k: _csv_number(v) for k, v in out.items()}
            local = index
            if self.step_column and (row.get(self.step_column) or "").strip():
                number = _csv_number(row[self.step_column])
                if number is not None and math.isfinite(number):
                    local = int(number)
            log(out, step=self.clock.step(local))
        self._consumed += len(new)
        return len(new)

    def _run(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            try:
                self.poll()
            except Exception as exc:  # noqa: BLE001
                _warn(f"csv tail failed: {exc}")

    def start(self) -> CsvTailer:
        self._thread = threading.Thread(target=self._run, name="tm_track-csv", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.poll_seconds + 5)
        try:
            self.poll()
        except Exception as exc:  # noqa: BLE001
            _warn(f"csv tail final pass failed: {exc}")


def _csv_number(text: Any) -> float | None:
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None
