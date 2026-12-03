#!/usr/bin/env python3
"""Conformance check for a Tamarind finetuning repo's run output (stdlib only, v1).

Canonical copy: ~/tamarind-repos/finetune/_shared/check_conformance.py (repos carry an identical copy at dev/).

    python dev/check_conformance.py RUN_DIR \
        --objective val/loss:min \
        --require-file tamarind_sidecar.json --require-file model.pt \
        --source train.py model.py \
        [--predictions out/predictions.csv --columns fitness]

RUN_DIR is the directory the SDK wrote (the platform's /app/out, or ./tamarind_run locally). Exit 0 when every check
passes, 1 otherwise. It checks what the platform reads:

  metrics.jsonl      valid JSON objects, names match ^[A-Za-z0-9_./:-]{1,100}$, finite numbers (no NaN/Infinity tokens),
                     at least one stepped point, at most 64 series and 20,000 points per series
  checkpoints.jsonl  every record's directory exists and holds a file; the objective metric is recorded
  one-directory rule the directory the worker would register (same rule as tamarind-utils finetune_contract.choose_checkpoint)
                     exists, holds a file, and contains every --require-file (the predictor's sidecars and weights)
  --source files     decorator arguments are literals; memory/gpu/timeout/hyperparameter limits hold
  --predictions      the CSV has at least one row and every --columns header
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

NAME_OK = re.compile(r"^[A-Za-z0-9_./:-]{1,100}$")
HP_NAME_OK = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
GPUS = {"None", "T4", "L4", "L40S", "A100"}
MEMORY = {"8Gi", "12Gi", "24Gi", "32Gi", "48Gi", "64Gi", "90Gi", "96Gi", "180Gi"}
MAX_SERIES, MAX_POINTS, MAX_HP, MAX_TIMEOUT_HOURS, MAX_PLOTS = 64, 20000, 50, 24.0, 12
SPEC_HELPERS = {"Float", "Int", "Str", "Bool", "Choice"}
DECORATORS = {"training_run", "predictor", "evaluator", "splitter"}

failures: list[str] = []


def ok(message: str) -> None:
    print(f"PASS  {message}")


def fail(message: str) -> None:
    failures.append(message)
    print(f"FAIL  {message}")


def warn(message: str) -> None:
    print(f"WARN  {message}")


def holds_file(path: Path) -> bool:
    if path.is_symlink() or not path.is_dir():
        return False
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        for name in files:
            full = os.path.join(root, name)
            if os.path.isfile(full) and not os.path.islink(full):
                return True
    return False


def read_jsonl(path: Path) -> list[dict]:
    records = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        if re.search(r"\b(NaN|-?Infinity)\b", line):
            fail(f"{path.name}:{number} holds a NaN/Infinity token (the browser's JSON.parse rejects it)")
        try:
            value = json.loads(line)
        except ValueError as exc:
            fail(f"{path.name}:{number} is not valid JSON: {exc}")
            continue
        if not isinstance(value, dict):
            fail(f"{path.name}:{number} is not a JSON object")
            continue
        records.append(value)
    return records


def check_metrics(run_dir: Path) -> None:
    path = run_dir / "metrics.jsonl"
    if not path.is_file():
        fail("metrics.jsonl is missing: nothing called tm.log")
        return
    records = read_jsonl(path)
    series: dict[str, int] = {}
    stepped = summary = 0
    for number, record in enumerate(records, 1):
        has_step = "step" in record and record["step"] is not None
        stepped += has_step
        summary += not has_step
        for key, value in record.items():
            if key in ("step", "time"):
                continue
            if not NAME_OK.match(key):
                fail(f"metrics.jsonl:{number} metric name {key!r} does not match ^[A-Za-z0-9_./:-]{{1,100}}$")
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                fail(f"metrics.jsonl:{number} {key!r} is not a number: {value!r}")
            if has_step and isinstance(value, (int, float)) and not isinstance(value, bool):
                series[key] = series.get(key, 0) + 1
    if stepped == 0:
        fail("metrics.jsonl has no stepped point: no live curve (tm.log(..., step=n))")
    else:
        ok(f"metrics.jsonl: {len(records)} lines, {stepped} stepped, {summary} summary, {len(series)} series")
    if len(series) > MAX_SERIES:
        fail(f"{len(series)} series exceeds the UI's {MAX_SERIES}")
    for key, count in series.items():
        if count > MAX_POINTS:
            fail(f"series {key!r} has {count} points; the UI keeps {MAX_POINTS} (use tm_track.Stride)")
    if summary == 0:
        warn("no step-less summary line: call tm_track.log_final(...) at the end")


def metric_of(record: dict, name: str) -> float | None:
    values = record.get("metrics")
    value = values.get(name) if isinstance(values, dict) else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def chosen_checkpoint(records: list[dict], objective: tuple[str, str] | None, run_dir: Path):
    """Same rule as finetune_contract.choose_checkpoint: only records whose directory still holds a file are
    candidates; several records of one directory are one candidate (the last); best on the objective wins, else the latest."""
    latest: dict[str, dict] = {}
    for record in records:
        raw = record.get("path")
        if not isinstance(raw, str):
            continue
        path = Path(raw)
        path = path if path.is_absolute() else run_dir / path
        if not holds_file(path):
            continue
        latest.pop(str(path), None)
        latest[str(path)] = record
    if not latest:
        return None
    candidates = list(latest.items())
    if objective:
        scored = [(p, r, metric_of(r, objective[0])) for p, r in candidates]
        scored = [s for s in scored if s[2] is not None]
        if scored:
            pick = max if objective[1] == "max" else min
            best = pick(scored, key=lambda s: s[2])
            return best[0], best[1]
    return candidates[-1]


def check_checkpoints(run_dir: Path, objective, artifact: str, required: list[str]) -> None:
    path = run_dir / "checkpoints.jsonl"
    records = read_jsonl(path) if path.is_file() else []
    if not records:
        directory = run_dir / artifact
        if not holds_file(directory):
            fail(f"no checkpoints recorded and the artifact directory {directory} holds no file: the job would fail")
            return
        ok(f"no tm.checkpoint recorded: the artifact directory {artifact} is what registers")
        chosen = str(directory)
    else:
        for number, record in enumerate(records, 1):
            raw = record.get("path")
            target = Path(raw) if isinstance(raw, str) else None
            if target is not None and not target.is_absolute():
                target = run_dir / target
            if target is None or not holds_file(target):
                warn(f"checkpoints.jsonl:{number} names a directory that is gone or empty ({raw}); fine if the SDK pruned it")
        if objective and not any(metric_of(r, objective[0]) is not None for r in records):
            fail(f"no checkpoint recorded the objective metric {objective[0]!r}: the platform would register the latest, not the best")
        pick = chosen_checkpoint(records, objective, run_dir)
        if pick is None:
            fail("every recorded checkpoint directory is empty or gone: the artifact directory would register instead")
            return
        chosen = pick[0]
        ok(f"{len(records)} checkpoint record(s); the worker would register {chosen}")
    for name in required:
        if (Path(chosen) / name).exists():
            ok(f"the registered directory contains {name}")
        else:
            fail(f"the registered directory {chosen} lacks {name}: a predictor reading it alone would fail "
                 f"(write the COMPLETE artifact into every checkpoint directory)")


def literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(literal(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(k is not None and literal(k) and literal(v) for k, v in zip(node.keys, node.values))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float))
    if isinstance(node, ast.Call):
        f = node.func
        helper = isinstance(f, ast.Attribute) and f.attr in SPEC_HELPERS and isinstance(f.value, ast.Name) and f.value.id in ("tm", "tamarind")
        return helper and all(literal(a) for a in node.args) and all(literal(k.value) for k in node.keywords)
    return False


def check_source(source: Path) -> None:
    tree = ast.parse(source.read_text(), filename=str(source))
    found = 0
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr in DECORATORS):
                continue
            found += 1
            where = f"{source.name}:{dec.lineno} @tm.{dec.func.attr}"
            for number, arg in enumerate(dec.args):
                if not literal(arg):
                    fail(f"{where} positional argument {number} is not a literal (the platform reads the file without importing it)")
            for kw in dec.keywords:
                if not literal(kw.value):
                    fail(f"{where} argument {kw.arg!r} is not a literal (module constants and expressions are refused by the build)")
                    continue
                if dec.func.attr == "training_run":
                    check_training_kw(where, kw)
    if found:
        ok(f"{source.name}: {found} decorator(s) checked")
    else:
        warn(f"{source.name}: no @tm decorator found")


def check_training_kw(where: str, kw: ast.keyword) -> None:
    if kw.arg == "gpu":
        value = ast.literal_eval(kw.value)
        if value not in GPUS:
            fail(f"{where} gpu={value!r} is not one of {sorted(GPUS)}")
    elif kw.arg == "memory":
        value = ast.literal_eval(kw.value)
        if value not in MEMORY:
            fail(f"{where} memory={value!r} is not one of {sorted(MEMORY)} (16Gi and 40Gi are not valid)")
    elif kw.arg == "cpu":
        value = ast.literal_eval(kw.value)
        if not isinstance(value, int) or not 1 <= value <= 8:
            fail(f"{where} cpu={value!r} must be an integer from 1 to 8")
    elif kw.arg == "timeout_hours":
        value = ast.literal_eval(kw.value)
        if not isinstance(value, (int, float)) or not 0 < value <= MAX_TIMEOUT_HOURS:
            fail(f"{where} timeout_hours={value!r} must be above 0 and at most {MAX_TIMEOUT_HOURS:g}")
    elif kw.arg == "hyperparameters" and isinstance(kw.value, ast.Dict):
        names = [k.value for k in kw.value.keys if isinstance(k, ast.Constant)]
        if len(names) > MAX_HP:
            fail(f"{where} {len(names)} hyperparameters; the limit is {MAX_HP}")
        for name in names:
            if not isinstance(name, str) or not HP_NAME_OK.match(name):
                fail(f"{where} hyperparameter name {name!r} must match ^[A-Za-z][A-Za-z0-9_]*$")
    elif kw.arg == "objective":
        value = ast.literal_eval(kw.value)
        if not (isinstance(value, (tuple, list)) and len(value) == 2 and value[1] in ("max", "min") and isinstance(value[0], str) and NAME_OK.match(value[0])):
            fail(f"{where} objective must be (metric_name, 'max'|'min'), got {value!r}")
    elif kw.arg == "plots":
        value = ast.literal_eval(kw.value)
        if len(value) > MAX_PLOTS:
            fail(f"{where} {len(value)} plots; the limit is {MAX_PLOTS}")


def check_predictions(path: Path, columns: list[str]) -> None:
    if not path.is_file():
        fail(f"predictions file {path} is missing")
        return
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        header = reader.fieldnames or []
    if not rows:
        fail(f"{path.name} has no row (a prediction job must produce at least one)")
    missing = [c for c in columns if c not in header]
    if missing:
        fail(f"{path.name} lacks declared column(s) {missing}")
    if rows and not missing:
        ok(f"{path.name}: {len(rows)} row(s), columns {header}")


def parse_objective(text: str | None):
    if not text:
        return None
    metric, _, mode = text.rpartition(":")
    if mode not in ("max", "min") or not metric:
        raise SystemExit(f"--objective must look like val/loss:min, got {text!r}")
    return metric, mode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a finetuning run's output against the Tamarind platform contract.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--objective", help="METRIC:max|min, as declared in @tm.training_run")
    parser.add_argument("--artifact", default="model", help="artifact directory name under RUN_DIR (default: model)")
    parser.add_argument("--require-file", action="append", default=[], help="a file the registered directory must contain (repeatable)")
    parser.add_argument("--source", nargs="*", default=[], type=Path, help="python files whose @tm decorators are checked")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--columns", default="", help="comma-separated declared output columns")
    args = parser.parse_args(argv)
    failures.clear()  # main() may be called repeatedly in one process (the tests do)

    if not args.run_dir.is_dir():
        print(f"FAIL  run directory {args.run_dir} does not exist")
        return 1
    check_metrics(args.run_dir)
    check_checkpoints(args.run_dir, parse_objective(args.objective), args.artifact, args.require_file)
    for source in args.source:
        check_source(source)
    if args.predictions:
        check_predictions(args.predictions, [c for c in args.columns.split(",") if c])
    print(f"\n{'FAILED' if failures else 'PASSED'}: {len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
