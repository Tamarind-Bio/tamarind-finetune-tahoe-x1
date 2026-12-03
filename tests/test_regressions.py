"""Cheap checks of the review-round fixes: no model is built."""

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

from tahoe_tool import core  # noqa: E402
from tahoe_tool import singlecell_io as scio  # noqa: E402


@pytest.mark.parametrize("total_steps", [1, 2, 9, 10, 11, 20, 100])
def test_one_cycle_can_be_built_and_stepped_for_any_total(total_steps):
    """OneCycleLR with pct_start 0.1 divides by zero at exactly 10 total steps (PyTorch 2.5.1)."""
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([{"params": [parameter], "lr": 1e-3}])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[1e-3], total_steps=total_steps, pct_start=core.one_cycle_pct_start(total_steps))
    for _ in range(total_steps - 1):
        optimizer.step()
        scheduler.step()


def test_one_cycle_keeps_the_builtins_warmup_everywhere_else():
    assert [core.one_cycle_pct_start(n) for n in (1, 9, 11, 50)] == [0.1] * 4
    assert core.one_cycle_pct_start(10) != 0.1


@pytest.mark.parametrize("labels, error", [
    (["alpha"] * 30 + ["beta"] * 30, None),
    (["alpha"] * 30 + ["beta"] * 30 + ["gamma"] * 5, None),
    # one class spelled two ways: the built-in counted two labels, passed, and trained a one-class model
    (["alpha"] * 30 + [" alpha"] * 30, "at least 2 distinct values"),
    # a class split by whitespace is checked as one class: 3 + 4 cells is 7 of "alpha", enough
    (["alpha"] * 3 + [" alpha"] * 4 + ["beta"] * 20 + ["gamma"] * 20, None),
    (["beta\t"] * 10 + ["beta"] * 10 + ["alpha\n"] * 20, None),
    # a genuinely small class is still refused
    (["alpha"] * 3 + ["beta"] * 20 + ["gamma"] * 20, r"Too few: alpha \(3\)"),
])
def test_label_check_runs_on_the_labels_that_are_trained_on(labels, error):
    if error is None:
        core.check_labels(labels, "cell_type")
    else:
        with pytest.raises(scio.InputError, match=error):
            core.check_labels(labels, "cell_type")
