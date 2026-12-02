import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


@pytest.fixture(autouse=True)
def fresh_sdk_checkpoint_state():
    """The SDK remembers the checkpoint directories it made in this process; every test starts a new run dir."""
    try:
        from tamarind.finetune import runtime
    except ImportError:
        yield
        return
    runtime._managed.clear()
    runtime._next_index = 0
    yield


@pytest.fixture(autouse=True)
def no_flash_attn(monkeypatch):
    """The released configs use flash-attn, which needs a GPU. The test models use PyTorch attention, but upstream's encoder
    still asks llm-foundry for flash padding info, which needs flash_attn's bert_padding: not needed for impl "torch"."""
    try:
        from tahoe_x1.model import blocks
    except ImportError:
        return
    monkeypatch.setattr(blocks, "gen_flash_attn_padding_info", lambda *args, **kwargs: {})
