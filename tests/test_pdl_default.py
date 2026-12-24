"""PDL (programmatic dependent launch) is the default.
ZAYA_PDL=0 is the opt-out; anything else but "1" is also off."""
import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.mark.parametrize("env, on", [(None, True), ("1", True), ("0", False), ("", False)])
def test_pdl_default_is_on_and_zaya_pdl_0_opts_out(monkeypatch, env, on):
    if env is None:
        monkeypatch.delenv("ZAYA_PDL", raising=False)
    else:
        monkeypatch.setenv("ZAYA_PDL", env)
    import engine.kernels as k
    assert importlib.reload(k).PDL is on
