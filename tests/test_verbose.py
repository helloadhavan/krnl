import numpy as np

import krnl
from krnl import Tensor, AutoGrad, set_gradient_engine


def test_verbose_defaults_to_false():
    assert krnl.verbose is False


def test_verbose_toggle_controls_diagnostics(capsys):
    engine = AutoGrad()

    try:
        krnl.verbose = False
        set_gradient_engine(engine)
        assert capsys.readouterr().out == ""

        krnl.verbose = True
        set_gradient_engine(engine)
        assert "Gradient engine set to: AutoGrad" in capsys.readouterr().out
    finally:
        krnl.verbose = False


def test_verbose_accepts_truthy_and_falsy_values():
    try:
        krnl.verbose = 1
        assert krnl.verbose is True

        krnl.verbose = 0
        assert krnl.verbose is False
    finally:
        krnl.verbose = False


def test_save_load_respect_verbose(tmp_path, capsys):
    path = tmp_path / "state.krnl"
    state = {"weight": Tensor(np.array([1.0, 2.0], dtype=np.float32))}

    try:
        krnl.verbose = False
        krnl.save(state, str(path))
        krnl.load(str(path))
        assert capsys.readouterr().out == ""

        krnl.verbose = True
        krnl.save(state, str(path))
        loaded = krnl.load(str(path))
        out = capsys.readouterr().out
        assert "Saved dict" in out
        assert "Loaded dict" in out
        assert np.allclose(loaded["weight"].data, [1.0, 2.0])
    finally:
        krnl.verbose = False


def test_verbose_is_exported():
    assert "verbose" in krnl.__all__
