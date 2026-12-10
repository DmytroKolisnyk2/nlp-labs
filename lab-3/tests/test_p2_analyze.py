"""The decision rule of the analysis: argmax of the probabilities, which for an R3 Noul (one score z_yes - z_no)
is not the argmax of the raw scores."""

import importlib.util

import numpy as np

from dlmdec.common import ROOT

spec = importlib.util.spec_from_file_location("p2_analyze", ROOT / "scripts" / "p2_analyze.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def test_r3_noul_decision_follows_the_sign():
    z = np.array([[-1.5, -np.inf], [2.0, -np.inf], [0.3, -1.0]])
    q = np.array(["noul", "noul", "choice"])
    assert A.predict("R3", z, q).tolist() == [1, 0, 0]


def test_r0_r2_decision_is_argmax():
    z = np.array([[0.1, 2.0, -np.inf], [3.0, 1.0, 0.5]])
    q = np.array(["noul", "choice"])
    for r in ("R0", "R1", "R2"):
        assert A.predict(r, z, q).tolist() == [1, 0]
