import numpy as np

from dlmdec.gsm8k import extract, is_correct, last_boxed, to_number
from dlmdec.humaneval import extract_code
from dlmdec.stats import mcnemar, paired_bootstrap, wilson


def test_boxed_and_last_number():
    assert last_boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert extract(r"... the answer is \boxed{1,234}.")[0] == 1234
    assert extract(r"\boxed{\$18} dollars")[0] == 18
    assert extract("We get 5 apples, then 7 apples.")[0] == 7
    assert extract(r"\boxed{72\text{ clips}}")[0] == 72
    assert extract(r"\boxed{25\%}")[0] == 25
    assert extract("no number here")[0] is None
    assert is_correct(18.0, "18") and is_correct(1234.0, "1,234") and not is_correct(None, "3")
    assert to_number("-3.5 m") == -3.5


def test_extract_code():
    assert extract_code("text\n```python\ndef f():\n    return 1\n```\nmore ```py\nx\n```") == "def f():\n    return 1\n"
    assert extract_code("def f(): pass") == "def f(): pass"


def test_harness_scores_a_known_solution():
    from dlmdec.humaneval import score

    prob = {"task_id": "t/0", "prompt": "def add(a, b):\n    \"\"\"Add.\"\"\"\n", "entry_point": "add",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n"}
    good = "def add(a, b):\n    return a + b\n"
    bad = "def add(a, b):\n    return a - b\n"
    r = score({"t/0": prob}, {"t/0": good})
    assert r["t/0"]["passed"]
    r = score({"t/0": prob}, {"t/0": bad})
    assert not r["t/0"]["passed"]


def test_stats():
    lo, hi = wilson(150, 300)
    assert lo < 0.5 < hi and abs((hi - lo) / 2 - 0.056) < 0.003  # about +-5.5 points on 300
    a = np.array([1, 1, 0, 0, 1, 0, 1, 1])
    b = np.array([1, 0, 0, 1, 1, 1, 1, 1])
    m = mcnemar(a, b)
    assert m["a_only"] == 1 and m["b_only"] == 2
    d = paired_bootstrap(a, b, 2000)
    assert abs(d["diff"] - 0.125) < 1e-9 and d["lo"] <= d["diff"] <= d["hi"]
