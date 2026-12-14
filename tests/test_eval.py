"""Regression gate on retrieval quality and offline routing (runs the eval script)."""
from eval.run_eval import main


def test_eval_thresholds():
    res = main()
    rows = {r["id"]: r for r in res["experiments"]}
    hybrid = rows["E"]
    assert hybrid["dev"]["hit@1"] >= 0.9
    assert hybrid["test"]["hit@3"] >= 0.95
    assert hybrid["hard"]["hit@3"] >= 0.9
    assert rows["B"]["dev"]["section@1"] is not None
    assert res["routing"]["tool_accuracy"] >= 0.95
