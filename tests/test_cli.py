import json

import numpy as np
import pytest

import lab08_core as core
from shoplearn.__main__ import main
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import q_sha256


def evaluate(path, capsys):
    capsys.readouterr()
    assert main(["evaluate", str(path)]) == 0
    return json.loads(capsys.readouterr().out)


def train(*args):
    return main(["train", *map(str, args)])


def test_train_matches_run_q_learning(tmp_path, capsys):
    out = tmp_path / "a.ckpt"
    assert train("--fee", 200, "--days", 500, "--seed", 3, "--out", out) == 0
    captured = {}

    def update(q, *rest):
        captured["q"] = q
        q_update(q, *rest)

    core.run_q_learning(core.ShopParams(order_fixed_cost=200), 0.95, 500, 3,
                        epsilon_greedy, update)
    assert evaluate(out, capsys)["q_sha256"] == q_sha256(captured["q"])


@pytest.mark.parametrize("first", [1, 99, 100, 101, 250])
def test_resume_equals_one_run(tmp_path, capsys, first):
    total = 400
    one, split = tmp_path / "one.ckpt", tmp_path / "split.ckpt"
    assert train("--fee", 100, "--days", total, "--seed", 7, "--out", one) == 0
    assert train("--fee", 100, "--days", first, "--seed", 7, "--out", split) == 0
    assert train("--fee", 100, "--days", total - first, "--seed", 7,
                 "--resume", split, "--out", split) == 0
    a, b = evaluate(one, capsys), evaluate(split, capsys)
    assert a["q_sha256"] == b["q_sha256"]
    assert b["days_trained"] == total


def test_same_command_same_table(tmp_path, capsys):
    paths = [tmp_path / "x.ckpt", tmp_path / "y.ckpt"]
    for p in paths:
        assert train("--fee", 0, "--days", 300, "--seed", 1, "--out", p) == 0
    assert evaluate(paths[0], capsys) == evaluate(paths[1], capsys)


def test_evaluate_keys(tmp_path, capsys):
    out = tmp_path / "a.ckpt"
    train("--fee", 200, "--days", 200, "--seed", 0, "--out", out)
    r = evaluate(out, capsys)
    assert len(r["policy"]) == 11
    assert r["regret"] == pytest.approx(r["optimum"] - r["score"])


def test_compare_output(capsys):
    assert main(["compare", "--fee", "200", "--days", "300", "--n-seeds", "2"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert [x["route"] for x in r["routes"]] == ["order-up-to sweep", "value iteration",
                                                "Q-learning"]


# ---- failures: non-zero exit, short message, no traceback, no --out ----

def assert_clean_error(capsys, code):
    err = capsys.readouterr().err
    assert code != 0
    assert "Traceback" not in err and err.strip()


def test_missing_checkpoint(tmp_path, capsys):
    assert_clean_error(capsys, main(["evaluate", str(tmp_path / "nope.ckpt")]))


def test_truncated_checkpoint(tmp_path, capsys):
    good, bad = tmp_path / "g.ckpt", tmp_path / "b.ckpt"
    train("--fee", 0, "--days", 50, "--seed", 0, "--out", good)
    bad.write_bytes(good.read_bytes()[:100])
    assert_clean_error(capsys, main(["evaluate", str(bad)]))


def test_wrong_version(tmp_path, capsys):
    p = tmp_path / "v.ckpt"
    train("--fee", 0, "--days", 50, "--seed", 0, "--out", p)
    data = json.loads(p.read_text())
    data["format_version"] = 999
    p.write_text(json.dumps(data))
    assert_clean_error(capsys, main(["evaluate", str(p)]))


def test_damaged_contents(tmp_path, capsys):
    p = tmp_path / "d.ckpt"
    train("--fee", 0, "--days", 50, "--seed", 0, "--out", p)
    data = json.loads(p.read_text())
    data["q"] = "garbage"
    p.write_text(json.dumps(data))
    assert_clean_error(capsys, main(["evaluate", str(p)]))


@pytest.mark.parametrize("flag,value", [("--fee", 5), ("--seed", 9), ("--alpha", 0.1),
                                        ("--epsilon", 0.5), ("--half-life", 10)])
def test_resume_mismatch_writes_nothing(tmp_path, capsys, flag, value):
    src, out = tmp_path / "s.ckpt", tmp_path / "o.ckpt"
    train("--fee", 0, "--days", 50, "--seed", 0, "--out", src)
    args = {"--fee": 0, "--seed": 0, flag: value}
    flat = [str(x) for kv in args.items() for x in kv]
    code = main(["train", *flat, "--days", "10", "--resume", str(src), "--out", str(out)])
    assert_clean_error(capsys, code)
    assert not out.exists()


@pytest.mark.parametrize("bad", [
    ["--fee", "-1", "--days", "5", "--seed", "0"],
    ["--fee", "0", "--days", "0", "--seed", "0"],
    ["--fee", "0", "--days", "5", "--seed", "-3"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--alpha", "0"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--epsilon", "1.5"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--half-life", "0"],
    ["--days", "5", "--seed", "0"],
])
def test_bad_arguments(tmp_path, capsys, bad):
    out = tmp_path / "o.ckpt"
    with pytest.raises(SystemExit) as exc:
        main(["train", *bad, "--out", str(out)])
    assert_clean_error(capsys, exc.value.code)
    assert not out.exists()


def test_half_life_inf_allowed(tmp_path):
    out = tmp_path / "i.ckpt"
    assert train("--fee", 0, "--days", 50, "--seed", 0, "--half-life", "inf", "--out", out) == 0
    assert np.isinf(json.loads(out.read_text())["half_life"])


def test_compare_needs_two_seeds(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["compare", "--fee", "0", "--days", "10", "--n-seeds", "1"])
    assert_clean_error(capsys, exc.value.code)