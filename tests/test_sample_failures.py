import pytest

from scripts.sample_failures import (
    allocate_quotas,
    assert_no_heldout,
    case_id,
    draw_sample,
    find_failures,
    shuffled_order,
)


def test_worked_example():
    f = {"big": 640, **{f"s{i}": 10 for i in range(8)}}
    q = allocate_quotas(f)
    assert q["big"] == 100 and all(q[f"s{i}"] == 10 for i in range(8)) and sum(q.values()) == 180


@pytest.mark.parametrize(
    "f",
    [
        {"a": 300, "b": 200, "c": 50, "d": 11, "e": 9},
        {"a": 1000, "b": 3, "c": 400, "d": 77, "e": 10, "f": 2, "g": 31, "h": 90, "i": 12},
        {"a": 181, "b": 1},
    ],
)
def test_sums_to_target_and_capacity(f):
    q = allocate_quotas(f)
    assert sum(q.values()) == 180
    assert all(0 <= q[s] <= f[s] for s in f)
    assert all(q[s] >= min(10, f[s]) for s in f)


def test_redistribution_after_capping():
    f = {"a": 20, "b": 500, "c": 500}
    q = allocate_quotas(f)
    assert sum(q.values()) == 180 and q["a"] <= 20


def test_take_all_when_small():
    f = {"a": 100, "b": 80}
    assert allocate_quotas(f) == f


def test_tie_break_ascending_name():
    # one extra slot, two identical strata: the alphabetically first gets it
    f = {"b": 100, "a": 100, "c": 10}
    q = allocate_quotas(f, target=31)
    assert q == {"a": 11, "b": 10, "c": 10}


def test_sampling_deterministic_and_input_order_independent():
    a = draw_sample([5, 3, 9, 1, 7, 2], 3, "eng")
    b = draw_sample([1, 2, 3, 5, 7, 9], 3, "eng")
    assert a == b and len(set(a)) == 3
    assert draw_sample(range(100), 5, "eng") != draw_sample(range(100), 5, "deu")


def test_heldout_rejected():
    assert_no_heldout([1, 2], [3, 4], "x")
    with pytest.raises(AssertionError):
        assert_no_heldout([1, 3], [3, 4], "x")


def test_find_failures_and_case_id():
    preds = {"1": list(range(10, 30)), "2": [5] * 20, "3": [99] * 20}
    gold = {"1": [12], "2": [7], "3": [1]}
    assert find_failures(preds, gold, [1, 2]) == [2]  # post 3 is not asked for
    assert find_failures({"1": list(range(1, 12))}, {"1": [11]}, [1]) == [1]  # rank 11 is a failure
    assert case_id("mono", "7") == "mono:7"


def test_shuffled_order_fixed():
    ids = [f"mono:{i}" for i in range(20)]
    assert shuffled_order(ids) == shuffled_order(list(reversed(ids)))
    assert shuffled_order(ids) != sorted(ids)
