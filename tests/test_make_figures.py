import json
import os
import sys

import pytest
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import make_figures as mf  # noqa: E402

CONFIG = os.path.join(ROOT, "configs", "figures", "figures.yaml")
LANGS = ["ara", "eng", "spa"]
TRACKS = ["monolingual", "crosslingual"]


def _write_run(root, name, track, s10, split="dev", recall=False):
    d = root / "results" / name
    d.mkdir(parents=True, exist_ok=True)
    rec = {
        "run_name": name, "split": split, "track": track, "headline_s_at_10": s10, "headline_mrr_at_10": s10 / 2,
        "metrics": {"k": 10, "s_at_k": s10, "mrr": s10 / 2, "n_posts": 30,
                    "per_language": {l: {"s_at_k": s10, "mrr": s10 / 2, "n": 10} for l in LANGS},
                    "macro_avg_s_at_k": s10, "macro_mrr": s10 / 2},
    }
    if recall:
        rec["candidate_recall"] = {"s_at_20": s10 + 0.03, "s_at_50": s10 + 0.05, "s_at_100": s10 + 0.07}
    (d / "metrics.json").write_text(json.dumps(rec), encoding="utf-8")


def _write_hist(root):
    n = 10
    edges = [-10.0 + 2 * i for i in range(n + 1)]
    grp = {"counts": [i + 1 for i in range(n)], "density": [1 / n] * n}
    tr = {g: grp for g in ("gold", "random", "hardneg_top10", "hardneg_top50")}
    p = root / "results" / "temporal"
    p.mkdir(parents=True, exist_ok=True)
    (p / "delta_hist.json").write_text(json.dumps(
        {"edges": edges, "scale": "sign(dt)*ln(1+|dt|), dt in days", "tracks": {t: tr for t in TRACKS}}), encoding="utf-8")


def _cfg():
    steps = lambda t, p: [  # noqa: E731
        {"label": "a", "run": f"{p}_a"}, {"label": "b", "run": f"{p}_b", "branch": True}, {"label": "c", "run": f"{p}_c"}]
    return {
        "output_dir": "out", "formats": ["pdf", "png"],
        "temporal": {"delta_hist": "results/temporal/delta_hist.json",
                     "groups": [{"key": "gold", "label": "gold"}, {"key": "random", "label": "random"},
                                {"key": "hardneg_top10", "label": "hard"}]},
        "ablation": {"monolingual": steps("monolingual", "mono"), "crosslingual": steps("crosslingual", "cross")},
        "per_language": {"monolingual": {"baseline": {"label": "base", "run": "mono_a"},
                                         "final": {"label": "fin", "run": "mono_c"}}},
        "recall": {"monolingual": [{"label": "x", "run": "mono_c"}], "crosslingual": [{"label": "x", "run": "cross_c"}]},
    }


@pytest.fixture
def fixture_root(tmp_path):
    root = tmp_path / "root"
    _write_hist(root)
    for p, t in (("mono", "monolingual"), ("cross", "crosslingual")):
        for i, s in zip("abc", (0.5, 0.6, 0.7)):
            _write_run(root, f"{p}_{i}", t, s, recall=(i == "c"))
    return root


def test_builds_every_figure(fixture_root, tmp_path):
    out = tmp_path / "figs"
    paths = mf.build(_cfg(), str(fixture_root), str(out))
    names = {os.path.basename(p) for p in paths}
    for stem in ("temporal_dt_hist", "ablation_dev_s_at_10", "per_language_monolingual", "candidate_recall_s_at_k"):
        assert {f"{stem}.pdf", f"{stem}.png"} <= names
    for p in paths:
        assert os.path.getsize(p) > 1000


def test_only_flag_builds_subset(fixture_root, tmp_path):
    paths = mf.build(_cfg(), str(fixture_root), str(tmp_path / "o"), only=["ablation"])
    assert {os.path.basename(p) for p in paths} == {"ablation_dev_s_at_10.pdf", "ablation_dev_s_at_10.png"}


def test_pdf_is_deterministic(fixture_root, tmp_path):
    a = mf.build(_cfg(), str(fixture_root), str(tmp_path / "a"), only=["ablation"])[0]
    b = mf.build(_cfg(), str(fixture_root), str(tmp_path / "b"), only=["ablation"])[0]
    with open(a, "rb") as fa, open(b, "rb") as fb:
        assert fa.read() == fb.read()


def test_missing_inputs_listed_clearly(fixture_root, tmp_path, capsys):
    os.remove(fixture_root / "results" / "mono_b" / "metrics.json")
    os.remove(fixture_root / "results" / "temporal" / "delta_hist.json")
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump(_cfg()), encoding="utf-8")
    with pytest.raises(mf.InputError) as e:
        mf.build(_cfg(), str(fixture_root), str(tmp_path / "o"))
    assert "mono_b" in str(e.value) and "delta_hist.json" in str(e.value)
    rc = mf.main(["--config", str(cfg_path), "--root", str(fixture_root), "--out", str(tmp_path / "o")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "mono_b" in err and "delta_hist.json" in err
    assert not (tmp_path / "o").exists()  # nothing built when inputs are missing


def test_refuses_non_dev_runs(fixture_root, tmp_path):
    _write_run(fixture_root, "mono_a", "monolingual", 0.5, split="test")
    with pytest.raises(mf.InputError, match="dev"):
        mf.build(_cfg(), str(fixture_root), str(tmp_path / "o"), only=["ablation"])


def test_per_language_mismatch_is_an_error(fixture_root, tmp_path):
    d = json.loads((fixture_root / "results" / "mono_c" / "metrics.json").read_text())
    del d["metrics"]["per_language"]["ara"]
    (fixture_root / "results" / "mono_c" / "metrics.json").write_text(json.dumps(d))
    with pytest.raises(mf.InputError, match="language sets differ"):
        mf.build(_cfg(), str(fixture_root), str(tmp_path / "o"), only=["per_language"])


def _all_config_runs(cfg):
    return sorted({run for fig in ("ablation", "per_language", "recall") for _, run in mf._entries(cfg, fig)})


def test_real_config_names_only_dev_runs():
    cfg = mf.load_config(CONFIG)
    runs = _all_config_runs(cfg)
    assert runs
    for run in runs:
        assert "_dev_" in run and "_test_" not in run, f"{run}: figures must use dev runs only"
    # also the config of any run that is present on this branch
    for run in runs:
        p = mf._metrics_path(ROOT, run)
        if os.path.isfile(p):
            assert mf.read_run(ROOT, run)["split"] == "dev"


def test_real_config_builds_on_committed_jsons(tmp_path):
    cfg = mf.load_config(CONFIG)
    missing = [p for p in mf.required_files(cfg, ROOT, mf.FIGURES) if not os.path.isfile(p)]
    if missing:
        pytest.skip(f"{len(missing)} input(s) of configs/figures/figures.yaml not on this branch "
                    f"(unmerged stage-2 branches), e.g. {os.path.relpath(missing[0], ROOT)}")
    paths = mf.build(cfg, ROOT, str(tmp_path / "figs"))
    assert paths and all(os.path.getsize(p) > 1000 for p in paths)
