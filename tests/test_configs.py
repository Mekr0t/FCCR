"""Static checks for every configs/*.yaml (no data, no models needed).

The set of keys a config may use is derived from the runner sources (AST scan of the
`cfg.get("...")` / `cfg["..."]` reads in scripts/run_bm25.py and scripts/run_dense.py), so a key
the runner does not read is reported as unknown instead of silently ignored.
"""

import ast
import glob
import os
import sys

import pytest
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG_FILES = sorted(glob.glob(os.path.join(ROOT, "configs", "*.yaml")))
COMMON_REQUIRED = ["run_name", "data_dir", "text_variant", "k", "top_n"]
TRACKS = {"monolingual", "crosslingual"}
SPLITS = {"dev", "test"}
SPLIT_DIR = {"dev": "train_dev_sets", "test": "test_set"}
SAMPLE_REQUIRED = ["posts_file", "fact_checks_file", "mapping_file"]
DENSE_REQUIRED = ["model", "model_label"]


def _cfg_keys_read(runner_path):
    """String keys the runner reads from its `cfg` dict (cfg.get("x", ...) and cfg["x"])."""
    with open(runner_path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=runner_path)
    keys = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "cfg"
                and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            keys.add(node.args[0].value)
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "cfg"
                and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
            keys.add(node.slice.value)
    return keys


BM25_KEYS = _cfg_keys_read(os.path.join(ROOT, "scripts", "run_bm25.py"))
DENSE_KEYS = _cfg_keys_read(os.path.join(ROOT, "scripts", "run_dense.py"))
FUSION_KEYS = _cfg_keys_read(os.path.join(ROOT, "scripts", "run_fusion.py"))
TEMPORAL_KEYS = _cfg_keys_read(os.path.join(ROOT, "scripts", "run_temporal.py"))
TEMPORAL_REQUIRED = ["run_name", "data_dir", "track", "eval_split", "k", "top_n", "text_variant", "model_label",
                     "base_run", "feature", "lam"]
FUSION_REQUIRED = ["run_name", "data_dir", "inputs", "rrf_k", "k", "top_n", "text_variant", "model_label"]
# run_dense_combo.py reuses run_dense.embed_all (which reads the dense keys) and adds `combo` & co.
COMBO_KEYS = DENSE_KEYS | _cfg_keys_read(os.path.join(ROOT, "scripts", "run_dense_combo.py"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
from run_dense_combo import COMBOS  # noqa: E402
RERANK_KEYS = _cfg_keys_read(os.path.join(ROOT, "scripts", "run_rerank.py"))
RERANK_REQUIRED = ["run_name", "data_dir", "track", "eval_split", "candidates", "text_variant", "model",
                   "model_label", "rerank_n", "method", "k", "top_n"]


def _load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _is_fusion(name, cfg):
    return name.startswith("rrf_") or "inputs" in cfg


def _is_temporal(name, cfg):
    return name.startswith("temporal_") or "base_run" in cfg


def _is_rerank(name, cfg):
    return name.startswith("rerank_") or "candidates" in cfg


def _is_dense(name, cfg):
    return "model" in cfg or name.startswith("dense_")


def _ids():
    return [os.path.basename(p) for p in CONFIG_FILES]


@pytest.fixture(params=CONFIG_FILES, ids=_ids())
def config(request):
    path = request.param
    cfg = _load(path)
    return os.path.basename(path), os.path.splitext(os.path.basename(path))[0], cfg


def test_derived_key_sets_are_sane():
    # The AST scan must find the keys we know the runners use; an empty set means a broken scan.
    assert {"run_name", "data_dir", "text_variant", "k", "top_n", "track", "eval_split", "analyzer"} <= BM25_KEYS
    assert set(DENSE_REQUIRED) <= DENSE_KEYS
    assert "analyzer" not in DENSE_KEYS  # run_dense.py does not read the BM25 analyzer
    assert set(RERANK_REQUIRED) <= RERANK_KEYS


def test_config_loads_as_mapping(config):
    fname, _, cfg = config
    assert isinstance(cfg, dict), f"{fname}: YAML must parse to a mapping, got {type(cfg).__name__}"


def test_run_name_equals_filename_stem(config):
    fname, stem, cfg = config
    assert cfg.get("run_name") == stem, f"{fname}: run_name {cfg.get('run_name')!r} must equal the filename stem"


def test_common_required_keys(config):
    fname, stem, cfg = config
    if _is_fusion(stem, cfg) or _is_temporal(stem, cfg):
        pytest.skip("fusion/temporal config, see test_fusion_config / test_temporal_config")
    missing = [k for k in COMMON_REQUIRED if k not in cfg]
    assert not missing, f"{fname}: missing required keys {missing}"


def test_text_variant_and_k_top_n(config):
    fname, stem, cfg = config
    if "combo" in cfg:  # score-combination / chunking runs label the variant by their combo
        assert cfg["combo"] in COMBOS, f"{fname}: unknown combo {cfg['combo']!r}"
        assert cfg.get("text_variant") == COMBOS[cfg["combo"]][0], (
            f"{fname}: text_variant must be {COMBOS[cfg['combo']][0]!r} for combo {cfg['combo']!r}")
    elif not (_is_fusion(stem, cfg) or _is_temporal(stem, cfg)):
        assert cfg.get("text_variant") in {"orig", "eng", "both"}, f"{fname}: text_variant {cfg.get('text_variant')!r}"
    assert cfg.get("k") == 10, f"{fname}: k must be 10 (Success@10), got {cfg.get('k')!r}"
    assert isinstance(cfg.get("top_n"), int) and cfg["top_n"] >= cfg["k"], f"{fname}: top_n must be an int >= k"


def test_official_fields(config):
    fname, stem, cfg = config
    if "track" not in cfg:
        pytest.skip("sample config (no track)")
    assert cfg["track"] in TRACKS, f"{fname}: track {cfg['track']!r}"
    assert "eval_split" in cfg and cfg["eval_split"] in SPLITS, f"{fname}: eval_split {cfg.get('eval_split')!r}"
    split = cfg["eval_split"]
    data_leaf = os.path.basename(os.path.normpath(cfg["data_dir"]))
    assert data_leaf == SPLIT_DIR[split], f"{fname}: eval_split {split} needs data_dir ending in {SPLIT_DIR[split]}"
    run = cfg["run_name"]
    track_token = "mono" if cfg["track"] == "monolingual" else "cross"
    other_token = "cross" if track_token == "mono" else "mono"
    other_split = "test" if split == "dev" else "dev"
    assert f"_{split}_" in run, f"{fname}: run_name must contain _{split}_"
    assert f"_{track_token}_" in run, f"{fname}: run_name must contain _{track_token}_"
    assert f"_{other_token}_" not in run, f"{fname}: run_name mentions the other track ({other_token})"
    assert f"_{other_split}_" not in run, f"{fname}: run_name mentions the other split ({other_split})"


def test_sample_fields(config):
    fname, _, cfg = config
    if "track" in cfg:
        pytest.skip("official config")
    missing = [k for k in SAMPLE_REQUIRED if k not in cfg]
    assert not missing, f"{fname}: sample config missing {missing}"


def test_analyzer_keys_and_values(config):
    fname, _, cfg = config
    if "analyzer" not in cfg:
        pytest.skip("no analyzer block")
    an = cfg["analyzer"]
    assert isinstance(an, dict), f"{fname}: analyzer must be a mapping"
    unknown = set(an) - {"stem", "stopwords", "thai_tokenizer"}
    assert not unknown, f"{fname}: unknown analyzer keys {sorted(unknown)}"
    bad = {k: v for k, v in an.items() if not isinstance(v, bool)}
    assert not bad, f"{fname}: analyzer values must be booleans, got {bad}"


def test_analyzer_keys_match_the_implementation(config):
    fname, _, cfg = config
    if "analyzer" not in cfg:
        pytest.skip("no analyzer block")
    from src.retrieval.bm25 import Analyzer
    # the config may only use options Analyzer.from_config accepts
    for key in cfg["analyzer"]:
        if key == "thai_tokenizer":
            pytest.importorskip("pythainlp")  # the Thai option imports pythainlp at construction
        Analyzer.from_config({key: True})
    with pytest.raises(ValueError):
        Analyzer.from_config({"stem": True, "bogus": True})


def test_fusion_config(config):
    fname, stem, cfg = config
    if not _is_fusion(stem, cfg):
        pytest.skip("not a fusion config")
    assert stem.startswith("rrf_") and "inputs" in cfg, f"{fname}: fusion configs need an rrf_ name and inputs"
    missing = [k for k in FUSION_REQUIRED if k not in cfg]
    assert not missing, f"{fname}: fusion config missing {missing}"
    unknown = sorted(set(cfg) - FUSION_KEYS)
    assert not unknown, f"{fname}: keys not read by run_fusion.py: {unknown}"
    assert cfg["k"] == 10 and isinstance(cfg["top_n"], int) and cfg["top_n"] >= 100, f"{fname}: k must be 10, top_n >= 100"
    assert isinstance(cfg["rrf_k"], int) and cfg["rrf_k"] > 0, f"{fname}: rrf_k must be a positive int"
    assert len(cfg["inputs"]) >= 2, f"{fname}: need at least two input runs"
    names = {os.path.splitext(os.path.basename(p))[0] for p in CONFIG_FILES}
    for inp in cfg["inputs"]:
        assert set(inp) == {"run", "weight"} and inp["weight"] > 0, f"{fname}: bad input {inp}"
        assert inp["run"] in names, f"{fname}: input run {inp['run']} has no config in configs/"
        # inputs must come from the same track and split as the fusion run
        if "track" in cfg:
            tok = "mono" if cfg["track"] == "monolingual" else "cross"
            assert f"_{tok}_" in inp["run"] and f"_{cfg['eval_split']}_" in inp["run"], f"{fname}: input {inp['run']} is from another track or split"


def test_temporal_config(config):
    fname, stem, cfg = config
    if not _is_temporal(stem, cfg):
        pytest.skip("not a temporal config")
    assert stem.startswith("temporal_") and "base_run" in cfg, f"{fname}: temporal configs need a temporal_ name and base_run"
    missing = [k for k in TEMPORAL_REQUIRED if k not in cfg]
    assert not missing, f"{fname}: temporal config missing {missing}"
    unknown = sorted(set(cfg) - TEMPORAL_KEYS)
    assert not unknown, f"{fname}: keys not read by run_temporal.py: {unknown}"
    assert cfg["k"] == 10 and isinstance(cfg["top_n"], int) and cfg["top_n"] >= 100, f"{fname}: k must be 10, top_n >= 100"
    assert cfg["feature"] in {"llr", "decay"}, f"{fname}: feature {cfg['feature']!r}"
    assert isinstance(cfg["lam"], (int, float)) and cfg["lam"] >= 0, f"{fname}: lam must be a number >= 0"
    if cfg["feature"] == "decay":
        assert isinstance(cfg.get("tau"), (int, float)) and cfg["tau"] > 0, f"{fname}: decay needs tau > 0"
    else:
        assert "tau" not in cfg, f"{fname}: tau only applies to the decay feature"
    names = {os.path.splitext(os.path.basename(p))[0] for p in CONFIG_FILES}
    assert cfg["base_run"] in names, f"{fname}: base_run {cfg['base_run']} has no config in configs/"
    tok = "mono" if cfg["track"] == "monolingual" else "cross"
    assert f"_{tok}_" in cfg["base_run"] and f"_{cfg['eval_split']}_" in cfg["base_run"], f"{fname}: base_run is from another track or split"


def test_dense_or_bm25_keys(config):
    fname, stem, cfg = config
    if _is_fusion(stem, cfg) or _is_temporal(stem, cfg):
        pytest.skip("fusion/temporal config")
    if _is_rerank(stem, cfg):
        pytest.skip("rerank config, see test_rerank_config")
    dense = _is_dense(stem, cfg)
    if dense:
        assert "model" in cfg and stem.startswith("dense_"), f"{fname}: dense configs need model and a dense_ name"
        missing = [k for k in DENSE_REQUIRED if k not in cfg]
        assert not missing, f"{fname}: dense config missing {missing}"
        allowed = COMBO_KEYS if "combo" in cfg else DENSE_KEYS
    else:
        assert not stem.startswith("dense_"), f"{fname}: dense_ name without a model key"
        allowed = BM25_KEYS
    unknown = sorted(set(cfg) - allowed)
    assert not unknown, (
        f"{fname}: keys not read by {'run_dense.py/run_dense_combo.py' if dense else 'run_bm25.py'}: {unknown}"
    )


def test_combo_configs_have_a_valid_combo(config):
    fname, stem, cfg = config
    if "combo" not in cfg:
        pytest.skip("not a combo config")
    assert cfg["combo"] in COMBOS, f"{fname}: combo {cfg['combo']!r}"
    if cfg.get("eval_split", "dev") == "test":
        frozen_dev = {
            "dense_mono_test_origeng_both_mean": "dense_mono_dev_origeng_both_mean",
            "dense_cross_test_origeng_mean": "dense_cross_dev_origeng_mean",
        }
        assert stem in frozen_dev, f"{fname}: only the S2-11 frozen combinations may run on test"
        dev_path = os.path.join(ROOT, "configs", f"{frozen_dev[stem]}.yaml")
        with open(dev_path, encoding="utf-8") as file:
            expected = yaml.safe_load(file)
        expected.update(run_name=stem, eval_split="test",
                        data_dir=expected["data_dir"].replace("train_dev_sets", "test_set"))
        assert cfg == expected, f"{fname}: test and frozen dev settings must match"
    if cfg["combo"].startswith("both_chunk"):
        assert cfg.get("chunk_size", 450) + 2 + 16 <= cfg.get("max_seq_length", 512), f"{fname}: chunks must fit max_seq_length"
        assert 0 <= cfg.get("chunk_overlap", 50) < cfg.get("chunk_size", 450), f"{fname}: bad chunk_overlap"


def test_rerank_config(config):
    fname, stem, cfg = config
    if not _is_rerank(stem, cfg):
        pytest.skip("not a rerank config")
    assert stem.startswith("rerank_") and "candidates" in cfg, f"{fname}: rerank configs need a rerank_ name and candidates"
    missing = [k for k in RERANK_REQUIRED if k not in cfg]
    assert not missing, f"{fname}: rerank config missing {missing}"
    unknown = sorted(set(cfg) - RERANK_KEYS)
    assert not unknown, f"{fname}: keys not read by run_rerank.py: {unknown}"
    assert cfg["k"] == 10 and isinstance(cfg["top_n"], int) and cfg["top_n"] >= 100, f"{fname}: k must be 10, top_n >= 100"
    assert isinstance(cfg["rerank_n"], int) and cfg["k"] <= cfg["rerank_n"] <= cfg["top_n"], f"{fname}: need k <= rerank_n <= top_n"
    assert cfg["method"] in {"ce", "rrf", "interp"}, f"{fname}: method {cfg['method']!r}"
    if cfg["method"] == "rrf":
        assert isinstance(cfg.get("rrf_k"), int) and cfg["rrf_k"] > 0, f"{fname}: rrf needs a positive int rrf_k"
        assert cfg.get("w_ce", 1.0) > 0 and cfg.get("w_fusion", 1.0) > 0, f"{fname}: rrf weights must be positive"
    if cfg["method"] == "interp":
        assert 0.0 <= cfg.get("alpha", 0.5) <= 1.0, f"{fname}: alpha must be in [0, 1]"
    names = {os.path.splitext(os.path.basename(p))[0] for p in CONFIG_FILES}
    assert cfg["candidates"] in names, f"{fname}: candidate run {cfg['candidates']} has no config in configs/"
    # candidates must come from the same track and split as the rerank run
    tok = "mono" if cfg["track"] == "monolingual" else "cross"
    assert f"_{tok}_" in cfg["candidates"] and f"_{cfg['eval_split']}_" in cfg["candidates"], (
        f"{fname}: candidates {cfg['candidates']} are from another track or split")
