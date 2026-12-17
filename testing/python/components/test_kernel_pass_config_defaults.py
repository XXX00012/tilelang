from tilelang import tvm

from tilelang.cuda.compile_options.kernel import KERNEL_OPTIONS, KERNEL_VALUES
from tilelang.cuda.compile_options.schedule import SCHEDULE_VALUES, get_schedule_options
from tilelang.transform.pass_config import normalize_pass_configs


def test_kernel_pass_config_defaults_reach_pass_context(monkeypatch):
    key = "tl.disable_wgmma"
    monkeypatch.setitem(KERNEL_VALUES, "disable_wgmma", True)

    normalized = normalize_pass_configs(None)
    assert normalized[key] is True
    managed_keys = {key for key, name in KERNEL_OPTIONS.items() if KERNEL_VALUES[name] is not None}
    assert managed_keys <= normalized.keys()

    with tvm.transform.PassContext(config=normalized):
        active_config = tvm.transform.PassContext.current().config
        assert managed_keys <= active_config.keys()
        assert bool(active_config[key]) is True


def test_explicit_kernel_pass_config_overrides_managed_default(monkeypatch):
    key = "tl.disable_wgmma"
    monkeypatch.setitem(KERNEL_VALUES, "disable_wgmma", True)

    normalized = normalize_pass_configs({key: False})

    assert normalized[key] is False


def test_schedule_defaults_reach_pass_context(monkeypatch):
    monkeypatch.setitem(SCHEDULE_VALUES, "num_stages", 3)
    normalized = normalize_pass_configs(None)
    assert normalized["tl.num_stages"] == 3
    with tvm.transform.PassContext(config=normalized):
        config = tvm.transform.PassContext.current().config
        assert int(config["tl.num_stages"]) == 3
        assert get_schedule_options(config)["tl.num_stages"] == 3


def test_explicit_schedule_config_overrides_default(monkeypatch):
    monkeypatch.setitem(SCHEDULE_VALUES, "num_stages", 3)
    config = {"tl.num_stages": 0}
    assert normalize_pass_configs(config)["tl.num_stages"] == 0
    assert config == {"tl.num_stages": 0}
    normalized = normalize_pass_configs({"tl.num_stages": None})
    assert normalized["tl.num_stages"] == 3
    assert normalize_pass_configs(normalized) == normalized
    monkeypatch.setitem(SCHEDULE_VALUES, "num_stages", None)
    normalized = normalize_pass_configs({"tl.num_stages": None})
    assert "tl.num_stages" not in normalized
    assert normalize_pass_configs(normalized) == normalized


def test_schedule_defaults_change_tuning_cache_identity(monkeypatch):
    from tilelang.autotuner.param import CompileArgs

    args = CompileArgs(target="cuda")
    monkeypatch.setitem(SCHEDULE_VALUES, "num_stages", 2)
    first = hash(args)
    monkeypatch.setitem(SCHEDULE_VALUES, "num_stages", 3)
    assert hash(args) != first
    assert hash(CompileArgs(target="cuda", pass_configs={"tl.num_stages": 2})) == first
