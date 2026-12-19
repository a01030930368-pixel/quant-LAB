"""Service-layer data access rules (M10)."""

import pytest
import yaml

from quantlab.services.lab import Lab, builtin_path
from quantlab.services.selftest import write_synthetic_csvs


@pytest.fixture
def lab(tmp_path):
    lab = Lab(tmp_path / "QL")
    for sym, p in write_synthetic_csvs(tmp_path).items():
        lab.import_csv(sym, p)
    lab.version, _ = lab.build_dataset(["SPY", "BIL"])
    lab.imp = lab.import_strategy(builtin_path("specs", "TT-SPY-SMA.qls.yaml"))
    yield lab
    lab.close()


def test_exploratory_backtest_never_sees_holdout(lab):
    out = lab.backtest(lab.imp.strategy_hash, lab.version)
    assert out.result.equity.index.max() <= __import__("pandas").Timestamp("2018-12-31")
    assert lab.registry.holdout_ledger() == []


def test_final_evaluation_requires_confirmation_and_uses_confirmed_params(lab):
    with pytest.raises(PermissionError):
        lab.final_evaluation(lab.imp.strategy_hash, lab.version)
    lab.confirm_candidate(lab.imp.strategy_hash, {"lookback_months": 12})
    assert lab.registry.current_state("TT-SPY-SMA") == "VALIDATION"
    out = lab.final_evaluation(lab.imp.strategy_hash, lab.version)
    e = lab.registry.experiment(out.experiment_id)
    assert e["config"]["strategy"]["params"]["lookback_months"] == 12
    assert e["strategy_hash"] == lab.imp.strategy_hash and e["strategy_origin"] == "claude"
    assert len(lab.registry.holdout_ledger()) == 1


def test_cli_selftest_exit_code():
    from quantlab.cli import main
    assert main(["selftest"]) == 0


def test_example_specs_copied_to_work_folder(tmp_path):
    from quantlab.services.lab import Lab

    lab = Lab(tmp_path / "QL")
    try:
        assert (tmp_path / "QL" / "examples" / "TT-SPY-SMA.qls.yaml").is_file()
        old = tmp_path / "QL" / "examples" / "BLOCK5-KR.qls.yaml"
        old.write_text(old.read_text(encoding="utf-8").replace("version: 1.1.0", "version: 1.0.0"), encoding="utf-8")
        same = tmp_path / "QL" / "examples" / "TT-SPY-SMA.qls.yaml"
        same.write_text(same.read_text(encoding="utf-8") + "# my note\n", encoding="utf-8")
        lab.copy_example_specs()    # the next start of a newer build
        assert "version: 1.1.0" in old.read_text(encoding="utf-8")
        assert same.read_text(encoding="utf-8").endswith("# my note\n")
        # an earlier build imported 1.0.0 into strategies/: the list still offers only 1.1.0
        stale = tmp_path / "QL" / "strategies" / "7f7e9147a186c7ad" / "BLOCK5-KR.qls.yaml"
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text(old.read_text(encoding="utf-8").replace("version: 1.1.0", "version: 1.0.0"), encoding="utf-8")
        listed = [p for p in lab.strategy_files() if p.name == "BLOCK5-KR.qls.yaml"]
        assert listed == [old]
    finally:
        lab.close()


def test_builtin_specs_import_and_resolve_their_policies(tmp_path):
    from quantlab.services.lab import Lab, builtin_path

    lab = Lab(tmp_path / "QL")
    try:
        for spec in sorted(builtin_path("specs").glob("*.qls.yaml")):
            res = lab.import_strategy(spec)
            assert res.state == "RESEARCH", (spec.name, res.problems)
            _, policy = lab.policy_for(res.loaded)
            assert policy["strategy_family"] == res.strategy_id
            un = res.loaded.spec["universe"]
        assert set(un["symbols"]) | ({un["index"]} if "index" in un else set()) == set(policy["universe"])
    finally:
        lab.close()
