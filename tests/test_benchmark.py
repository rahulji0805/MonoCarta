import inspect
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

import benchmark
import report
from benchmark import SEQUENCES, Run, plan_runs, power_conditions, process_all, run_config
from monocarta.features import OrbExtractor

NEW_FIELDS = ("num_features", "keypoints_mean")


def record(run, **values):
    numbers = {
        "tracked_percent": 98.0, "ate": 0.02, "rpe_translation": 0.01, "rpe_rotation_deg": 0.5,
        "loops": 0, "ms_mean": 100.0, "ms_median": 50.0, "ms_plain": 40.0, "ba_ms": 70.0,
        "keypoints_mean": 900.0,
    }  # fmt: skip
    return {**asdict(run), **numbers, **values}


def store(folder, records):
    folder.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(records):
        (folder / f"{len(list(folder.iterdir()))}-{i}.json").write_text(json.dumps(r))


def old_records():
    """Results of all default runs on fr1_xyz, without the fields that were added later."""
    runs = [r for r in plan_runs(["fr1_xyz"]) if not r.path.stem.endswith("-n1024")]
    records = [record(r, ate=0.01 * (r.seed + 1 + r.level)) for r in runs]
    return [{k: v for k, v in r.items() if k not in NEW_FIELDS} for r in records]


def extreme_orb_1024():
    """Values so far off that they would move any median or range they leak into."""
    runs = [r for r in plan_runs(["fr1_xyz"]) if r.path.stem.endswith("-n1024")]
    assert [r.timing for r in runs] == [False] * 5 + [True]
    return [record(r, ate=9.0, tracked_percent=1.0, ms_mean=4000.0, loops=77) for r in runs]


def report_lines(folder, records):
    store(folder / "benchmark", records)
    report.write_report(folder / "benchmark", folder / "docs")
    return (folder / "docs" / "results.md").read_text().splitlines()


def test_every_planned_run_has_its_own_file():
    runs = plan_runs(list(SEQUENCES))
    names = [r.path.name for r in runs]
    assert len(runs) == len(set(runs)) == len(set(names)) == 225
    assert sum(name.endswith("-n1024.json") for name in names) == 30


def test_only_another_budget_changes_the_file_name():
    assert Run("fr1_xyz").path.name == "fr1_xyz-orb-full-clean-0-0.json"
    assert Run("fr1_xyz", num_features=1500) == Run("fr1_xyz")
    learned = Run("fr1_desk", "aliked_lightglue", effect="dark", level=3, seed=4, num_features=1024)
    assert learned.path.name == "fr1_desk-aliked_lightglue-full-dark-3-4.json"
    cuda = Run("fr2_xyz", timing=True, cuda=True)
    assert cuda.path.name == "fr2_xyz-orb-full-clean-0-0-timing-cuda.json"
    small = Run("fr1_xyz", seed=2, num_features=1024)
    assert small.path.name == "fr1_xyz-orb-full-clean-0-2-n1024.json"
    small = Run("fr1_xyz", timing=True, num_features=1024)
    assert small.path.name == "fr1_xyz-orb-full-clean-0-0-timing-n1024.json"


def test_default_budgets_are_those_of_the_extractors():
    def default(extractor):
        return inspect.signature(extractor).parameters["num_features"].default

    assert default(OrbExtractor) == report.DEFAULT_FEATURES["orb"]
    pytest.importorskip("lightglue")
    from monocarta.learned import AlikedExtractor

    assert default(AlikedExtractor) == report.DEFAULT_FEATURES["aliked_lightglue"]


def test_the_budget_reaches_the_extractor():
    from monocarta.system import build_slam

    assert build_slam(run_config(Run("fr1_xyz"))).extractor.num_features == 1500
    small = Run("fr1_xyz", num_features=1024)
    assert build_slam(run_config(small)).extractor.num_features == 1024


def test_old_results_load_with_default_budget_and_separate_counts(tmp_path):
    store(tmp_path / "benchmark", old_records())
    counts = [
        {"sequence": "fr1_xyz", "frontend": f, "num_features": n, "keypoints_mean": m}
        for f, n, m in (("orb", 1500, 1400.0), ("aliked_lightglue", 1024, 800.0))
    ]
    (tmp_path / "keypoints.json").write_text(json.dumps(counts))
    for r in report.load_records(tmp_path / "benchmark"):
        budget, mean = (1500, 1400.0) if r["frontend"] == "orb" else (1024, 800.0)
        assert r["num_features"] == budget
        assert r["keypoints_mean"] == (mean if r["effect"] == "clean" else None)


def test_the_equal_budget_runs_only_add_their_own_rows(tmp_path, monkeypatch):
    plotted = []
    monkeypatch.setattr(report, "_plot_robustness", lambda records, *_: plotted.extend(records))
    before = report_lines(tmp_path / "a", old_records())
    after = report_lines(tmp_path / "b", old_records() + extreme_orb_1024())
    added = [line for line in after if "ORB (1024)" in line]
    assert [line for line in after if line not in added] == before
    accuracy, speed = added  # one row in the frontend table, one in the speed table
    assert "900.0" in accuracy  # ATE in cm
    assert "4000.0" in speed
    assert sum("ORB (1500) |" in line for line in after) == 2
    assert plotted
    assert all(r["num_features"] == report.DEFAULT_FEATURES[r["frontend"]] for r in plotted)


def test_keypoints_are_counted_on_every_frame():
    class FakeSlam:
        def process(self, count):
            frame = SimpleNamespace(features=[None] * count)
            return SimpleNamespace(milliseconds=2.0, is_keyframe=count > 5, frame=frame)

    assert process_all(FakeSlam(), [10, 0, 5]) == ([2.0] * 3, [True, False, False], [10, 0, 5])


def test_power_conditions(tmp_path):
    assert set(power_conditions(tmp_path).values()) == {None}
    for name, text in {
        "firmware/acpi/platform_profile": "performance",
        "devices/system/cpu/cpu0/cpufreq/scaling_governor": "powersave",
        "devices/system/cpu/cpu1/cpufreq/scaling_governor": "powersave",
        "class/power_supply/ACAD/type": "Mains",
        "class/power_supply/ACAD/online": "0",
    }.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text + "\n")
    conditions = power_conditions(tmp_path)
    assert conditions["power_mode"] == "performance"
    assert conditions["cpu_governor"] == "powersave"
    assert conditions["on_ac_power"] is False


def test_speed_is_not_measured_on_battery(monkeypatch):
    monkeypatch.setattr(benchmark, "power_conditions", lambda: {"on_ac_power": False})
    with pytest.raises(SystemExit, match="battery"):
        benchmark.require_ac_power()


def test_the_timing_check_does_not_overwrite_results():
    with pytest.raises(SystemExit, match="another folder"):
        benchmark.check_timing(benchmark.RESULTS)
