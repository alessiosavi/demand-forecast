"""Weighted cloud guest with real saved forecasts and fev, using offline storage."""

import hashlib
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

fev = pytest.importorskip("fev")
np = pytest.importorskip("numpy")
yaml = pytest.importorskip("yaml")

from demand_forecast.bench.yardsticks import ensemble as ensemble_module  # noqa: E402
from demand_forecast.bench.yardsticks import run_yardstick  # noqa: E402
from scripts.fev_ensemble import main as ensemble_main  # noqa: E402
from tests.test_bench.test_fev_ensemble import OffsetAdapter, snapshot  # noqa: E402
from tests.test_bench.test_fev_ensemble import make_v5_member as make_v5_member  # noqa: E402
from tests.test_bench.test_yardsticks import (  # noqa: E402
    offline_only as offline_only,
)
from tests.test_bench.test_yardsticks import (  # noqa: E402
    scenario as scenario,
)
from tests.test_gcp_jobs.test_ensemble_job import (  # noqa: E402
    ROOT,
    URIS,
    arguments,
    load,
    rehash,
    sha,
    synthetic_member,
    unpack_config,
    use_bundle_guest,
    write,
    write_v5_score_unit,
)
from tests.test_gcp_jobs.test_ensemble_job import (  # noqa: E402
    jobs as jobs,
)
from tests.test_gcp_jobs.test_ensemble_job import (  # noqa: E402
    members as members,
)


@pytest.mark.parametrize("processing", ["raw", "published", "both"])
@pytest.mark.parametrize("reference_first", [False, True])
def test_weighted_mixed_guest_real_fev(
    members, scenario, tmp_path, monkeypatch, processing, reference_first
):
    guest, config, root, scratch, cloud = members
    tasks, options, _ = scenario
    uris = [*URIS, "gs://offline/score/seed33"]
    reference_index = 0 if reference_first else 2
    weight_text = [".5", ".25", ".25"] if reference_first else [".25", ".25", ".5"]
    modes = ["raw", "published"] if processing == "both" else [processing]
    config.update(member_uris=uris, member_weights=weight_text, modes=modes)
    config["name"] += "_" + hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]
    (cloud / "tasks.yaml").write_text(yaml.safe_dump({"tasks": [task.to_dict() for task in tasks]}))
    config["tasks_sha256"] = sha(cloud / "tasks.yaml")
    sources = []
    for index, uri in enumerate(uris):
        directory = cloud / uri.removeprefix("gs://offline/")
        if not directory.exists():
            synthetic_member(directory, index)
        reference = index == reference_index
        folders = ["raw"] if reference else modes
        weights = tmp_path / f"mixed-weights-{index}"
        weights.mkdir()
        (weights / "config.json").write_text("{}")
        (weights / "model.safetensors").write_bytes(f"seed {index}".encode())
        for mode in ["raw", "published"]:
            shutil.rmtree(directory / mode)
        for folder in folders:
            run_yardstick(
                tasks,
                replace(
                    options,
                    model="timestral" if reference else "simons",
                    processing=None if reference else folder,
                    weights=str(weights),
                    model_name=f"seed{index}-{folder}",
                ),
                directory / folder,
                adapter_factory=lambda _, i=index: OffsetAdapter(i * 2),
            )
        inputs = load(directory / "inputs.json")
        inputs.update(tasks_sha256=config["tasks_sha256"], modes=folders)
        if reference:
            inputs.update(model="timestral", model_package="synthetic native reference")
        write(directory / "inputs.json", inputs)
        write(directory / "selected.json", [task.task_name for task in tasks])
        marker = load(directory / "completed.json")
        marker["inputs"] = inputs
        marker["modes"] = {
            folder: {
                **marker["modes"][folder],
                "requested": [task.task_name for task in tasks],
                "completed": [task.task_name for task in tasks],
            }
            for folder in folders
        }
        write(directory / "completed.json", marker)
        rehash(directory)
        sources.append(directory)
    original_run = subprocess.run
    calls = []

    def execute(args, **kwargs):
        if len(args) < 2 or not str(args[1]).endswith("fev_ensemble.py"):
            return original_run(args, **kwargs)
        calls.append(args)
        return SimpleNamespace(returncode=ensemble_main(args[2:]))

    monkeypatch.setattr(subprocess, "run", execute)
    assert guest["preflight"](config, root) == 10
    (root / "environment.txt").write_text("real fev, offline test storage\n")
    assert guest["average"](config, root, scratch, ROOT, sys.executable) == 0
    assert guest["preflight"](config, root) == 0
    marker = load(root / "completed.json")
    parity_count = 5 if processing == "both" else 3
    assert len(marker["parity"]) == parity_count
    assert ["--allow-identical-members" in args for args in calls] == [True] * parity_count + [
        False
    ] * len(modes)
    for args in calls[:parity_count]:
        assert "--member-weight" not in args
    for mode in modes:
        record = load(root / mode / tasks[0].task_name / "run.json")
        if mode == "published":
            assert record["configuration"]["options"]["processing"] == "published"
        for index in range(tasks[0].num_windows):
            name = tasks[0].task_name + f"/window_{index}.npz"
            contributions = []
            for member_index, (source, weight) in enumerate(zip(sources, weight_text, strict=True)):
                folder = "raw" if member_index == reference_index else mode
                with np.load(source / folder / name) as saved:
                    contributions.append(float(weight) * saved["arrays"].astype(np.float64))
            expected = contributions[0] + contributions[1] + contributions[2]
            with np.load(root / mode / name) as actual:
                np.testing.assert_array_equal(actual["arrays"], expected)
    before = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }
    assert guest["preflight"](config, root) == 0
    assert before == {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("case", ["clean", "resume", "corrected-selection"])
def test_weighted_v5_guest_real_fev(
    members, jobs, scenario, make_v5_member, tmp_path, monkeypatch, case
):
    guest, config, root, scratch, cloud = members
    first = scenario[0][0]
    tasks = [first, fev.Task(**{**first.to_dict(), "task_name": "synthetic/second"})]
    names = [task.task_name for task in tasks]
    (cloud / "tasks.yaml").write_text(yaml.safe_dump({"tasks": [task.to_dict() for task in tasks]}))
    (cloud / "names.txt").write_text("\n".join(names) + "\n")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    script = jobs.generate(
        **arguments(
            name="v5-blend-" + hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16],
            tasks_sha256=sha(cloud / "tasks.yaml"),
            names_uri="gs://offline/names.txt",
            names_sha256=sha(cloud / "names.txt"),
            member_weights=[".9", ".1"],
            processing="raw",
            model="v5",
        )
    )
    config.update(unpack_config(script, bundle))
    assert config["guest_sha256"] == sha(bundle / "ensemble.py")
    use_bundle_guest(guest, bundle)
    sources = []
    for index, uri in enumerate(URIS):
        directory = cloud / uri.removeprefix("gs://offline/")
        shutil.rmtree(directory)
        name = f"v5-member-{index}"
        source = directory / "raw"
        hashes = make_v5_member(index, source, label=name + "-raw", selected=tasks)
        for filename in ("tasks.yaml", "names.txt"):
            shutil.copyfile(cloud / filename, directory / filename)
        (directory / "environment.txt").write_text("synthetic score environment\n")
        (directory / "raw.log").write_text("synthetic v5 score completed\n")
        selected = names[::-1] if case == "corrected-selection" else names
        write_v5_score_unit(directory, config, name, selected, hashes)
        sources.append(source)

    original_run = subprocess.run
    calls = []

    def execute(args, **kwargs):
        if len(args) < 2 or not str(args[1]).endswith("fev_ensemble.py"):
            return original_run(args, **kwargs)
        calls.append("--allow-identical-members" in args)
        return SimpleNamespace(returncode=ensemble_main(args[2:]))

    monkeypatch.setattr(subprocess, "run", execute)
    assert guest["preflight"](config, root) == 10
    (root / "environment.txt").write_text("real fev, offline test storage\n")
    if case == "corrected-selection":
        with pytest.raises(ValueError, match=rf"member {URIS[0]}: selected\.json:") as error:
            guest["average"](config, root, scratch, ROOT, sys.executable)
        assert not (root / "members").exists()
        assert not (root / "resolved-inputs.json").exists()
        assert names[0] in str(error.value)
        assert calls == []
        for source in sources:
            directory = source.parent
            hashes = load(directory / "checkpoint-sha256.json")
            write_v5_score_unit(
                directory, config, load(directory / "inputs.json")["name"], names, hashes
            )
        assert guest["preflight"](config, root) == 10
    if case == "resume":

        class InterruptedAverage(BaseException):
            pass

        save_window = ensemble_module._save_window
        stop_at = root / "raw" / names[1] / "window_1.npz"

        def interrupt_window(path, *args):
            if Path(path) == stop_at:
                raise InterruptedAverage
            return save_window(path, *args)

        with monkeypatch.context() as patch:
            patch.setattr(ensemble_module, "_save_window", interrupt_window)
            with pytest.raises(InterruptedAverage):
                guest["average"](config, root, scratch, ROOT, sys.executable)
        assert calls == [True, True, False]
        assert stop_at.with_name("window_0.npz").is_file()
        assert not stop_at.exists()
        assert not (root / "completed.json").exists()
        completed_task = snapshot(root / "raw" / names[0])
        restored = tmp_path / "restored"
        shutil.copytree(root, restored)
        shutil.rmtree(root)
        root = restored
        assert guest["preflight"](config, root) == 10
        calls.clear()

    assert guest["average"](config, root, scratch, ROOT, sys.executable) == 0
    assert calls == [True, True, False]
    before = snapshot(root)
    assert guest["preflight"](config, root) == 0
    assert snapshot(root) == before
    if case == "resume":
        assert snapshot(root / "raw" / names[0]) == completed_task
    marker = load(root / "completed.json")
    assert marker["modes"]["raw"]["completed"] == names
    assert set(marker["parity"]) == {"0-raw", "1-raw"}
    for index, uri in enumerate(URIS):
        report = marker["parity"][f"{index}-raw"]
        assert report["member"] == uri
        assert report["success"] and report["tasks_compared"] == len(tasks)
        assert report["columns_compared"] > 1
    for task in tasks:
        for index in range(task.num_windows):
            path = Path(task.task_name) / f"window_{index}.npz"
            with (
                np.load(sources[0] / path, allow_pickle=False) as left,
                np.load(sources[1] / path, allow_pickle=False) as right,
                np.load(root / "raw" / path, allow_pickle=False) as actual,
            ):
                expected = 0.9 * left["arrays"].astype(np.float64) + 0.1 * right["arrays"].astype(
                    np.float64
                )
                np.testing.assert_allclose(actual["arrays"], expected, rtol=0, atol=1e-9)
