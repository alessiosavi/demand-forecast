"""Offline identity publication contract for generated job wrappers."""

import shutil

import pytest


def copy_event(state):
    unit = state.relative_to(state.parents[1]).as_posix()
    return [
        "gcloud",
        "storage",
        "cp",
        str(state / "inputs.json"),
        f"gs://offline/state/{unit}/inputs.json",
    ]


class IdentityPublicationTests:
    result_path: str

    @pytest.mark.parametrize("failures", [0, 2, 3], ids=["success", "retry", "exhausted"])
    def test_identity_upload_before_setup(self, machine, failures):
        run, state, events, cloud = machine
        result = run(
            IDENTITY_COPY_FAILURES=str(failures),
            KILL_TIMEOUT=str(int(failures == 3)),
            STATE_URI="gs://offline/state//",
        )
        if failures == 3:
            assert result.returncode == 74, result.stderr
        else:
            assert result.returncode == 0, result.stderr
        calls = events()
        assert calls[0][:2] == ["python", "-"]
        assert calls[1][0] == "python" and calls[1][2] == "preflight"
        copy = copy_event(state)
        attempt = [["timeout", False], copy]
        startup = attempt + ([["sleep", "3"], *attempt] * min(failures, 2))
        assert calls[2 : 2 + len(startup)] == startup
        remote_identity = cloud / copy[-1].removeprefix("gs://offline/")
        if failures == 3:
            assert calls[2:] == startup
            assert result.stderr.splitlines() == [f"Failed to publish input identity to {copy[-1]}"]
            assert sorted(p.name for p in state.iterdir()) == ["inputs.json"]
            assert not (state.parents[2] / f"{state.parent.name}-cache").exists()
            assert not remote_identity.exists()
        else:
            assert calls[2 + len(startup)][0] in ("python", "git")
            assert remote_identity.read_bytes() == (state / "inputs.json").read_bytes()

    @pytest.mark.parametrize("has_identity", [True, False], ids=["identified", "unidentified"])
    def test_preflight_on_restored_result_only_state(self, machine, tmp_path, has_identity):
        run, state, events, cloud = machine
        initial = run()
        assert initial.returncode == 0, initial.stderr
        relative = state.relative_to(state.parents[2])
        replacement = tmp_path / "replacement machine"
        restored = replacement / relative
        artifact = restored / self.result_path
        artifact.parent.mkdir(parents=True)
        shutil.copyfile(state / self.result_path, artifact)
        if has_identity:
            shutil.copyfile(cloud / relative / "inputs.json", restored / "inputs.json")
        before = len(events())
        # Stop at the identity copy to isolate preflight from deeper result validation.
        result = run(RUN_DIR=str(replacement), IDENTITY_COPY_FAILURES="3")
        calls = events()[before:]
        assert calls[1][0] == "python" and calls[1][2] == "preflight"
        if has_identity:
            assert result.returncode == 74, result.stderr
            # Only preflight status 10 enters the timeout-wrapped copy branch.
            assert calls[2:4] == [["timeout", False], copy_event(restored)]
        else:
            assert result.returncode == 1
            assert (
                f"{state.parent.name} state has no valid input identity; refusing to overwrite"
                in result.stderr
            )
            assert len(calls) == 2
            assert sorted(p for p in restored.rglob("*") if p.is_file()) == [artifact]
            assert artifact.read_bytes() == (state / self.result_path).read_bytes()
