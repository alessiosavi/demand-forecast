"""Offline identity publication contract for generated job wrappers."""

import fcntl
import os
import shutil
import signal
import subprocess
import time
from contextlib import suppress
from pathlib import Path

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

    @pytest.mark.parametrize(
        "failures, kill_timeout",
        [(0, False), (2, False), (3, False), (3, True)],
        ids=["success", "retry", "exhausted", "killed"],
    )
    def test_identity_upload_before_setup(self, machine, failures, kill_timeout):
        run, state, events, cloud = machine
        result = run(
            IDENTITY_COPY_FAILURES=str(failures),
            KILL_TIMEOUT=str(int(kill_timeout)),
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
        assert "simulated GCS upload" not in result.stdout + result.stderr
        if failures == 3:
            assert calls[2:] == startup
            lines = result.stderr.splitlines()
            if kill_timeout:
                assert len(lines) == 1
                assert lines[0].startswith(
                    f"Failed to publish input identity to {copy[-1]} (exit 137): "
                )
                assert "Killed" in lines[0]
            else:
                detail = ("permission denied on attempt 3: " + "x" * 300)[:300]
                assert lines == [
                    f"Failed to publish input identity to {copy[-1]} (exit 1): {detail}"
                ]
            assert sorted(p.name for p in state.iterdir()) == ["inputs.json"]
            assert not (state.parents[2] / f"{state.parent.name}-cache").exists()
            assert not remote_identity.exists()
        else:
            assert calls[2 + len(startup)][0] in ("python", "git")
            assert remote_identity.read_bytes() == (state / "inputs.json").read_bytes()

    def test_cancel_stops_identity_writer(self, machine, tmp_path, gnu_timeout):
        run, state, _, cloud = machine

        def launch(command, *, env, **kwargs):
            stub_timeout = Path(env["PATH"].split(os.pathsep, 1)[0]) / "timeout"
            stub_timeout.unlink()
            stub_timeout.symlink_to(gnu_timeout)
            return subprocess.Popen(
                [
                    gnu_timeout,
                    "--signal=TERM",
                    "--kill-after=30s",
                    "30s",
                    "bash",
                    "-c",
                    'status=0; "$@" || status=$?; exit "$status"',
                    "outer",
                    *command,
                ],
                env=env,
                **kwargs,
            )

        with run(launch=launch, BLOCK_IDENTITY_COPY=str(tmp_path)) as job:
            upload_group = None
            try:
                started = tmp_path / "copy-started"
                for _ in range(500):
                    if started.exists() or job.poll() is not None:
                        break
                    time.sleep(0.01)
                assert started.exists(), "identity copy never started"
                upload_group = int(started.read_text())
                os.killpg(job.pid, signal.SIGTERM)
                time.sleep(2)
                # macOS answers EPERM, not ESRCH, when every member of the group has already exited and waits to be reaped
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(job.pid, signal.SIGKILL)
                assert job.wait(timeout=5) != 0
                (tmp_path / "permit-late-write").touch()
                # The stub holds this lock until it dies or finishes the copy.
                # This also works when an orphan is waiting to be reaped.
                with (tmp_path / "copy.lock").open("r+") as lock:
                    for _ in range(500):
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            time.sleep(0.01)
                    else:
                        pytest.fail("identity writer still holds its lock after cancellation")
                destination = copy_event(state)[-1]
                assert not (cloud / destination.removeprefix("gs://offline/")).exists()
                assert upload_group == job.pid
            finally:
                for group in {job.pid, upload_group} - {None}:
                    with suppress(ProcessLookupError, PermissionError):
                        os.killpg(group, signal.SIGKILL)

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
