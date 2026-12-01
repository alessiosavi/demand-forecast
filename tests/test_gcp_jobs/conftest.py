"""Optional source integration: SIMONS_UPSTREAM must name the pinned clean clone."""

import importlib.util
import os
import shutil
import sys
import textwrap
from pathlib import Path

import pytest

pytest.register_assert_rewrite("tests.test_gcp_jobs.identity_publication")

ROOT = Path(__file__).resolve().parents[2]


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def job_copy_commands():
    """Simulate bounded GCS uploads and retry delays for the shell job fixtures."""

    def install(bins, download_commands):
        (bins / "timeout").write_text(
            "#!/bin/bash\n"
            "[[ $1 == --kill-after=* && $2 == *s && $3 == gcloud ]] || exit 99\n"
            "ready=false\n[[ ! -d $HF_DATASETS_CACHE ]] || ready=true\n"
            'printf \'["timeout", %s]\\n\' "$ready" >> "$EVENTS"\n'
            "shift 2\n"
            'if [[ ${KILL_TIMEOUT:-0} == 1 ]]; then "$@" || kill -KILL "$$"; exit 0; fi\n'
            'exec "$@"\n'
        )
        (bins / "sleep").write_text(
            '#!/bin/bash\nprintf \'["sleep", "%s"]\\n\' "$1" >> "$EVENTS"\n'
        )
        (bins / "gcloud").write_text(
            f"#!{sys.executable}\n"
            + textwrap.dedent("""\
            import json, os, pathlib, shutil, sys
            args = sys.argv[1:]
            log = pathlib.Path(os.environ['EVENTS'])
            event = json.dumps(['gcloud', *args])
            with log.open('a') as stream:
                stream.write(event + '\\n')
            if args[:2] == ['storage', 'cp'] and len(args) == 4 and args[3].startswith('gs://'):
                source, destination = args[2:]
                if pathlib.Path(source).name == 'inputs.json':
                    attempts = log.read_text().splitlines().count(event)
                    if attempts <= int(os.environ.get('IDENTITY_COPY_FAILURES', '0')):
                        sys.exit('simulated GCS upload failure')
                if os.environ.get('FAIL_UPLOAD') == pathlib.Path(source).name:
                    sys.exit(23)
                assert destination.startswith('gs://offline/')
                target = pathlib.Path(os.environ['CLOUD']) / destination.removeprefix('gs://offline/')
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                sys.exit(0)
            """)
            + textwrap.dedent(download_commands)
        )

    return install


@pytest.fixture(scope="session")
def jobs():
    return module_at("make_simons_job", ROOT / "scripts/gcp/jobs/make_simons_job.py")


@pytest.fixture(scope="session")
def upstream(tmp_path_factory):
    source = os.environ.get("SIMONS_UPSTREAM")
    if not source or not (Path(source) / "src/simons").is_dir():
        pytest.skip("set SIMONS_UPSTREAM to a clean Simons clone at third_party/simons/PINNED")
    target = tmp_path_factory.mktemp("patched-simons")
    for name in ("src", "configs", ".git"):
        shutil.copytree(Path(source) / name, target / name)
    installer = module_at("prepare_simons", ROOT / "third_party/simons/prepare.py")
    installer.prepare(target, ROOT / "third_party/simons")
    sys.path.insert(0, str(target / "src"))
    yield target
    sys.path.remove(str(target / "src"))


@pytest.fixture
def audit_receipt():
    """Write the corpus release handshake for tiny local layout fixtures."""
    import json

    def write(corpus):
        (corpus / "attempt-status.json").write_text(
            json.dumps(dict(attempt_id="tiny", complete=True, exit_code=0))
        )
        (corpus / "audit.json").write_text(
            json.dumps(
                dict(
                    attempt_id="tiny",
                    valid=True,
                    exit_code=0,
                    folders=[dict(folder="dataset", status="allowed", verdict="clean")],
                )
            )
        )

    return write
