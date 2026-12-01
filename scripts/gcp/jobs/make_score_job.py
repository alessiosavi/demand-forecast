#!/usr/bin/env python3
"""Generate an offline, self-contained fev scoring job for the GCP guest."""

import argparse
import base64
import gzip
import hashlib
import importlib.util
import json
import re
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL_PACKAGES = {
    "timestral": "timestral @ git+https://github.com/mistralai/timestral.git@"
    "a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff",
    "chronos2": "chronos-forecasting==2.2.2",
}

# This payload runs on the guest. Preflight uses only the system Python stdlib;
# optional imports occur only after the pinned scoring environment is ready.
GUEST = r"""
import csv
import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def atomic(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False) as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def read(path):
    return json.loads(path.read_text())


def read_object(path):
    try:
        value = read(path)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def restored_config(config, root):
    # Recovery-only fixes remain compatible with the guest shipped in 139f3f7.
    # Preserve its recorded identity, including the adapter's checkpoint path.
    if config.get("covariates", "all") != "all":
        return config
    legacy = dict(config, guest_sha256="a726e1e81f4ad804683b5164aebbf38aefb2107a7983a0b4faad8b1de200916f")
    legacy.pop("covariates", None)
    if legacy in (read_object(root / "inputs.json"), read_object(root / "completed.json").get("inputs")):
        return legacy
    return config


def valid_checkpoint_hashes(value):
    return (isinstance(value, dict) and set(value) == {"config.json", "model.safetensors"}
            and all(isinstance(h, str) and len(h) == 64 and set(h) <= set("0123456789abcdef")
                    for h in value.values()))


def safe_child(root, name):
    parts = pathlib.PurePosixPath(name).parts
    if not parts or name.startswith("/") or any(p in (".", "..") for p in name.split("/")) or "\\" in name:
        raise ValueError("unsafe evidence/task path: " + name)
    path = root
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("symlink in score state: " + str(path))
    return path


def state_root(config):
    run = pathlib.Path(os.environ["RUN_DIR"])
    root = safe_child(run, "state/score/" + config["name"])
    root.mkdir(parents=True, exist_ok=True)
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("symlink in score state: " + str(path))
    return root


def evidence(root, mode, names, label):
    directory = root / mode
    rows = {}
    summary = directory / "summaries.csv"
    if summary.exists():
        with summary.open() as stream:
            for row in csv.DictReader(stream):
                if row.get("model_name") == label:
                    name = row.get("task")
                    if name in rows:
                        raise ValueError("duplicate task summary: " + name)
                    rows[name] = row
    completed = []
    for name in names:
        task = safe_child(directory, name)
        try:
            record = read(task / "run.json")
            windows = record["window_sha256"]
            valid = (name in rows and record.get("summary") is not None
                     and rows[name].get("run_identity") == record["run_identity"]
                     and bool(windows)
                     and all(digest(safe_child(task, p)) == h for p, h in windows.items()))
            if valid:
                completed.append(name)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    return completed


def preflight(config, root):
    identity = root / "inputs.json"
    marker = read_object(root / "completed.json")
    marker_inputs = marker.get("inputs")
    if isinstance(marker_inputs, dict) and marker_inputs.keys() == config.keys() and marker_inputs != config:
        raise ValueError("different inputs under the same score name; choose a new name")
    recorded = read_object(identity)
    if recorded.keys() == config.keys():
        if recorded != config:
            raise ValueError("different inputs under the same score name; choose a new name")
    else:
        if marker_inputs != config and any(
                p.name != "completed.json" and not p.name.endswith(".tmp") for p in root.iterdir()):
            raise ValueError("score state has no valid input identity; refusing to overwrite")
        # A matching completion marker carries the full identity independently;
        # remote copies can deliver it and task evidence before inputs.json.
        atomic(identity, config)
    try:
        if marker["schema"] != 1 or marker["inputs"] != config:
            return 10
        hashes = marker["artifacts"]
        if not hashes or not all(digest(safe_child(root, p)) == h for p, h in hashes.items()):
            return 10
        required = {"inputs.json", "environment.txt", "checkpoint-sha256.json", "tasks.yaml", "selected.json"}
        if config["names_uri"]:
            required.add("names.txt")
        if not required <= hashes.keys():
            return 10
        if digest(root / "tasks.yaml") != config["tasks_sha256"]:
            return 10
        if config["names_uri"] and digest(root / "names.txt") != config["names_sha256"]:
            return 10
        names = read(root / "selected.json")
        if not names or marker["checkpoint_sha256"] != read(root / "checkpoint-sha256.json"):
            return 10
        if set(marker["modes"]) != set(config["modes"]):
            return 10
        for mode in config["modes"]:
            report = marker["modes"][mode]
            if (report["requested"] != names or report["completed"] != names or report["failed"]
                    or report["exit_code"] != 0 or not math.isfinite(report["wall_seconds"])
                    or report["wall_seconds"] < 0):
                return 10
            if evidence(root, mode, names, config["name"] + "-" + mode) != names:
                return 10
            for name in names:
                record = read(root / mode / name / "run.json")
                required.add(mode + "/" + name + "/run.json")
                required.update(mode + "/" + name + "/" + p for p in record["window_sha256"])
            required.add(mode + "/summaries.csv")
        return 0 if required <= hashes.keys() else 10
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error):
        return 10


def image(scratch):
    import torch
    atomic(scratch / "image.json", {"python": sys.version.split()[0], "torch": torch.__version__,
                                  "torch_path": str(pathlib.Path(torch.__file__).resolve()),
                                  "cuda": torch.version.cuda})


def environment(config, root, scratch, python):
    from importlib import metadata
    import torch
    for name, expected in (("fev", "0.10.0"), ("datasets", "3.6.0"), ("huggingface-hub", "0.36.0")):
        if metadata.version(name) != expected:
            raise ValueError(name + " must remain pinned to " + expected)
    upstream = json.loads(metadata.distribution("simons").read_text("direct_url.json"))
    if upstream["vcs_info"]["commit_id"] != config["upstream_pin"]:
        raise ValueError("installed Simons commit does not match upstream pin")
    if torch.__version__ != "2.8.0+cu128" or torch.version.cuda != "12.8":
        raise ValueError("scoring requires stage-1 torch 2.8.0+cu128 / CUDA 12.8")
    if not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    drivers = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip().splitlines()
    if not drivers:
        raise ValueError("NVIDIA driver version is unavailable")
    facts = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
             "cuda_available": True, "nvidia_driver": drivers, "image": read(scratch / "image.json"),
             "repo_sha": config["repo_sha"], "upstream_pin": config["upstream_pin"],
             "decision": "Python 3.12 provisioned for stage-1 pins; scipy 1.16.3 requires >=3.11; image cp310 torch cannot be reused"}
    freeze = subprocess.check_output([python, "-m", "pip", "freeze"], text=True)
    path = scratch / "environment.txt"
    path.write_text(freeze + "\n# runtime " + json.dumps(facts, sort_keys=True) + "\n")
    os.replace(path, root / "environment.txt")


def fetch(uri, target):
    subprocess.run(["gcloud", "storage", "cp", uri, str(target)], check=True)


def inputs(config, root, scratch):
    for key, filename in (("tasks", "tasks.yaml"), ("names", "names.txt")):
        if not config[key + "_uri"]:
            continue
        target = scratch / filename
        fetch(config[key + "_uri"], target)
        if digest(target) != config[key + "_sha256"]:
            raise ValueError(key + " sha256 mismatch")
        os.replace(target, root / filename)
    download = scratch / "checkpoint"
    download.mkdir()
    for filename in ("config.json", "model.safetensors"):
        if config["checkpoint_uri"]:
            fetch(config["checkpoint_uri"].rstrip("/") + "/" + filename, download / filename)
        else:
            from huggingface_hub import hf_hub_download
            hf_hub_download(config["hub_weights"], filename, revision=config["hub_revision"],
                            token=False, local_dir=str(download))
        if not (download / filename).stat().st_size:
            raise ValueError("empty checkpoint file: " + filename)
    hashes = {name: digest(download / name) for name in ("config.json", "model.safetensors")}
    prior = root / "checkpoint-sha256.json"
    recorded = read_object(prior)
    marker = read_object(root / "completed.json")
    marker_hashes = marker.get("checkpoint_sha256") if marker.get("inputs") == config else None
    if valid_checkpoint_hashes(marker_hashes):
        # The marker is independent of a partial or damaged local hash manifest.
        recorded = marker_hashes
    elif not valid_checkpoint_hashes(recorded):
        if prior.exists() or (root / "completed.json").exists():
            raise ValueError("checkpoint hash evidence is damaged or missing; refusing to overwrite without matching completion hashes")
        recorded = None
    if recorded is not None and recorded != hashes:
        raise ValueError("different checkpoint contents under the same score name")
    atomic(prior, hashes)
    # The adapter hashes its absolute checkpoint path in the resume identity.
    # A fixed disposable path survives a new guest label/RUN_DIR, unlike mktemp.
    identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    base = pathlib.Path("/tmp") / ("demand-forecast-score-" + identity)
    checkpoint = safe_child(base.parent, base.name + "/checkpoint")
    checkpoint.mkdir(parents=True, mode=0o700, exist_ok=True)
    for filename in hashes:
        target = safe_child(checkpoint, filename)
        temporary = checkpoint / (filename + ".tmp")
        if temporary.is_symlink():
            raise ValueError("symlink in checkpoint scratch")
        shutil.copyfile(download / filename, temporary)
        os.replace(temporary, target)
    return checkpoint, hashes


def score(config, root, scratch, repo, python):
    from demand_forecast.bench.yardsticks.runner import load_tasks, read_names
    checkpoint, hashes = inputs(config, root, scratch)
    selection = "@" + str(root / "names.txt") if config["names_uri"] else None
    if selection:
        lines = (root / "names.txt").read_text().splitlines()
        if any("," in line or not line.strip() for line in lines):
            raise ValueError("names file must contain one task name per line")
    tasks = load_tasks(root / "tasks.yaml", read_names(selection))
    names = [task.task_name for task in tasks]
    if not names or len(set(names)) != len(names):
        raise ValueError("tasks must be nonempty and unique")
    for name in names:
        safe_child(root, name)
    atomic(root / "selected.json", names)
    reports = {}
    for mode in config["modes"]:
        directory = root / mode
        command = [python, str(repo / "scripts/fev_yardstick.py"), "--model", "simons",
                   "--checkpoint", str(checkpoint), "--processing", mode,
                   "--tasks", str(root / "tasks.yaml"), "--model-name", config["name"] + "-" + mode,
                   "--out-dir", str(directory), "--resume", "--keep-going"]
        if selection:
            command += ["--names", selection]
        if config["max_context"] is not None:
            command += ["--max-context", str(config["max_context"])]
        if config.get("covariates", "all") == "none":
            command += ["--covariates", "none"]
        start = time.monotonic()
        log = root / (mode + ".log")
        with log.open("w") as stream:
            status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
        with log.open(errors="replace") as stream:
            first_line = next((line.strip() for line in stream if line.strip()), "no scorer output")
        try:
            completed = evidence(root, mode, names, config["name"] + "-" + mode)
            failure_path = directory / "failures.json"
            failures = read(failure_path) if failure_path.exists() else {}
            if not isinstance(failures, dict) or any(not isinstance(v, dict) for v in failures.values()):
                raise ValueError("invalid scorer failures.json")
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
            # A damaged restored report must not prevent attempting the other mode.
            completed, failures = [], {}
            status = status or 2
            first_line = "scorer evidence invalid: " + str(error).splitlines()[0] + "; " + first_line
        failed = {}
        for name in names:
            if name in failures or name not in completed:
                message = failures.get(name, {}).get("message", "scorer exit " + str(status) + ": " + first_line)
                failed[name] = str(message).splitlines()[0] if str(message).splitlines() else "task incomplete"
        completed = [name for name in completed if name not in failed]
        report = {"requested": names, "completed": completed, "failed": failed,
                  "wall_seconds": time.monotonic() - start, "exit_code": status,
                  "checkpoint_sha256": hashes, "repo_sha": config["repo_sha"],
                  "upstream_pin": config["upstream_pin"], "tasks_sha256": config["tasks_sha256"]}
        reports[mode] = report
        atomic(root / (mode + "-status.json"), report)
    artifacts = {str(path.relative_to(root)): digest(path) for path in sorted(root.rglob("*"))
                 if path.is_file() and path.name != "completed.json" and not path.name.endswith(".tmp")}
    atomic(root / "completed.json", {"schema": 1, "inputs": config, "checkpoint_sha256": hashes,
                                     "modes": reports, "artifacts": artifacts})
    return int(any(report["failed"] or report["exit_code"] for report in reports.values()))


def main():
    action, config_file, scratch_dir, repo_dir, python = sys.argv[1:]
    config, scratch, repo = read(pathlib.Path(config_file)), pathlib.Path(scratch_dir), pathlib.Path(repo_dir)
    root = state_root(config)
    config = restored_config(config, root)
    if action == "preflight":
        return preflight(config, root)
    if action == "image":
        image(scratch)
    elif action == "environment":
        environment(config, root, scratch, python)
    elif action == "score":
        return score(config, root, scratch, repo, python)
    else:
        raise ValueError("unknown guest action")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        sys.exit("Score job failed: " + " ".join(str(error).splitlines()))
"""


_SIMONS_PACKAGE_CHECK = """    upstream = json.loads(metadata.distribution("simons").read_text("direct_url.json"))
    if upstream["vcs_info"]["commit_id"] != config["upstream_pin"]:
        raise ValueError("installed Simons commit does not match upstream pin")"""
_SIMONS_CHILD_ARGUMENTS = """"--model", "simons",
                   "--checkpoint", str(checkpoint), "--processing", mode,"""

_REFERENCE_REPLACEMENTS = (
    (
        "Simons package check",
        _SIMONS_PACKAGE_CHECK,
        """    package = config["model_package"]
    if config["model"] == "chronos2":
        if metadata.version("chronos-forecasting") != package.split("==")[1]:
            raise ValueError("installed Chronos package does not match pin")
    else:
        upstream = json.loads(metadata.distribution("timestral").read_text("direct_url.json"))
        if upstream["vcs_info"]["commit_id"] != package.rsplit("@", 1)[1]:
            raise ValueError("installed Timestral commit does not match pin")""",
    ),
    (
        "Simons child command",
        _SIMONS_CHILD_ARGUMENTS,
        """"--model", config["model"],
                   "--weights", config["hub_weights"], "--revision", config["hub_revision"],""",
    ),
)

_CHILD_TASK_ARGUMENTS = """
                   "--tasks", str(root / "tasks.yaml"), "--model-name", config["name"] + "-" + mode,
                   "--out-dir", str(directory), "--resume", "--keep-going"]
        if selection:
            command += ["--names", selection]
        if config["max_context"] is not None:
            command += ["--max-context", str(config["max_context"])]"""

_V5_REPLACEMENTS = (
    ("Simons package check", _SIMONS_PACKAGE_CHECK, ""),
    (
        "Simons child command",
        _SIMONS_CHILD_ARGUMENTS
        + _CHILD_TASK_ARGUMENTS
        + """
        if config.get("covariates", "all") == "none":
            command += ["--covariates", "none"]""",
        """"--model", "v5",
                   "--checkpoint", str(checkpoint), "--processing", "raw","""
        + _CHILD_TASK_ARGUMENTS
        + """
        if config["variant"] is not None:
            command += ["--variant", config["variant"]]""",
    ),
    (
        "checkpoint fetch files",
        """    download.mkdir()
    for filename in ("config.json", "model.safetensors"):""",
        """    download.mkdir()
    files = ("config.json", "model.safetensors", "parity.npz")
    for filename in files:""",
    ),
    (
        "checkpoint hash files",
        ' for name in ("config.json", "model.safetensors")',
        " for name in files",
    ),
    (
        "checkpoint hash keys",
        'set(value) == {"config.json", "model.safetensors"}',
        'set(value) == {"config.json", "model.safetensors", "parity.npz"}',
    ),
    (
        "export digest check",
        '}\n    prior = root / "checkpoint-sha256.json"',
        '''}
    # demand_forecast/models/v5/export.py: export_digest is the SHA-256 of
    # config.json's bytes, which in turn records the other two file digests.
    if hashes["config.json"] != config["export_digest"]:
        raise ValueError("v5 export sha256 mismatch: config.json")
    export_files = read_object(download / "config.json").get("files")
    if not isinstance(export_files, dict):
        raise ValueError("v5 config.json is missing export file digests")
    for name in ("model.safetensors", "parity.npz"):
        if hashes[name] != export_files.get(name):
            raise ValueError("v5 export sha256 mismatch: " + name)
    prior = root / "checkpoint-sha256.json"''',
    ),
    (
        # "v5-report.json" and "evidence_window_<i>.npz" are the names run_yardstick writes for a v5 task
        # (demand_forecast/bench/yardsticks/runner.py).
        "task evidence scan",
        """            windows = record["window_sha256"]
            valid = (name in rows and record.get("summary") is not None
                     and rows[name].get("run_identity") == record["run_identity"]
                     and bool(windows)
                     and all(digest(safe_child(task, p)) == h for p, h in windows.items()))""",
        """            windows = record["window_sha256"]
            evidence_hashes = record["evidence_sha256"]
            expected_evidence = {"v5-report.json"} | {
                f"evidence_window_{i}.npz" for i in range(len(windows))
            }
            valid = (name in rows and record.get("summary") is not None
                     and rows[name].get("run_identity") == record["run_identity"]
                     and math.isfinite(float(rows[name]["test_error"]))
                     and bool(windows)
                     and all(digest(safe_child(task, p)) == h for p, h in windows.items())
                     and evidence_hashes.keys() == expected_evidence
                     and all(digest(safe_child(task, p)) == h for p, h in evidence_hashes.items()))""",
    ),
    (
        "completion artifacts",
        """                required.update(mode + "/" + name + "/" + p for p in record["window_sha256"])""",
        """                required.update(mode + "/" + name + "/" + p for p in record["window_sha256"])
                required.update(mode + "/" + name + "/" + p for p in record["evidence_sha256"])""",
    ),
)


def _replace_guest(guest, replacements):
    for target, old, _ in replacements:
        count = guest.count(old)
        if count != 1:
            raise RuntimeError(f"expected exactly one {target} target, found {count}")
    for target, old, new in replacements:
        # An earlier replacement must neither create nor remove a later target.
        count = guest.count(old)
        if count != 1:
            raise RuntimeError(
                f"expected exactly one {target} target while replacing, found {count}"
            )
        guest = guest.replace(old, new)
    return guest


def _guest(model):
    # Preserve the registered Simons payload byte-for-byte.
    if model == "simons":
        return GUEST
    replacements = _V5_REPLACEMENTS if model == "v5" else _REFERENCE_REPLACEMENTS
    guest = _replace_guest(GUEST, replacements)
    if '"--model", "simons"' in guest:
        raise RuntimeError("specialized guest still contains Simons child arguments")
    return guest


def _v5_variants():
    # Read from this checkout, as third_party/simons/PINNED is: generate jobs from a checkout at --repo-sha.
    path = ROOT / "demand_forecast/bench/yardsticks/v5_variants.py"
    spec = importlib.util.spec_from_file_location("v5_variants", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.VARIANT_NAMES


def _sha(value, length, label):
    if not isinstance(value, str) or not re.fullmatch(rf"[0-9a-f]{{{length}}}", value):
        raise ValueError(f"{label} must be full {length}-character lowercase hex")


def _uri(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"gs://[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9_./:@+=-]+", value
    ):
        raise ValueError("URI must name an explicit gs:// bucket object or prefix")
    if any(part in (".", "..") for part in value[5:].split("/")):
        raise ValueError("URI cannot contain dot path components")


def generate(
    *,
    name,
    repo_sha,
    upstream_pin,
    tasks_uri,
    tasks_sha256,
    checkpoint_uri=None,
    hub_weights=None,
    hub_revision=None,
    names_uri=None,
    names_sha256=None,
    processing="both",
    max_context=None,
    covariates="all",
    model="simons",
    export_digest=None,
    variant=None,
):
    """Validate inputs and return a shell job, without fetching code, data or cloud state."""
    if model not in ("simons", "timestral", "chronos2", "v5"):
        raise ValueError("model must be simons, timestral, chronos2 or v5")
    if model == "v5":
        if hub_weights is not None or hub_revision is not None:
            raise ValueError("v5 does not accept Hub weights or revision")
        if not checkpoint_uri:
            raise ValueError("v5 requires an export checkpoint URI")
        _sha(export_digest, 64, "export digest")
        if processing not in ("raw", "both"):
            raise ValueError("v5 requires raw processing")
        processing = "raw"
        if variant is not None and variant not in _v5_variants():
            raise ValueError(f"unknown v5 variant {variant!r}")
        if covariates != "all":
            raise ValueError("v5 requires covariates all")
        # 16 is PATCH (demand_forecast/data/episode/schema.py), the floor Options.resolved() enforces for v5.
        if max_context is not None and (type(max_context) is not int or max_context < 16):
            raise ValueError("v5 max-context must be an integer of at least 16")
    elif variant is not None or export_digest is not None:
        raise ValueError("variant and export digest are supported only for v5")
    if model in MODEL_PACKAGES:
        if checkpoint_uri or not hub_weights or not hub_revision:
            raise ValueError(
                "reference models require Hub weights and revision; checkpoint URI is unsupported"
            )
        if processing != "both":
            raise ValueError(
                "reference models require the default processing; native output is stored as raw"
            )
    _sha(repo_sha, 40, "repo SHA")
    _sha(upstream_pin, 40, "upstream pin")
    if upstream_pin != (ROOT / "third_party/simons/PINNED").read_text().strip():
        raise ValueError("upstream pin must equal third_party/simons/PINNED")
    _sha(tasks_sha256, 64, "tasks sha256")
    _uri(tasks_uri)
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError(
            "name must start with a letter or digit and contain only letters, digits, underscore or hyphen"
        )
    if bool(checkpoint_uri) == bool(hub_weights):
        raise ValueError("choose exactly one checkpoint URI or Hub weights repository")
    if checkpoint_uri:
        _uri(checkpoint_uri)
        if hub_revision is not None:
            raise ValueError("Hub revision requires Hub weights")
    else:
        if not isinstance(hub_weights, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?", hub_weights
        ):
            raise ValueError("invalid Hub repository ID")
        _sha(hub_revision, 40, "Hub revision")
    if (names_uri is None) != (names_sha256 is None):
        raise ValueError("names URI and sha256 are required together")
    if names_uri is not None:
        _uri(names_uri)
        _sha(names_sha256, 64, "names sha256")
    if processing not in ("raw", "published", "both"):
        raise ValueError("processing must be raw, published or both")
    if covariates not in ("all", "none"):
        raise ValueError("covariates must be all or none")
    if max_context is not None and (type(max_context) is not int or max_context < 1):
        raise ValueError("max-context must be a positive integer")
    content = _guest(model).encode()
    guest_sha = hashlib.sha256(content).hexdigest()
    payload = gzip.compress(content, mtime=0)
    config = dict(
        name=name,
        repo_sha=repo_sha,
        upstream_pin=upstream_pin,
        tasks_uri=tasks_uri,
        tasks_sha256=tasks_sha256,
        checkpoint_uri=checkpoint_uri.rstrip("/") if checkpoint_uri else None,
        hub_weights=hub_weights,
        hub_revision=hub_revision,
        names_uri=names_uri,
        names_sha256=names_sha256,
        modes=["raw", "published"] if processing == "both" else [processing],
        max_context=max_context,
        covariates=covariates,
        guest_sha256=guest_sha,
    )
    package = "simons @ git+https://github.com/Abel-ai-lab/Simons.git@" + upstream_pin
    label = "Simons"
    if model == "v5":
        package = None
        config.update(model=model, export_digest=export_digest, variant=variant)
        label = model
    elif model in MODEL_PACKAGES:
        package = MODEL_PACKAGES[model]
        config.update(model=model, model_package=package, modes=["raw"])
        label = model
    model_requirement = " \\\n    " + shlex.quote(package) if package else ""
    encoded_config = base64.b64encode(json.dumps(config, sort_keys=True).encode()).decode()
    encoded_guest = base64.b64encode(payload).decode()
    return f'''#!/usr/bin/env bash
# {label} scoring {name}; repository {repo_sha}; upstream {upstream_pin}
set -euo pipefail
umask 077
: "${{RUN_DIR:?guest must export RUN_DIR}}"
: "${{STATE_URI:?guest must export STATE_URI}}"
case "$RUN_DIR" in /*) ;; *) echo "RUN_DIR must be absolute" >&2; exit 2 ;; esac
export RUN_DIR
export HOME="${{HOME:-$RUN_DIR/home}}"
export HF_HOME="$RUN_DIR/score-cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE HF_TOKEN HUGGING_FACE_HUB_TOKEN
export UV_CACHE_DIR="$RUN_DIR/score-cache/uv"
export UV_PYTHON_INSTALL_DIR="$RUN_DIR/score-cache/python"
mkdir -p "$RUN_DIR"
scratch=$(mktemp -d "$RUN_DIR/score-install-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
python3 - "$scratch" <<'SCORE_BUNDLE'
import base64, gzip, hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
packed = base64.b64decode("{encoded_guest}")
content = gzip.decompress(packed)
assert hashlib.sha256(content).hexdigest() == "{guest_sha}"
(root / "score.py").write_bytes(content)
(root / "inputs.json").write_bytes(base64.b64decode("{encoded_config}"))
SCORE_BUNDLE
repo="$scratch/repository"
python="$scratch/venv/bin/python"
guest() {{
    "$1" "$scratch/score.py" "$2" "$scratch/inputs.json" "$scratch" "$repo" "$python"
}}
status=0
guest python3 preflight || status=$?
if [[ $status == 0 ]]; then exit 0; fi
if [[ $status != 10 ]]; then exit "$status"; fi
# Publish the identity before the periodic copy can see partial results.
identity=score/{shlex.quote(name)}/inputs.json
state_uri="$STATE_URI"
while [[ $state_uri == */ ]]; do state_uri="${{state_uri%/}}"; done
destination="$state_uri/$identity"
for attempt in 1 2 3; do
    if {{
        timeout --foreground --kill-after=2s 15s gcloud storage cp \\
            "$RUN_DIR/state/$identity" "$destination"
    }} >"$scratch/identity-upload.log" 2>&1; then
        break
    else
        status=$?
    fi
    if [[ $attempt == 3 ]]; then
        detail=$(tail -n 1 "$scratch/identity-upload.log" 2>/dev/null) || detail=
        printf 'Failed to publish input identity to %s (exit %s): %s\\n' \\
            "$destination" "$status" "${{detail:0:300}}" >&2
        exit 74
    fi
    sleep 3
done
mkdir -p "$HOME" "$HF_DATASETS_CACHE" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR"
guest python3 image
bootstrap_uv() {{
    if [[ ! -x $scratch/uv-bootstrap/bin/uv ]]; then
        python3 -m pip install --target "$scratch/uv-bootstrap" uv
    fi
}}
# Start with the training job's proven system-site-packages / ensurepip fallback.
if ! python3 -m venv --system-site-packages "$scratch/venv"; then
    bootstrap_uv
    "$scratch/uv-bootstrap/bin/uv" venv --clear --seed --system-site-packages \\
        --python "$(command -v python3)" --no-python-downloads "$scratch/venv"
fi
# scipy==1.16.3 cannot run on the image's 3.10. Use stage 1's Python 3.12;
# cp310 torch is not ABI compatible, so install the stage-1 CUDA wheel explicitly.
if [[ $("$python" -c 'import sys; print("%d.%d" % sys.version_info[:2])') != 3.12 ]]; then
    bootstrap_uv
    "$scratch/uv-bootstrap/bin/uv" venv --clear --seed --system-site-packages \\
        --python 3.12 "$scratch/venv"
fi
git init "$repo"
git -C "$repo" remote add origin https://github.com/alessiosavi/demand-forecast.git
git -C "$repo" fetch --depth=1 origin {shlex.quote(repo_sha)}
git -C "$repo" checkout --detach FETCH_HEAD
[[ $(git -C "$repo" rev-parse HEAD) == {shlex.quote(repo_sha)} ]] || {{ echo 'repository SHA mismatch' >&2; exit 2; }}
"$python" -m pip install --upgrade pip
"$python" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$python" -m pip install -r "$repo/requirements-yardsticks.txt" --editable "$repo[bench]"{model_requirement}
"$python" -m pip check
guest "$python" environment
guest "$python" score
'''


def main():
    """Write one executable job; generation never contacts an external service."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["simons", "timestral", "chronos2", "v5"], default="simons"
    )
    for key in ("name", "repo-sha", "upstream-pin", "tasks-uri", "tasks-sha256"):
        parser.add_argument("--" + key, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint-uri")
    source.add_argument("--hub-weights")
    for key in ("hub-revision", "names-uri", "names-sha256", "export-digest", "variant"):
        parser.add_argument("--" + key)
    parser.add_argument("--processing", choices=["raw", "published", "both"], default="both")
    parser.add_argument("--max-context", type=int)
    parser.add_argument("--covariates", choices=["all", "none"], default="all")
    parser.add_argument("--output", required=True, type=Path)
    args = vars(parser.parse_args())
    output = args.pop("output")
    try:
        script = generate(**args)
    except ValueError as error:
        parser.error(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(script)
    output.chmod(0o755)


if __name__ == "__main__":
    main()
