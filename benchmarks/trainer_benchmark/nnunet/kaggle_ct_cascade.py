"""Measure staged CT cascade capacity with the unmodified plan on Kaggle."""

import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_STAGES = ("prepare", "probe", "fit-lowres", "handoff", "probe-cascade", "fit-cascade", "predict")


def _download(case: dict, root: Path, url: str) -> None:
    import requests
    from requests.adapters import HTTPAdapter

    output = root / case["path"]
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with requests.Session() as session, output.open("wb") as stream:
        session.mount("https://", HTTPAdapter(max_retries=3))
        offset, size = case["offset"], case["size"]
        for start in range(offset, offset + size, 8 * 1024 * 1024):
            end = min(start + 8 * 1024 * 1024, offset + size) - 1
            with session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=60) as reply:
                if reply.status_code != 206 or not reply.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {start}-{end}/"):
                    raise RuntimeError(
                        f"Unexpected range response for {case['path']}: {reply.status_code}"
                    )
                block = reply.content
            if len(block) != end - start + 1:
                raise ValueError(f"Truncated byte range for {case['path']}")
            stream.write(block)
            digest.update(block)
    if digest.hexdigest() != case["sha256"]:
        raise ValueError(f"Downloaded CT data do not match the audit: {case['path']}")
    print(f"Verified {case['path']}", flush=True)


def _cgroup_memory() -> tuple[int | None, int | None]:
    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ):
        try:
            limit = int(Path(limit_path).read_text())
            if 0 < limit < 2**60:
                return limit, int(Path(usage_path).read_text())
        except (OSError, ValueError):
            continue
    return None, None


def _save_report(report: dict, output: Path) -> None:
    path = output / "kaggle_ct_cascade_report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _gpu_memory() -> int | None:
    """Measure GPU 0 total used memory (including other processes), in MiB."""
    try:
        value = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return int(value.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _run_stage(stage: str, command: list[str], output: Path, report: dict) -> None:
    import psutil

    log = output / f"{stage}.log"
    started = time.monotonic()
    memory = psutil.virtual_memory()
    limit, used = _cgroup_memory()
    gpu_start = _gpu_memory()
    entry = report["stages"][stage] = {
        "status": "running",
        "host_available_start_bytes": memory.available,
        "host_available_min_bytes": memory.available,
        "process_peak_rss_bytes": 0,
        "cgroup_limit_bytes": limit,
        "cgroup_usage_start_bytes": used,
        "cgroup_peak_usage_bytes": used,
        "gpu0_used_start_mib": gpu_start,
        "gpu0_peak_used_mib": gpu_start,
    }
    _save_report(report, output)
    print(f"Starting {stage}: host RAM available {memory.available / 2**30:.2f} GiB", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        process = psutil.Process(child.pid)
        last_report = started
        last_gpu_sample = started
        while child.poll() is None:
            try:
                rss = process.memory_info().rss
                entry["process_peak_rss_bytes"] = max(entry["process_peak_rss_bytes"], rss)
            except psutil.NoSuchProcess:
                pass
            entry["host_available_min_bytes"] = min(
                entry["host_available_min_bytes"], psutil.virtual_memory().available
            )
            _, used = _cgroup_memory()
            if used is not None:
                entry["cgroup_peak_usage_bytes"] = max(entry["cgroup_peak_usage_bytes"] or 0, used)
            if time.monotonic() - last_gpu_sample >= 1:
                gpu_used = _gpu_memory()
                if gpu_used is not None:
                    entry["gpu0_peak_used_mib"] = max(entry["gpu0_peak_used_mib"] or 0, gpu_used)
                last_gpu_sample = time.monotonic()
            if time.monotonic() - last_report >= 30:
                _save_report(report, output)
                print(
                    f"{stage}: peak observed RSS {entry['process_peak_rss_bytes'] / 2**30:.2f} GiB",
                    flush=True,
                )
                last_report = time.monotonic()
            time.sleep(0.2)
    entry.update(
        status="passed" if child.returncode == 0 else "failed",
        returncode=child.returncode,
        elapsed_seconds=round(time.monotonic() - started, 2),
    )
    _save_report(report, output)
    print(
        "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]), flush=True
    )
    if child.returncode != 0:
        raise subprocess.CalledProcessError(child.returncode, command)


def main(
    runner: Path | None = None,
    protocol_revision: str | None = None,
    *,
    intensity_augmentation: bool = False,
) -> None:
    """Run audited inputs, gating each model's fit on its augmented batch probe."""
    mounts = list(Path("/kaggle/input").rglob("ct_inputs.json"))
    if len(mounts) != 1:
        raise FileNotFoundError("Attach exactly one private CT cascade input bundle.")
    bundle = mounts[0].parent
    inputs = json.loads(mounts[0].read_text(encoding="utf-8"))
    output = Path("/kaggle/working")
    scratch = Path(tempfile.mkdtemp(prefix="medicai_ct_"))
    work_dir = scratch / "run"
    script = runner or Path(__file__).with_name("nnunet_ct_cascade.py")
    report = {
        "revision": inputs["revision"],
        "protocol_revision": protocol_revision,
        "runner_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "plan_mode": "unmodified",
        "intensity_augmentation": intensity_augmentation,
        "stages": {stage: {"status": "not_started"} for stage in _STAGES},
    }
    _save_report(report, output)

    os.environ.update(
        KERAS_BACKEND="jax",
        JAX_PLATFORMS="cuda,cpu",
        CUDA_VISIBLE_DEVICES="0",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        PYTHONUNBUFFERED="1",
    )
    gpu = subprocess.check_output(["nvidia-smi", "-L"], text=True).splitlines()
    pip = [sys.executable, "-m", "pip"]
    subprocess.run([*pip, "uninstall", "-y", "jax-cuda13-plugin", "jax-cuda13-pjrt"], check=True)
    wheel = bundle / inputs["wheel"]
    report["wheel_sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()
    _save_report(report, output)
    subprocess.run(
        [
            *pip,
            "install",
            "-q",
            f"medicai[nnunet] @ {wheel.as_uri()}",
            "keras==3.16.0",
            "jax[cuda12]==0.12.1",
            "scikit-image",
            "psutil",
            "requests",
        ],
        check=True,
    )
    import psutil

    report["session"] = {
        "gpu_inventory": gpu,
        "gpu_used": gpu[0],
        "host_total_bytes": psutil.virtual_memory().total,
        "host_available_bytes": psutil.virtual_memory().available,
        "cgroup_limit_bytes": _cgroup_memory()[0],
    }
    _save_report(report, output)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        list(
            executor.map(
                lambda file: _download(file, scratch, inputs["archive_url"]), inputs["files"]
            )
        )
    manifest = inputs["manifest"]
    for case in manifest["cases"]:
        case["image"] = str(scratch / case["image"])
        case["label"] = str(scratch / case["label"])
    manifest_path = scratch / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for stage in _STAGES:
        cmd = [sys.executable, str(script), stage, "--work-dir", str(work_dir)]
        if stage == "prepare":
            cmd += ["--manifest", str(manifest_path), "--audit-dir", str(bundle), "--planned"]
            if intensity_augmentation:
                cmd.append("--intensity-augmentation")
        _run_stage(stage, cmd, output, report)
        filename = "training_report.json" if stage == "fit-cascade" else f"{stage}_report.json"
        report["stages"][stage]["result"] = json.loads((work_dir / filename).read_text())
        _save_report(report, output)


if __name__ == "__main__":
    main()
