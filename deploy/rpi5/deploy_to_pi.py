"""Minimal bundle packager & SSH deployer for Raspberry Pi 5 WaveFormer INT8 inference."""

from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import posixpath
import shutil
import subprocess
import sys
import tarfile
from typing import Sequence

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

# Single-source-of-truth manifest mapping local relative path -> archive relative path & file mode.
PI5_BUNDLE_ENTRIES: tuple[tuple[str, str, int, bool], ...] = (
    # (local_rel_path, archive_rel_path, mode, required)
    ("requirements-pi5.txt", "requirements-pi5.txt", 0o644, True),
    ("scripts/run_pi5_edge.py", "scripts/run_pi5_edge.py", 0o755, True),
    ("scripts/run_pi5_ros2.py", "scripts/run_pi5_ros2.py", 0o755, True),
    ("scripts/run_pi5_ros2_calibration.py", "scripts/run_pi5_ros2_calibration.py", 0o755, True),
    ("src/__init__.py", "src/__init__.py", 0o644, True),
    ("src/preprocess.py", "src/preprocess.py", 0o644, True),
    ("src/params.yaml", "src/params.yaml", 0o644, True),
    ("src/kinematics/__init__.py", "src/kinematics/__init__.py", 0o644, True),
    ("src/kinematics/mapping.py", "src/kinematics/mapping.py", 0o644, True),
    ("src/kinematics/intent_mapping.py", "src/kinematics/intent_mapping.py", 0o644, True),
    ("src/kinematics/udp_sender.py", "src/kinematics/udp_sender.py", 0o644, True),
    ("src/model/__init__.py", "src/model/__init__.py", 0o644, True),
    ("src/model/loader.py", "src/model/loader.py", 0o644, True),
    ("src/model/waveformer_calibration.py", "src/model/waveformer_calibration.py", 0o644, True),
    ("src/model/waveformer_onnx.py", "src/model/waveformer_onnx.py", 0o644, True),
    ("src/ros2/__init__.py", "src/ros2/__init__.py", 0o644, True),
    ("src/ros2/bridge.py", "src/ros2/bridge.py", 0o644, True),
    ("src/stream/__init__.py", "src/stream/__init__.py", 0o644, True),
    ("src/stream/ring_buffer.py", "src/stream/ring_buffer.py", 0o644, True),
    ("src/stream/ble_myo.py", "src/stream/ble_myo.py", 0o644, True),
    ("src/stream/mock_myo.py", "src/stream/mock_myo.py", 0o644, True),
    ("src/stream/worker.py", "src/stream/worker.py", 0o644, True),
    ("models/waveformer_pi5_compact_int8.onnx", "models/waveformer_pi5_compact_int8.onnx", 0o644, True),
    ("models/waveformer_pi5_compact_meta.json", "models/waveformer_pi5_compact_meta.json", 0o644, True),
    ("models/waveformer_calib_d128_w100.json", "models/waveformer_calib_d128_w100.json", 0o644, False),
    ("deploy/rpi5/run_pi5.sh", "run_pi5.sh", 0o755, True),
    ("deploy/rpi5/run_pi5_ros2.sh", "run_pi5_ros2.sh", 0o755, True),
    ("deploy/rpi5/calibrate_pi5_ros2.sh", "calibrate_pi5_ros2.sh", 0o755, True),
    ("deploy/rpi5/waveformer_pi.launch.py", "waveformer_pi.launch.py", 0o644, True),
    ("deploy/rpi5/bri-edge.service", "bri-edge.service", 0o644, True),
)

_TEXT_SUFFIXES = {".py", ".sh", ".service", ".txt", ".yaml", ".yml", ".json", ".md"}


def get_bundle_file_list(project_root: pathlib.Path = PROJECT_ROOT) -> list[tuple[pathlib.Path, str, int]]:
    """Resolve and validate the minimal list of files packaged for Raspberry Pi 5."""
    resolved: list[tuple[pathlib.Path, str, int]] = []
    for local_rel, arc_rel, mode, required in PI5_BUNDLE_ENTRIES:
        local_path = project_root / local_rel
        if not local_path.is_file():
            if required:
                raise FileNotFoundError(f"Required Pi 5 bundle file missing: {local_path}")
            continue
        resolved.append((local_path, arc_rel, mode))
    return resolved


def build_bundle_tar_gz(project_root: pathlib.Path = PROJECT_ROOT) -> tuple[bytes, int, int]:
    """Create an in-memory `.tar.gz` containing only the minimal Pi 5 edge files (LF normalized)."""
    entries = get_bundle_file_list(project_root)
    buf = io.BytesIO()
    raw_bytes = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for local_path, arc_rel, mode in entries:
            data = local_path.read_bytes()
            if local_path.suffix.lower() in _TEXT_SUFFIXES:
                data = data.replace(b"\r\n", b"\n")
            raw_bytes += len(data)
            info = tarfile.TarInfo(name=posixpath.normpath(arc_rel))
            info.size = len(data)
            info.mode = mode
            tf.addfile(info, io.BytesIO(data))
    gz_bytes = buf.getvalue()
    return gz_bytes, raw_bytes, len(gz_bytes)


def _ssh_exec_paramiko(client: object, cmd: str, check: bool = True) -> tuple[int, str, str]:
    stdin, stdout, stderr = client.exec_command(cmd)  # type: ignore[attr-defined]
    _ = stdin
    rc = stdout.channel.recv_exit_status()
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    if check and rc != 0:
        raise RuntimeError(f"Remote command failed (rc={rc}): {cmd}\nSTDOUT:\n{out}\nSTDERR:\n{err}")
    return rc, out, err


def deploy_via_paramiko(
    pi_host: str,
    user: str,
    password: str | None,
    remote_dir: str,
    laptop_ip: str,
    gz_bytes: bytes,
    setup_venv: bool,
    run_benchmark: bool,
    check_ble: bool,
) -> None:
    import paramiko

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        hostname=pi_host,
        username=user,
        password=password,
        timeout=10.0,
        look_for_keys=True,
        allow_agent=True,
    )
    try:
        resolved_dir = remote_dir
        if resolved_dir.startswith("~/"):
            _, home_out, _ = _ssh_exec_paramiko(client, "printf %s \"$HOME\"")
            resolved_dir = posixpath.join(home_out.strip(), resolved_dir[2:])

        _ssh_exec_paramiko(client, f"mkdir -p '{resolved_dir}'")

        tar_remote = posixpath.join(resolved_dir, ".bundle.tar.gz")
        sftp = client.open_sftp()
        try:
            with sftp.file(tar_remote, "wb") as rf:
                rf.write(gz_bytes)
        finally:
            sftp.close()

        extract_cmd = (
            f"cd '{resolved_dir}' && tar -xzf .bundle.tar.gz && rm -f .bundle.tar.gz "
            f"&& chmod +x run_pi5.sh run_pi5_ros2.sh calibrate_pi5_ros2.sh "
            f"scripts/run_pi5_edge.py scripts/run_pi5_ros2.py scripts/run_pi5_ros2_calibration.py"
        )
        _ssh_exec_paramiko(client, extract_cmd)
        print(f"[DEPLOY] Extracted minimal bundle into {user}@{pi_host}:{resolved_dir}")

        if setup_venv:
            venv_cmd = (
                f"cd '{resolved_dir}' && "
                f"(test -x .venv/bin/python || python3 -m venv .venv) && "
                f".venv/bin/python -m pip install --upgrade pip && "
                f"(.venv/bin/pip install --only-binary=:all: -r requirements-pi5.txt || "
                f".venv/bin/pip install -r requirements-pi5.txt)"
            )
            print("[DEPLOY] Setting up .venv and installing requirements-pi5.txt...")
            _, v_out, v_err = _ssh_exec_paramiko(client, venv_cmd)
            if v_out.strip():
                print(v_out.strip())
            if v_err.strip():
                print(v_err.strip(), file=sys.stderr)

        if run_benchmark:
            bench_cmd = (
                f"cd '{resolved_dir}' && "
                f"LAPTOP_IP='{laptop_ip}' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "
                f".venv/bin/python scripts/run_pi5_edge.py --benchmark 200 --no-udp --threads 4"
            )
            _, b_out, b_err = _ssh_exec_paramiko(client, bench_cmd)
            print(b_out.strip())
            if b_err.strip():
                print(b_err.strip(), file=sys.stderr)

        if check_ble:
            ble_cmd = "groups && (bluetoothctl show || true)"
            _, ble_out, ble_err = _ssh_exec_paramiko(client, ble_cmd, check=False)
            print("[BLE STATUS]\n" + ble_out.strip())
            if ble_err.strip():
                print(ble_err.strip(), file=sys.stderr)
    finally:
        client.close()


def deploy_via_openssh(
    pi_host: str,
    user: str,
    remote_dir: str,
    laptop_ip: str,
    gz_bytes: bytes,
    setup_venv: bool,
    run_benchmark: bool,
    check_ble: bool,
) -> None:
    ssh_exe = shutil.which("ssh")
    if not ssh_exe:
        raise RuntimeError("Neither paramiko nor OpenSSH `ssh` executable is available.")

    remote_script = (
        f"mkdir -p {remote_dir} && cd {remote_dir} && tar -xzf - "
        "&& chmod +x run_pi5.sh run_pi5_ros2.sh calibrate_pi5_ros2.sh "
        "scripts/run_pi5_edge.py scripts/run_pi5_ros2.py scripts/run_pi5_ros2_calibration.py"
    )
    if setup_venv:
        remote_script += (
            " && (test -x .venv/bin/python || python3 -m venv .venv)"
            " && .venv/bin/python -m pip install --upgrade pip"
            " && (.venv/bin/pip install --only-binary=:all: -r requirements-pi5.txt"
            " || .venv/bin/pip install -r requirements-pi5.txt)"
        )
    if run_benchmark:
        remote_script += (
            f" && LAPTOP_IP={laptop_ip} OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "
            ".venv/bin/python scripts/run_pi5_edge.py --benchmark 200 --no-udp --threads 4"
        )
    if check_ble:
        remote_script += " && groups && (bluetoothctl show || true)"

    subprocess.run(
        [ssh_exe, f"{user}@{pi_host}", remote_script],
        input=gz_bytes,
        check=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Package and deploy the minimal WaveFormer INT8 edge runtime to Raspberry Pi 5.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--pi-host", type=str, default="192.168.137.158", help="Raspberry Pi 5 IP or hostname.")
    parser.add_argument("--user", type=str, default="bri_rpi", help="SSH username on Raspberry Pi 5.")
    parser.add_argument(
        "--password",
        type=str,
        default=os.environ.get("BRI_PI_PASSWORD"),
        help="Optional SSH password (used when paramiko is installed).",
    )
    parser.add_argument("--remote-dir", type=str, default="~/bri_edge", help="Target directory on Raspberry Pi 5.")
    parser.add_argument("--laptop-ip", type=str, default="192.168.137.1", help="Laptop hotspot IP for UDP target.")
    parser.add_argument("--setup-venv", action="store_true", default=False, help="Create/update .venv on Pi 5.")
    parser.add_argument("--benchmark", action="store_true", default=False, help="Run benchmark on Pi 5 after deploy.")
    parser.add_argument("--check-ble", action="store_true", default=False, help="Check BlueZ/groups on Pi 5.")
    parser.add_argument("--bundle-only", type=pathlib.Path, default=None, help="Write .tar.gz locally without SSH.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    gz_bytes, raw_bytes, gz_len = build_bundle_tar_gz(PROJECT_ROOT)
    print(
        json.dumps(
            {
                "files": len(get_bundle_file_list(PROJECT_ROOT)),
                "uncompressed_kb": round(raw_bytes / 1024.0, 1),
                "compressed_kb": round(gz_len / 1024.0, 1),
            }
        ),
        flush=True,
    )

    if args.bundle_only is not None:
        out_path = args.bundle_only.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(gz_bytes)
        print(f"Wrote minimal Pi 5 bundle to {out_path}")
        return 0

    try:
        import paramiko  # noqa: F401

        has_paramiko = True
    except ImportError:
        has_paramiko = False

    if has_paramiko:
        deploy_via_paramiko(
            pi_host=args.pi_host,
            user=args.user,
            password=args.password,
            remote_dir=args.remote_dir,
            laptop_ip=args.laptop_ip,
            gz_bytes=gz_bytes,
            setup_venv=args.setup_venv,
            run_benchmark=args.benchmark,
            check_ble=args.check_ble,
        )
    else:
        deploy_via_openssh(
            pi_host=args.pi_host,
            user=args.user,
            remote_dir=args.remote_dir,
            laptop_ip=args.laptop_ip,
            gz_bytes=gz_bytes,
            setup_venv=args.setup_venv,
            run_benchmark=args.benchmark,
            check_ble=args.check_ble,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
