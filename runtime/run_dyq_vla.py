"""Run DyQ-VLA or a fixed-precision control in LIBERO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.configuration import (
    ROOT, SUITES, absolute_path, add_server_arguments, client_command,
    environment, interpreter_path, load_configuration, server_command, validate_inputs,
)


def wait_for_server(process, host: str, port: int, timeout: float = 300.0) -> None:
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1" if host == "0.0.0.0" else "::1"
    address = f"[{host}]" if ":" in host else host
    url = f"http://{address}:{port}/healthz"
    # The local readiness request must not be routed through an HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"DyQ-VLA server exited during startup ({process.returncode}); see server.log")
        try:
            with opener.open(url, timeout=1) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(0.5)
    raise TimeoutError(f"DyQ-VLA server did not become ready within {timeout:g} seconds")


def stop_server(process) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_server_arguments(parser)
    parser.add_argument("--server-python", type=interpreter_path, default=Path(sys.executable))
    parser.add_argument("--client-python", type=interpreter_path, required=True)
    parser.add_argument("--output-root", type=absolute_path, required=True)
    parser.add_argument("--mode", choices=("dynamic", "low", "high"), default="dynamic")
    parser.add_argument("--suite", choices=SUITES, default="libero_10")
    parser.add_argument("--task-ids", default="all")
    parser.add_argument("--init-indices", default="0")
    args = parser.parse_args(argv)
    server = server_command(args, args.server_python)
    client = client_command(args)
    manifest = {
        "method": "DyQ-VLA", "mode": args.mode, "configuration": load_configuration(),
        "server_command": server, "client_command": client,
    }
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    for executable in (args.server_python, args.client_python):
        if not executable.is_file():
            raise FileNotFoundError(executable)
    if args.output_root.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_root}")
    manifest["artifact_verification"] = validate_inputs(args)
    args.output_root.mkdir(parents=True)
    (args.output_root / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (args.output_root / "server.log").open("x") as log:
        log.write(json.dumps({"artifact_verification": manifest["artifact_verification"]}, sort_keys=True) + "\n")
        log.flush()
        process = subprocess.Popen(server, cwd=ROOT, env=environment(), stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_for_server(process, args.host, args.port)
            subprocess.run(client, cwd=ROOT, env=environment(), check=True)
        finally:
            stop_server(process)


if __name__ == "__main__":
    main()
