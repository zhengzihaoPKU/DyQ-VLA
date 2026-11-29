"""Serve DyQ-VLA with the validated numerical configuration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.configuration import ROOT, add_server_arguments, environment, load_configuration, server_command, validate_inputs


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_server_arguments(parser)
    args = parser.parse_args(argv)
    command = server_command(args)
    manifest = {"method": "DyQ-VLA", "configuration": load_configuration(), "command": command}
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    manifest["artifact_verification"] = validate_inputs(args)
    print(json.dumps(manifest, sort_keys=True), flush=True)
    os.chdir(ROOT)
    os.execve(command[0], command, environment())


if __name__ == "__main__":
    main()
