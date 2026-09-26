import argparse
import json
import os
from pathlib import Path
from serve_dyq_vla import environment
ROOT = Path(__file__).resolve().parents[1]

def server_command(port=8127, host='127.0.0.1'):
    spec = json.loads((ROOT / 'dyq_method/configs/bf16_reference_runtime.json').read_text())
    command = spec['command']
    command[command.index('--port') + 1] = str(port)
    command[command.index('--host') + 1] = host
    return command
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8127)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    command = server_command(args.port, args.host)
    if args.dry_run:
        print(json.dumps({'baseline': 'W16A16 full-prefix reference', 'expected_prefix_rows': 968, 'command': command, 'pythonpath': environment()['PYTHONPATH']}, indent=2))
    else:
        os.execvpe(command[0], command, environment())
