import argparse
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / 'dyq_method/configs/dyq_vla_profile.json'

def environment():
    env = os.environ.copy()
    paths = [ROOT / 'dyq_runtime/python', ROOT, ROOT / 'upstream/openpi/src', ROOT / 'upstream/openpi/packages/openpi-client/src', ROOT / 'upstream/openpi/third_party/libero']
    env.update(PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', LIBERO_CONFIG_PATH=str(ROOT / 'config/libero'), MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
    return env

def configured_command(filename, port, host):
    assets = Path(os.environ.get('DYQ_ASSETS_ROOT', ROOT)).resolve()
    spec = json.loads((ROOT / 'dyq_method/configs' / filename).read_text())
    command = [value.format(code_root=str(ROOT), assets_root=str(assets)) for value in spec['command']]
    command[command.index('--port') + 1] = str(port)
    command[command.index('--host') + 1] = host
    return command

def server_command(port=8125, host='127.0.0.1', *, calibration=False):
    command = configured_command('dyq_vla_runtime.json', port, host)
    if calibration:
        index = command.index('--rotation-projection-bank')
        del command[index:index + 2]
    return command

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8125)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--calibration', action='store_true')
    args = parser.parse_args()
    command = server_command(args.port, args.host, calibration=args.calibration)
    if args.dry_run:
        print(json.dumps({'command': command, 'pythonpath': environment()['PYTHONPATH'], 'controller_profile': str(PROFILE), 'client': str(ROOT / 'runtime/run_dyq_vla.py')}, indent=2))
    else:
        os.execvpe(command[0], command, environment())
