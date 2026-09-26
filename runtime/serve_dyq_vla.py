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
    env.update(PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', LIBERO_CONFIG_PATH=str(ROOT / 'config/libero'), MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', CUDA_VISIBLE_DEVICES='0')
    return env

def server_command(port=8125, host='127.0.0.1'):
    spec = json.loads((ROOT / 'dyq_method/configs/dyq_vla_runtime.json').read_text())
    cmd = spec['command']
    cmd[cmd.index('--port') + 1] = str(port)
    cmd[cmd.index('--host') + 1] = host
    return cmd
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8125)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    command = server_command(args.port, args.host)
    if args.dry_run:
        sys.path.insert(0, str(ROOT))
        from dyq_method.dyq_vla import load_dyq_vla_config
        cfg = load_dyq_vla_config(PROFILE)
        assert cfg.method_contract == 'dyq_vla'
        print(json.dumps(dict(command=command, pythonpath=environment()['PYTHONPATH'], controller_profile=str(PROFILE), client_options=['--selector', 'dyq_vla', '--dyq-profile', str(PROFILE)]), indent=2))
    else:
        os.execvpe(command[0], command, environment())
