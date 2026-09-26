import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = '/home/dataset-assist-0/DyQ'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets-root', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    assets = args.assets_root.resolve()
    links = [(assets / name, ROOT / name) for name in ('envs', 'models', 'runs', 'toolchains')]
    libero = Path('upstream/openpi/third_party/libero/libero/libero')
    links += [(assets / libero / name, ROOT / libero / name) for name in ('assets', 'init_files')]
    for source, destination in links:
        if not source.is_dir():
            raise FileNotFoundError(source)
        if destination.exists() and destination.resolve() != source.resolve():
            raise FileExistsError(destination)
    updates = {}
    for filename in ('dyq_vla_runtime.json', 'bf16_reference_runtime.json'):
        path = ROOT / 'dyq_method/configs' / filename
        spec = json.loads(path.read_text())
        spec['command'] = [str(assets) + arg[len(OLD):] if arg.startswith(OLD + '/') else arg for arg in spec['command']]
        spec['command'][1] = str(ROOT / 'runtime/serve_libero_runtime.py')
        if 'controller_profile' in spec:
            spec['controller_profile'] = str(ROOT / 'dyq_method/configs/dyq_vla_profile.json')
        updates[path] = json.dumps(spec, indent=2) + '\n'
    for relative in ('runtime/common.env', 'runtime/setup_envs.sh', 'runtime/download_pi05_libero.sh', 'config/libero/config.yaml', 'analysis1/constants.py'):
        path = ROOT / relative
        updates[path] = path.read_text().replace(OLD, str(ROOT))
    path = ROOT / 'dyq_method/calibrate.py'
    tree = ast.parse(path.read_text())
    replacements = {
        'INPUTS': assets.parent / 'experiment/work/dyq_same_input_bf16_reference_20260910_v2',
        'REFERENCE': assets.parent / 'DyQ_VLA_baseline_audit_20260926/full_m968_actions.npz',
    }
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in replacements:
            node.value = ast.Call(func=ast.Name(id='Path', ctx=ast.Load()), args=[ast.Constant(str(replacements[node.targets[0].id]))], keywords=[])
    updates[path] = ast.unparse(ast.fix_missing_locations(tree)) + '\n'
    if not args.dry_run:
        for source, destination in links:
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.symlink_to(source, target_is_directory=True)
        for path, content in updates.items():
            path.write_text(content)
    print(json.dumps({'root': str(ROOT), 'assets_root': str(assets), 'dry_run': args.dry_run}))


if __name__ == '__main__':
    main()
