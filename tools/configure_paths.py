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
    for relative in ('runtime/common.env', 'runtime/setup_envs.sh', 'runtime/download_pi05_libero.sh', 'config/libero/config.yaml', 'analysis1/constants.py'):
        path = ROOT / relative
        updates[path] = path.read_text().replace(OLD, str(ROOT))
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
