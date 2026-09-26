import hashlib
import json
from pathlib import Path


def runtime_identity(options):
    root = Path(__file__).resolve().parents[1]
    ignored = {'host', 'port', 'unix_socket', 'capture_reference', 'capture_warmup', 'profile_dir', 'rotation_projection_bank', 'max_start_temperature_c'}
    effective = {key: str(value.resolve()) if isinstance(value, Path) else value for key, value in vars(options).items() if key not in ignored}
    digest = hashlib.sha256(json.dumps(effective, sort_keys=True).encode())
    for directory in ('runtime', 'dyq_method', 'dyq_runtime/python/dyq_runtime', 'dyq_runtime/csrc'):
        for path in sorted((root / directory).rglob('*')):
            if path.is_file() and not path.is_symlink() and path.suffix in {'.py', '.cu', '.cpp', '.h', '.cuh'}:
                digest.update(str(path.relative_to(root)).encode())
                digest.update(path.read_bytes())
    if options.archive is not None:
        for name in ('runtime_manifest.json', 'archive.json', 'manifest.json'):
            path = Path(options.archive) / name
            if path.is_file():
                digest.update(path.read_bytes())
    return digest.hexdigest()
