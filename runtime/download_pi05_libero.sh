#!/usr/bin/env bash
set -euo pipefail

source /home/dataset-assist-0/DyQ/runtime/common.env

checkpoint_root="$OPENPI_DATA_HOME/openpi-assets/checkpoints"
partial_dir="$checkpoint_root/pi05_libero.partial"
final_dir="$checkpoint_root/pi05_libero"
manifest="$TMPDIR/pi05_libero_manifest.tsv"
api_url='https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints%2Fpi05_libero%2F&fields=items(name,size),nextPageToken'

mkdir -p "$checkpoint_root" "$TMPDIR"

curl -fsSL "$api_url" | python3 -c '
import json
import sys

data = json.load(sys.stdin)
if data.get("nextPageToken"):
    raise SystemExit("unexpected paginated checkpoint manifest")
for item in sorted(data.get("items", []), key=lambda value: value["name"]):
    print(item["name"], item["size"], sep="\t")
' > "$manifest"

if [[ -d "$final_dir" ]]; then
  while IFS=$'\t' read -r object_name expected_size; do
    relative_path="${object_name#checkpoints/pi05_libero/}"
    actual_size=$(stat -c %s "$final_dir/$relative_path")
    [[ "$actual_size" == "$expected_size" ]]
  done < "$manifest"
  echo "CHECKPOINT_ALREADY_VERIFIED objects=$(wc -l < "$manifest") path=$final_dir"
  exit 0
fi

mkdir -p "$partial_dir"

download_one() {
  object_name="$1"
  expected_size="$2"
  relative_path="${object_name#checkpoints/pi05_libero/}"
  target="$partial_dir/$relative_path"
  url="https://storage.googleapis.com/openpi-assets/$object_name"

  mkdir -p "$(dirname "$target")"
  if [[ -f "$target" ]] && [[ "$(stat -c %s "$target")" == "$expected_size" ]]; then
    echo "verified existing: $relative_path"
    return 0
  fi

  curl -fsSL --retry 10 --retry-all-errors --continue-at - --output "$target" "$url"
  actual_size=$(stat -c %s "$target")
  if [[ "$actual_size" != "$expected_size" ]]; then
    echo "size mismatch: $relative_path expected=$expected_size actual=$actual_size" >&2
    return 1
  fi
  echo "downloaded and verified: $relative_path"
}

export partial_dir
export -f download_one

while IFS=$'\t' read -r object_name expected_size; do
  printf '%s\0%s\0' "$object_name" "$expected_size"
done < "$manifest" | xargs -0 -n 2 -P 6 bash -c 'download_one "$1" "$2"' _

while IFS=$'\t' read -r object_name expected_size; do
  relative_path="${object_name#checkpoints/pi05_libero/}"
  actual_size=$(stat -c %s "$partial_dir/$relative_path")
  [[ "$actual_size" == "$expected_size" ]]
done < "$manifest"

mv "$partial_dir" "$final_dir"

total_bytes=$(python3 -c 'import sys; print(sum(int(line.rstrip().split("\t")[1]) for line in sys.stdin if line.strip()))' < "$manifest")
echo "CHECKPOINT_DOWNLOAD_OK objects=$(wc -l < "$manifest") bytes=$total_bytes path=$final_dir"
