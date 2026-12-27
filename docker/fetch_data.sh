#!/usr/bin/env bash
# Download the authors' chair model and ScanNet mini subset (README, Google Drive).
# Usage: docker/fetch_data.sh <data dir>   (needs `pip install gdown` and unzip; 0.17 GB, 4 GB unpacked)
# ScanNet, Scan2CAD and ShapeNet have their own terms of use: please read them before using the subset.
set -euo pipefail
data="${1:?usage: fetch_data.sh <data dir>}"
w="$data/weights/chairs_64"
mkdir -p "$w/LatentCodes" "$w/ModelParameters" "$data/dataset"
gdown 1jtCbjIAq83b-0cbNs6qq4rwOH-f88KRf -O "$w/LatentCodes/latest.pth"
gdown 1h3jY1wJzJQj0EIAcwl0mZM6nwGpk5gUc -O "$w/ModelParameters/latest.pth"
gdown 1q0csC2UK328ZXrt2ZZoeyctFrmUba3E_ -O "$w/LatentCodes/2000.pth"
gdown 1LIf8vuJEXoLhfD7zFZpdQQWjuAgHKu5y -O "$w/ModelParameters/2000.pth"
gdown 1_YhHFzGi4a7H1Y11x1a6yyggc__aS8TZ -O "$w/specs.json"
gdown 1FZYm5vcaA31ru2937wGgh4iXVjxWnBvX -O "$data/scannet_mini.zip"
unzip -q -n "$data/scannet_mini.zip" -d "$data/dataset"
chmod -R a+rX "$data/weights" "$data/dataset"   # gdown saves with mode 600
