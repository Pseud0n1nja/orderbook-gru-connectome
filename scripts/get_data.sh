#!/usr/bin/env bash
# Streams the official starter pack (~34 GB) straight into ./wnn_connectome_starterpack
# without keeping the archive, so you only need ~35 GB of free disk.
set -euo pipefail
cd "$(dirname "$0")/.."
curl -L --retry 5 https://files.wundernn.io/wnn_connectome_starterpack.tar.gz | tar -xz
ls -la wnn_connectome_starterpack/datasets
