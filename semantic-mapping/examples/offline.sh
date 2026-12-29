#!/bin/sh
# Run from the directory containing pyproject.toml. No network or models required.
set -eu
target=${1:-runs/example}
python3 -m semantic_mapping demo --out "$target"
python3 -m semantic_mapping build --cache "$target/cache" --out "$target/repeated"
python3 -m semantic_mapping verify --map "$target/repeated" --reference "$target/map"
