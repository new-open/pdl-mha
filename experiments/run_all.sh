#!/usr/bin/env bash
# Reproduce every number on the site. CPU only; ~10-20 min on a laptop.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-../.venv/bin/python} -u"
$PY extract_attention.py
$PY prune_heads.py
$PY validate.py
