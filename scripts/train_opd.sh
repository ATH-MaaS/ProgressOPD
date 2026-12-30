#!/bin/bash
set -euo pipefail

exec bash "$(dirname "${BASH_SOURCE[0]}")/_train.sh" reverse_kl_topk "$@"
