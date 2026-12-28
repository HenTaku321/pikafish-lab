#!/usr/bin/env bash
set -euo pipefail
[[ $GITHUB_ACTIONS == true && $RUNNER_ENVIRONMENT == github-hosted ]]
command=("$GITHUB_WORKSPACE/driver/cloud/runner.py" "$1")
case "$1" in
  preflight|batch1|batch2) root="$GITHUB_WORKSPACE/frozen";;
  paired) root="$GITHUB_WORKSPACE/driver";;
  tension-v4)
    root="$GITHUB_WORKSPACE/driver"
    command=(-m cloud.tension_v4 play "$2");;
  mid-v3)
    root="$GITHUB_WORKSPACE/driver"
    command=(-m cloud.mid_v3 play "$2");;
  paired-v2)
    root="$GITHUB_WORKSPACE/driver"
    command=(-m cloud.paired_v2 play "$2");;
  *) exit 2;;
esac
sudo systemd-run --wait --pipe --collect --unit=pikafish-lab --uid="$(id -u)" --gid="$(id -g)" \
  --working-directory="$root" -p CPUQuota=100% -p MemoryHigh=1G -p MemoryMax=1536M \
  -p MemorySwapMax=0 -p Nice=15 -p IOSchedulingClass=idle -p UMask=0077 -p LimitCORE=0 \
  -p OOMPolicy=kill -p PrivateNetwork=yes -E GITHUB_ACTIONS=true -E "GITHUB_SHA=$GITHUB_SHA" \
  -E "LAB_STATE=$LAB_STATE" -E "HOME=$HOME" -E "PATH=$RUNNER_TEMP/input/dart-sdk/bin:/usr/bin:/bin" \
  -E OPENBLAS_NUM_THREADS=1 -E MKL_NUM_THREADS=1 -E OMP_NUM_THREADS=1 -E NUMEXPR_NUM_THREADS=1 \
  /usr/bin/python3 -Bu "${command[@]}"
