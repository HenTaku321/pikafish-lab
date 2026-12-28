#!/usr/bin/env bash
# Hosted runner only. No account data or full corpus, no builds and no modifying the client.
set -euo pipefail
[[ $GITHUB_ACTIONS == true && $RUNNER_ENVIRONMENT == github-hosted ]]
[[ $(git rev-parse HEAD) == "$GITHUB_SHA" && -z $(git status --porcelain) ]]
grep -qw avx2 /proc/cpuinfo
base=34a81505a04cb4eaa33ebe0bf272b349bce67859
prev=d6d95d5d16afc89707e252ec6a2db952602f5d35
if [[ ${1:-} != mid-v3 ]]; then
  git worktree add --quiet --detach ../frozen "$base"
fi
mkdir "$LAB_STATE" "$RUNNER_TEMP/input"
fetch() {
  local run=$1 sha=$2 dest="$LAB_STATE/builds/$2"
  [[ $(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$run" --jq '[.head_sha,.head_branch,.conclusion,.event,.path] | join(" ")') == "$sha main success workflow_dispatch .github/workflows/linux.yml" ]]
  gh run download "$run" --name "pikafish-lab-linux-avx2-$sha" --dir "$dest"
  (cd "$dest"; test "$(cat HEAD)" = "$sha"; sha256sum --strict --check --quiet SHA256SUMS)
  chmod 700 "$dest/pikafish-lab"
  echo "$run" > "$dest/RUN"
}
fetch 52186574152 "$base"
if [[ ${1:-} != mid-v3 ]]; then fetch 52155231904 "$prev"; fi
gh release download lab-inputs-v1 --pattern inputs-v1.tar.gz --dir "$RUNNER_TEMP/input"
url=$(awk '/https:.*pikafish.nnue$/ {print $1;exit}' .github/workflows/linux.yml)
cd "$RUNNER_TEMP/input"
echo '16700812e3f19879863db5ceb2e0e2853edc6eba971fce49785865d98dcd4e28  inputs-v1.tar.gz' | sha256sum -c -
if [[ ${1:-} == mid-v3 ]]; then
  # No old screening starts, reference results or expanded weights.
  tar --no-same-owner -xzf inputs-v1.tar.gz --wildcards 'mobile/*' 'seed/prefixes.json' \
    'models/dcb4e4ce680472b596659d35ab60125cc2eff2372352a0dd37cb0d5dce4b263a/*' 'libmultistockfish_pikafish.so'
else
  tar --no-same-owner -xzf inputs-v1.tar.gz
fi
mv mobile "$GITHUB_WORKSPACE/"
touch "$GITHUB_WORKSPACE/mobile/output/xiangqi-rank166-rapid-wins-100-2026-09-26/batch.lock"
mv models seed "$LAB_STATE/"
get() { curl -fsSL --retry 3 --max-time 240 --proto '=https' -o "$2" "$1"; }
get "$url" pikafish.nnue
echo '10b84dd80bb4e324aa389cab327feeb7b4c44578e35a86105d4fcd5f840c3ac7  pikafish.nnue' | sha256sum -c -
sudo install -Dm644 pikafish.nnue /usr/lib/lichess-zh/data/flutter_assets/assets/pikafish/pikafish.nnue
sudo install -Dm644 libmultistockfish_pikafish.so /usr/lib/lichess-zh/lib/libmultistockfish_pikafish.so
get https://storage.googleapis.com/flutter_infra_release/flutter/95122026668d749d712dbdb069255e7385e5029f/dart-sdk-linux-x64.zip dart.zip
unzip -q dart.zip
cd dart-sdk/bin
sha256sum -c - <<'EOF'
06c0cbf4deb96028966045fe165c9c260f1c44b43217bae89e8c5c7aabd06a6d  dart
c61d87228c68da3d6d485ce2a37482d4aa1ead6e7b920a1eae338c71e96509ad  dartvm
1677203778cf5b371c9704386f9cf7f61e56e4216c8b35124debe9fb4a2b56e3  snapshots/kernel-service.dart.snapshot
ad5617fe1dbb4de3d185dd6e77a6d42c066817dbbe319452f7f075de82d420d7  snapshots/dartdev_aot.dart.snapshot
993b93e17ab75755e9d750dd317382537bec3e990bc68221132ad9178ee2bd35  dartaotruntime
EOF
