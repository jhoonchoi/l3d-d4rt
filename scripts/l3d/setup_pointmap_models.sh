#!/usr/bin/env bash
# Fetch the per-frame point-map ("3D") models for l3d/pointmap_engine.py: code pinned to a commit, weights from
# Hugging Face (MoGe-2 1.3 GB, Pi3 3.8 GB, VGGT 5.0 GB; VGGT-1B is CC BY-NC 4.0).
#   bash scripts/l3d/setup_pointmap_models.sh             # code + weights
#   SKIP_CKPT=1 bash scripts/l3d/setup_pointmap_models.sh # code only (CPU tests)
# The repos pin conflicting numpy/torch versions, so they are imported from third_party/ via sys.path, not
# pip-installed. MoGe-2 needs utils3d_moge (installed below).
set -euo pipefail
cd "$(dirname "$0")/../.."

clone() {  # dir url commit
  if [ ! -d "third_party/$1/.git" ]; then git clone --quiet "$2" "third_party/$1"; fi
  git -C "third_party/$1" fetch --quiet origin
  git -C "third_party/$1" checkout --quiet "$3"
  echo "$1 code at $(git -C "third_party/$1" rev-parse --short HEAD)"
}
mkdir -p third_party
clone moge https://github.com/microsoft/MoGe 74fbce0
clone pi3 https://github.com/yyfz/Pi3 a65e87e
clone vggt https://github.com/facebookresearch/vggt a288dd0
python -m pip install --quiet "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37" einops safetensors

if [ "${SKIP_CKPT:-0}" != "1" ]; then
  python - <<'PY'
from huggingface_hub import snapshot_download
for repo, pattern in [("Ruicheng/moge-2-vitl", "model.pt"), ("yyfz233/Pi3", "*"), ("facebook/VGGT-1B", "model.safetensors")]:
    print(snapshot_download(repo_id=repo, allow_patterns=[pattern, "*.json"]))
PY
fi
