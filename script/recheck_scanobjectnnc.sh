#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/zhuhaoran/PointGL"
PYTHON_BIN="/home/zhuhaoran/miniconda3/envs/pointgl/bin/python"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

usage() {
  cat <<'EOF'
Usage:
  bash script/recheck_scanobjectnnc.sh baseline-eval
  bash script/recheck_scanobjectnnc.sh baseline-tta-eval
  bash script/recheck_scanobjectnnc.sh baseline-tta-v21-eval
  bash script/recheck_scanobjectnnc.sh baseline-tta-feat-eval
  bash script/recheck_scanobjectnnc.sh cstyle-eval
  bash script/recheck_scanobjectnnc.sh purifier-train
  bash script/recheck_scanobjectnnc.sh purifier-eval
  bash script/recheck_scanobjectnnc.sh purifier-v2-train
  bash script/recheck_scanobjectnnc.sh purifier-v2-eval
  bash script/recheck_scanobjectnnc.sh scale-aug-train
  bash script/recheck_scanobjectnnc.sh scale-aug-eval
  bash script/recheck_scanobjectnnc.sh scale-consistency-train
  bash script/recheck_scanobjectnnc.sh scale-consistency-eval

Notes:
  - baseline-eval and cstyle-eval only re-evaluate existing checkpoints.
  - baseline-tta-eval runs the current default TTA version on baseline.
  - baseline-tta-v21-eval runs the stronger repair+vote test-time v2.1 on baseline.
  - baseline-tta-feat-eval runs the feature-filter TTA variant on baseline.
  - purifier-train and purifier-eval are the structural local purification route.
  - purifier-v2-* are the stage0-only residual purification route with shallow clean/corrupt alignment.
  - scale-aug-train and scale-consistency-train must be rerun because their
    checkpoint selection was affected by the buggy validation protocol.
  - scale-aug-eval and scale-consistency-eval evaluate the latest rerun.
EOF
}

require_run_dir() {
  local pattern="$1"
  local run_dir
  run_dir=$(ls -td ${pattern} 2>/dev/null | head -n 1 || true)
  if [[ -z "${run_dir}" ]]; then
    echo "No run directory found for pattern: ${pattern}" >&2
    exit 1
  fi
  printf '%s\n' "${run_dir}"
}

eval_cfg() {
  local cfg_path="$1"
  local ckpt_path="$2"
  cd "${ROOT}"
  CUDA_VISIBLE_DEVICES=0 "${PYTHON_BIN}" examples/classification/main.py \
    --cfg "${cfg_path}" \
    pretrained_path "${ckpt_path}"
}

train_cfg() {
  local cfg_path="$1"
  cd "${ROOT}"
  CUDA_VISIBLE_DEVICES=0 "${PYTHON_BIN}" examples/classification/main.py \
    --cfg "${cfg_path}" \
    seed 3407
}

action="${1:-}"

case "${action}" in
  baseline-eval)
    eval_cfg \
      cfgs/scanobjectnn/pointgl_valcorruption.yaml \
      /home/zhuhaoran/PointGL/log/scanobjectnn/scanobjectnn-train-pointgl-ngpus1-seed3407-20260414-170617-DPA42LrvoDfmoTGudubTAK/checkpoint/scanobjectnn-train-pointgl-ngpus1-seed3407-20260414-170617-DPA42LrvoDfmoTGudubTAK_ckpt_best.pth
    ;;
  baseline-tta-eval)
    eval_cfg \
      cfgs/scanobjectnn/pointgl_tta_valcorruption.yaml \
      /home/zhuhaoran/PointGL/log/scanobjectnn/scanobjectnn-train-pointgl-ngpus1-seed3407-20260414-170617-DPA42LrvoDfmoTGudubTAK/checkpoint/scanobjectnn-train-pointgl-ngpus1-seed3407-20260414-170617-DPA42LrvoDfmoTGudubTAK_ckpt_best.pth
    ;;
  baseline-tta-v21-eval)
    eval_cfg \
      cfgs/scanobjectnn/pointgl_tta_v21_valcorruption.yaml \
      /home/zhuhaoran/PointGL/log/scanobjectnn/scanobjectnn-train-pointgl-ngpus1-seed3407-20260414-170617-DPA42LrvoDfmoTGudubTAK/checkpoint/scanobjectnn-train-pointgl-ngpus1-seed3407-20260414-170617-DPA42LrvoDfmoTGudubTAK_ckpt_best.pth
    ;;
  baseline-tta-feat-eval)
    eval_cfg \
      cfgs/scanobjectnn/pointgl_tta_feat_valcorruption.yaml \
      /home/zhuhaoran/PointGL/log/scanobjectnn/scanobjectnn-train-pointgl-ngpus1-seed3407-20260414-170617-DPA42LrvoDfmoTGudubTAK/checkpoint/scanobjectnn-train-pointgl-ngpus1-seed3407-20260414-170617-DPA42LrvoDfmoTGudubTAK_ckpt_best.pth
    ;;
  cstyle-eval)
    eval_cfg \
      cfgs/scanobjectnn/pointgl_cstyle_aug_valcorruption.yaml \
      /home/zhuhaoran/PointGL/log/scanobjectnn/scanobjectnn-train-pointgl_cstyle_aug-ngpus1-seed3407-20260418-104155-FBLkCjZNqV7ETdd7iVaYu7/checkpoint/scanobjectnn-train-pointgl_cstyle_aug-ngpus1-seed3407-20260418-104155-FBLkCjZNqV7ETdd7iVaYu7_ckpt_best.pth
    ;;
  purifier-train)
    train_cfg cfgs/scanobjectnn/pointgl_purifier.yaml
    ;;
  purifier-eval)
    run_dir=$(require_run_dir "/home/zhuhaoran/PointGL/log/scanobjectnn/scanobjectnn-train-pointgl_purifier-ngpus1-seed3407-*")
    ckpt_path=$(ls "${run_dir}"/checkpoint/*_ckpt_best.pth | head -n 1)
    eval_cfg cfgs/scanobjectnn/pointgl_purifier_valcorruption.yaml "${ckpt_path}"
    ;;
  purifier-v2-train)
    train_cfg cfgs/scanobjectnn/pointgl_purifier_v2.yaml
    ;;
  purifier-v2-eval)
    run_dir=$(require_run_dir "/home/zhuhaoran/PointGL/log/scanobjectnn/scanobjectnn-train-pointgl_purifier_v2-ngpus1-seed3407-*")
    ckpt_path=$(ls "${run_dir}"/checkpoint/*_ckpt_best.pth | head -n 1)
    eval_cfg cfgs/scanobjectnn/pointgl_purifier_v2_valcorruption.yaml "${ckpt_path}"
    ;;
  scale-aug-train)
    train_cfg cfgs/scanobjectnn/pointgl_scale_add_aug.yaml
    ;;
  scale-aug-eval)
    run_dir=$(require_run_dir "/home/zhuhaoran/PointGL/log/scanobjectnn/scanobjectnn-train-pointgl_scale_add_aug-ngpus1-seed3407-*")
    ckpt_path=$(ls "${run_dir}"/checkpoint/*_ckpt_best.pth | head -n 1)
    eval_cfg cfgs/scanobjectnn/pointgl_scale_add_aug_valcorruption.yaml "${ckpt_path}"
    ;;
  scale-consistency-train)
    train_cfg cfgs/scanobjectnn/pointgl_scale_add_consistency.yaml
    ;;
  scale-consistency-eval)
    run_dir=$(require_run_dir "/home/zhuhaoran/PointGL/log/scanobjectnn/scanobjectnn-train-pointgl_scale_add_consistency-ngpus1-seed3407-*")
    ckpt_path=$(ls "${run_dir}"/checkpoint/*_ckpt_best.pth | head -n 1)
    eval_cfg cfgs/scanobjectnn/pointgl_scale_add_consistency_valcorruption.yaml "${ckpt_path}"
    ;;
  *)
    usage
    exit 1
    ;;
esac