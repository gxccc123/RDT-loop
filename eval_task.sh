#!/usr/bin/env bash
set -euo pipefail

# ===== 参数 =====
CKPT_DIR="${1:-/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/fresh_restart/20260508_213221/baseline/checkpoint-14000}"
CKPT_ID="${2:-14000}"
EPISODES="${3:-50}"
SEED="${4:-0}"
RUN_NAME="${5:-baseline_5tasks_ep${EPISODES}_seed${SEED}_$(date +%Y%m%d_%H%M%S)}"
VIDEO_FLAG="${6:-True}"   # True / False

GPUS=(0 1 2 3)
TASKS=(
  "adjust_bottle"
  "scan_object"
  "stack_blocks_three"
  "stack_bowls_two"
  "put_bottles_dustbin"
)
TASK_CONFIGS=("demo_clean" "demo_randomized")

ROOT="/data/xicheng/RoboTwin"
OUT_DIR="/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/eval_full_${RUN_NAME}"
mkdir -p "${OUT_DIR}/logs"

CSV="${OUT_DIR}/summary.csv"
MD="${OUT_DIR}/summary.md"

echo "task,task_config,gpu,episodes,seed,exit_code,success_line,result_file,video_dir,video_count,log_file" > "${CSV}"

run_one () {
  local task="$1"
  local cfg="$2"
  local gpu="$3"

  local tag="${task}__${cfg}"
  local log="${OUT_DIR}/logs/${tag}.log"

  echo "[RUN] ${tag} on GPU ${gpu}"
  set +e
  CUDA_VISIBLE_DEVICES="${gpu}" python "${ROOT}/script/eval_policy.py" \
    --config "${ROOT}/policy/RDT/deploy_policy.yml" \
    --overrides \
    --task_name "${task}" \
    --task_config "${cfg}" \
    --ckpt_setting "${CKPT_DIR}" \
    --checkpoint_id "${CKPT_ID}" \
    --seed "${SEED}" \
    --policy_name RDT \
    --eval_episode_num "${EPISODES}" \
    --eval_video_log "${VIDEO_FLAG}" \
    > "${log}" 2>&1
  local ec=$?
  set -e

  local success_line
  success_line="$(grep -E 'Success rate:' "${log}" | tail -n 1 | sed 's/,/;/g')"
  [[ -z "${success_line}" ]] && success_line="N/A"

  local result_file
  result_file="$(grep -E 'Data has been saved to' "${log}" | tail -n 1 | sed 's/.*Data has been saved to //')"
  [[ -z "${result_file}" ]] && result_file="N/A"

  local video_dir="N/A"
  local video_count="0"
  if [[ "${result_file}" != "N/A" ]]; then
    video_dir="$(dirname "${result_file}")"
    if [[ -d "${video_dir}" ]]; then
      video_count="$(find "${video_dir}" -maxdepth 1 -type f -name 'episode*.mp4' | wc -l | tr -d ' ')"
    fi
  fi

  echo "${task},${cfg},${gpu},${EPISODES},${SEED},${ec},\"${success_line}\",\"${result_file}\",\"${video_dir}\",${video_count},\"${log}\"" >> "${CSV}"
  echo "[DONE] ${tag} exit=${ec} videos=${video_count}"
}

# ===== 主流程：每个 task_config 分两波（4并行 + 1补跑） =====
for cfg in "${TASK_CONFIGS[@]}"; do
  echo "================ ${cfg} ================"

  pids=()
  for i in 0 1 2 3; do
    run_one "${TASKS[$i]}" "${cfg}" "${GPUS[$i]}" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done

  run_one "${TASKS[4]}" "${cfg}" "${GPUS[0]}"
done

# ===== 生成 markdown 汇总 =====
{
  echo "# Eval Summary"
  echo
  echo "- CKPT_DIR: \`${CKPT_DIR}\`"
  echo "- CKPT_ID: \`${CKPT_ID}\`"
  echo "- EPISODES: \`${EPISODES}\`"
  echo "- SEED: \`${SEED}\`"
  echo "- VIDEO_FLAG: \`${VIDEO_FLAG}\`"
  echo "- OUT_DIR: \`${OUT_DIR}\`"
  echo
  echo "## Result Table"
  echo
  echo "| task | task_config | gpu | exit_code | success_line | video_count | result_file |"
  echo "|---|---|---:|---:|---|---:|---|"
  awk -F, 'NR>1{
    gsub(/^"/,"",$7); gsub(/"$/,"",$7);
    gsub(/^"/,"",$8); gsub(/"$/,"",$8);
    gsub(/^"/,"",$9); gsub(/"$/,"",$9);
    printf("| %s | %s | %s | %s | %s | %s | %s |\n",$1,$2,$3,$6,$7,$10,$8)
  }' "${CSV}"
  echo
  echo "## Log Files"
  find "${OUT_DIR}/logs" -type f | sort | sed 's#^#- #'
} > "${MD}"

echo
echo "[ALL DONE]"
echo "OUT_DIR   : ${OUT_DIR}"
echo "SUMMARY   : ${CSV}"
echo "REPORT MD : ${MD}"
