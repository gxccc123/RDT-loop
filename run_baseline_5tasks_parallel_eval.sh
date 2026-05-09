#!/usr/bin/env bash
set -euo pipefail

# ====== 可改参数 ======
CKPT_DIR="${1:-/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/fresh_restart/20260508_213221/baseline/checkpoint-14000}"
CKPT_ID="${2:-14000}"
EPISODES="${3:-50}"
SEED="${4:-0}"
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
TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/eval_baseline_5tasks_${TS}"
mkdir -p "${OUT_DIR}/logs"

CSV="${OUT_DIR}/summary.csv"
MD="${OUT_DIR}/summary.md"

echo "task,task_config,gpu,episodes,seed,exit_code,success_line,result_file,log_file" > "${CSV}"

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
    > "${log}" 2>&1
  local ec=$?
  set -e

  local success_line
  success_line="$(grep -E 'Success rate:' "${log}" | tail -n 1 | sed 's/,/;/g')"
  [[ -z "${success_line}" ]] && success_line="N/A"

  local result_file
  result_file="$(grep -E 'Data has been saved to' "${log}" | tail -n 1 | sed 's/.*Data has been saved to //')"
  [[ -z "${result_file}" ]] && result_file="N/A"

  echo "${task},${cfg},${gpu},${EPISODES},${SEED},${ec},\"${success_line}\",\"${result_file}\",\"${log}\"" >> "${CSV}"
  echo "[DONE] ${tag} exit=${ec}"
}

# ====== 主流程：每个 task_config 分两波（4并行 + 1补跑）======
for cfg in "${TASK_CONFIGS[@]}"; do
  echo "================ ${cfg} ================"

  # wave1: 4并行
  pids=()
  for i in 0 1 2 3; do
    task="${TASKS[$i]}"
    gpu="${GPUS[$i]}"
    run_one "${task}" "${cfg}" "${gpu}" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done

  # wave2: 第5个任务
  run_one "${TASKS[4]}" "${cfg}" "${GPUS[0]}"
done

# ====== 生成 markdown 汇总 ======
{
  echo "# Baseline 5-Task Eval Summary"
  echo
  echo "- CKPT_DIR: \`${CKPT_DIR}\`"
  echo "- CKPT_ID: \`${CKPT_ID}\`"
  echo "- EPISODES: \`${EPISODES}\`"
  echo "- SEED: \`${SEED}\`"
  echo "- OUT_DIR: \`${OUT_DIR}\`"
  echo
  echo "## Results"
  echo
  echo "| task | task_config | gpu | episodes | seed | exit_code | success_line | result_file |"
  echo "|---|---|---:|---:|---:|---:|---|---|"
  awk -F, 'NR>1{
    # 粗糙转义处理
    gsub(/^"/,"",$7); gsub(/"$/,"",$7);
    gsub(/^"/,"",$8); gsub(/"$/,"",$8);
    printf("| %s | %s | %s | %s | %s | %s | %s | %s |\n",$1,$2,$3,$4,$5,$6,$7,$8)
  }' "${CSV}"
  echo
  echo "## Log Files"
  echo
  find "${OUT_DIR}/logs" -type f | sort | sed 's#^#- #'
} > "${MD}"

echo
echo "[ALL DONE]"
echo "CSV: ${CSV}"
echo "MD : ${MD}"
echo "LOG: ${OUT_DIR}/logs"
