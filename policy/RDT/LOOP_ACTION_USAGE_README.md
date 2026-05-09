# LOOP Action RDT + RoboTwin Usage README

Updated: 2026-05-08 16:05:00 CST  
Recommended mainline: **RDT-170M + loop=2 + selected clean+random tasks (adjust_bottle + scan_object)**

This document is an engineering runbook for reproduction, continued training, and eval.
It is based on current code and scripts under `/data/xicheng/RoboTwin/policy/RDT`.

---

## 1) Project Status

Current confirmed status:
- RDT-170M DiT middle-block loop is integrated in RoboTwin policy/RDT codepath.
- Training pipeline has run successfully for:
  - baseline (loop disabled)
  - loop=1
  - loop=2
  - loop=4
- Selected mixed-task training (`adjust_bottle + scan_object`, clean+random merged) has completed.
- Completed runs:
  - baseline: 1000 steps (GPU1)
  - loop=2: 1000 steps (GPU2)
  - loop=4: 1000 steps (GPU3)
  - loop=1: 500 steps (GPU4)
- All above runs: no NaN, no OOM, checkpoint saving works.
- Current best tradeoff: **loop=2** (clear refinement signal, moderate latency overhead).
- Eval blocker: `ModuleNotFoundError: sapien`.
- Important incident found: `loop2` run directory once mixed loop and baseline checkpoints due to reused `checkpoint_path`.  
  Current rule: **one run one unique checkpoint directory** (must not reuse across baseline/loop variants).

Related experiment docs:
- `/data/xicheng/RoboTwin/policy/RDT/LOOP_ACTION_SELECTED_TASK_EXPERIMENT_LOG.md`
- `/data/xicheng/RoboTwin/policy/RDT/LOOP_ACTION_SELECTED_TASK_EXPERIMENT_REPORT.md`
- `/data/xicheng/RoboTwin/policy/RDT/LOOP_ACTION_SELECTED_TASK_NEXT_STEPS.md`

---

## 2) Directory Layout

Core code:
- `/data/xicheng/RoboTwin/policy/RDT`

Data and assets:
- Processed RDT HDF5: `/data/xicheng/RoboTwin/policy/RDT/processed_data`
- Training data roots (symlink-based): `/data/xicheng/RoboTwin/policy/RDT/training_data`
- Model configs: `/data/xicheng/RoboTwin/policy/RDT/model_config`
- Base configs: `/data/xicheng/RoboTwin/policy/RDT/configs`

Pretrained models:
- 170M: `/data/xicheng/rdt_assets/models/rdt-170m`
- 1B: `/data/xicheng/rdt_assets/models/rdt-1b`

Encoders:
- `/data/xicheng/rdt_assets/encoders/t5-v1_1-xxl`
- `/data/xicheng/rdt_assets/encoders/siglip-so400m-patch14-384`

Experiment logs/checkpoints root:
- `/data/xicheng/rdt_assets/logs/robotwin_rdt_loop`

---

## 3) Data Processing

### 3.1 Raw -> processed_data workflow

Main scripts:
- `process_data_rdt.sh`
- `batch_process_robotwin_rdt_data.sh`
- `run_all_rdt_data_process.sh`

`process_data_rdt.sh` usage:
```bash
bash process_data_rdt.sh ${task_name} ${task_config} ${expert_data_num} ${gpu_id}
```
Parameters:
- `task_name`: RoboTwin task, e.g. `adjust_bottle`
- `task_config`: RoboTwin config folder, e.g. `aloha-agilex_clean_50`
- `expert_data_num`: number of episodes to convert, e.g. `50` or `500`
- `gpu_id`: CUDA device id

This script calls:
```bash
python scripts/process_data.py <task_name> <task_config> <expert_data_num>
```

### 3.2 Batch processing

`batch_process_robotwin_rdt_data.sh` (env-driven):
```bash
EXPERT_DATA_NUM=50 \
CONFIG_FILTER="aloha-agilex_clean_50" \
GPU_LIST_STR="1,2,3,4,5,6" \
bash batch_process_robotwin_rdt_data.sh
```

Useful env vars:
- `EXPERT_DATA_NUM`: 50 / 500
- `GPU_LIST_STR`: comma list, default `1,2,3,4,5,6` (script forbids GPU 0/7)
- `TASK_FILTER`: optional CSV task filter
- `CONFIG_FILTER`: substring filter (e.g. `clean`, `random`, `aloha-agilex_randomized_500`)

`run_all_rdt_data_process.sh` wraps two stages:
1. clean 50 (`aloha-agilex_clean_50`)
2. randomized 500 (`aloha-agilex_randomized_500`)

### 3.3 Clean/random naming conventions

Common config names:
- clean: `aloha-agilex_clean_50`
- random: `aloha-agilex_randomized_500`

Processed output naming:
- `processed_data/${task_name}-${task_config}-${expert_data_num}`
- Example:
  - `processed_data/adjust_bottle-aloha-agilex_clean_50-50`
  - `processed_data/adjust_bottle-aloha-agilex_randomized_500-500`

### 3.4 Verify processed output

Check basic folder integrity:
```bash
cd /data/xicheng/RoboTwin/policy/RDT
ls processed_data/adjust_bottle-aloha-agilex_clean_50-50 | head
ls processed_data/adjust_bottle-aloha-agilex_clean_50-50/episode_0
```

Check HDF5 + lang embeds:
```bash
ls processed_data/adjust_bottle-aloha-agilex_clean_50-50/episode_0/episode_0.hdf5
ls processed_data/adjust_bottle-aloha-agilex_clean_50-50/episode_0/instructions/lang_embed_*.pt | head
```

Dataset smoke with code path used in training (`VLAConsumerDataset`):
```bash
cd /data/xicheng/RoboTwin/policy/RDT
python - <<'PY'
import yaml
from train.dataset import VLAConsumerDataset
from models.multimodal_encoder.siglip_encoder import SiglipVisionTower

cfg_path = "configs/base_170m_baseline.yaml"
model_cfg = "model_config/loop_adjust_scan_mix_baseline.yml"

with open(cfg_path, 'r') as f:
    cfg = yaml.safe_load(f)

vision = SiglipVisionTower(
    vision_tower="/data/xicheng/rdt_assets/encoders/siglip-so400m-patch14-384",
    args=None,
)

dset = VLAConsumerDataset(
    model_config_path=model_cfg,
    config=cfg["dataset"],
    tokenizer=None,
    image_processor=vision.image_processor,
    num_cameras=cfg["common"]["num_cameras"],
    img_history_size=cfg["common"]["img_history_size"],
    dataset_type="finetune",
    image_aug=False,
    cond_mask_prob=0,
    cam_ext_mask_prob=-1,
    state_noise_snr=None,
    use_hdf5=True,
    use_precomp_lang_embed=True,
)
sample = dset[0]
print("len:", len(dset))
print("keys:", sorted(sample.keys()))
print("states:", sample["states"].shape)
print("actions:", sample["actions"].shape)
PY
```

---

## 4) Build `training_data`

Use symlinks only (no large-file copy).

### 4.1 Single-task clean+random mix

```bash
cd /data/xicheng/RoboTwin/policy/RDT
mkdir -p training_data/loop_adjust_bottle_mix

ln -sfn /data/xicheng/RoboTwin/policy/RDT/processed_data/adjust_bottle-aloha-agilex_clean_50-50 \
  training_data/loop_adjust_bottle_mix/adjust_bottle-aloha-agilex_clean_50-50

ln -sfn /data/xicheng/RoboTwin/policy/RDT/processed_data/adjust_bottle-aloha-agilex_randomized_500-500 \
  training_data/loop_adjust_bottle_mix/adjust_bottle-aloha-agilex_randomized_500-500
```

### 4.2 Multi-task clean+random mix

```bash
cd /data/xicheng/RoboTwin/policy/RDT
mkdir -p training_data/loop_adjust_scan_mix

ln -sfn /data/xicheng/RoboTwin/policy/RDT/processed_data/adjust_bottle-aloha-agilex_clean_50-50 \
  training_data/loop_adjust_scan_mix/adjust_bottle-aloha-agilex_clean_50-50
ln -sfn /data/xicheng/RoboTwin/policy/RDT/processed_data/adjust_bottle-aloha-agilex_randomized_500-500 \
  training_data/loop_adjust_scan_mix/adjust_bottle-aloha-agilex_randomized_500-500

ln -sfn /data/xicheng/RoboTwin/policy/RDT/processed_data/scan_object-aloha-agilex_clean_50-50 \
  training_data/loop_adjust_scan_mix/scan_object-aloha-agilex_clean_50-50
ln -sfn /data/xicheng/RoboTwin/policy/RDT/processed_data/scan_object-aloha-agilex_randomized_500-500 \
  training_data/loop_adjust_scan_mix/scan_object-aloha-agilex_randomized_500-500
```

Current proven dataset:
- `training_data/loop_adjust_scan_mix`

---

## 5) Loop Configs

### 5.1 Config files

Loop-related base configs:
- `configs/base_170m_baseline.yaml` (loop disabled)
- `configs/base_170m_loop1.yaml`
- `configs/base_170m_loop2.yaml`
- `configs/base_170m_loop4.yaml`

Loop keys under `model.loop_action`:
- `enabled`
- `num_loop_steps`
- `block_mode` (current default: `middle`)
- `loop_block_start`, `loop_block_end` (optional explicit override)
- `return_intermediate_train`
- `intermediate_loss_weights`
- `final_loss_weight`

### 5.2 Where loop is implemented

- Main DiT loop logic: `models/rdt/model.py` (`RDT.forward`, `is_loop_enabled`, `_apply_blocks`)
- Loop loss handling: `models/rdt_runner.py` (`compute_loss`)

Current behavior:
- `block_mode=middle` repeats the middle block span each loop.
- Each loop step emits a prediction for training supervision.
- Inference uses final prediction.

### 5.3 Loss interpretation

When loop is enabled:
- `action_loss` = weighted aggregate over intermediate loop predictions
- `action_loss_final` = final loop prediction loss
- `action_loss_loop_0 ... action_loss_loop_k` = per-loop losses

Important:
- **Do not directly compare loop total loss with baseline total loss**, because loop includes extra intermediate supervision terms.
- Recommended comparison:
  - baseline: `action_loss` (or `action_loss_final`)
  - loop: `action_loss_final`
  - plus per-loop trend: `action_loss_loop_0 -> ... -> action_loss_loop_k`

---

## 6) Training Scripts and Start Modes

### 6.1 Entry points

- `main.py`: CLI entry
- `train/train.py`: real training loop
- `finetune.sh`: wrapper script

Important code behavior:
- `train/train.py` sets `args.output_dir = model_config["checkpoint_path"]`.
- This means checkpoint destination is controlled by `model_config_path` YAML, not by `--output_dir`.

### 6.2 Loop mode mapping (what to change)

- baseline:
  - `--config_path ./configs/base_170m_baseline.yaml`
  - loop: `enabled=false, num_loop_steps=1`
- loop=1:
  - `--config_path ./configs/base_170m_loop1.yaml`
  - loop: `enabled=true, num_loop_steps=1` (control mode)
- loop=2:
  - `--config_path ./configs/base_170m_loop2.yaml`
  - loop: `enabled=true, num_loop_steps=2`
- loop=4:
  - `--config_path ./configs/base_170m_loop4.yaml`
  - loop: `enabled=true, num_loop_steps=4`

### 6.3 Required runtime setup

```bash
source /home/xicheng/miniconda3/etc/profile.d/conda.sh
conda activate rdt
cd /data/xicheng/RoboTwin/policy/RDT

export PRETRAINED_170M=/data/xicheng/rdt_assets/models/rdt-170m
export T5_PATH=/data/xicheng/rdt_assets/encoders/t5-v1_1-xxl
export SIGLIP_PATH=/data/xicheng/rdt_assets/encoders/siglip-so400m-patch14-384
```

### 6.4 Recommended launch modes

Single GPU:
```bash
CUDA_VISIBLE_DEVICES=2 accelerate launch --main_process_port=29602 main.py ...
```

Multi GPU (4 cards):
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
  --multi_gpu --num_processes 4 --num_machines 1 \
  --main_process_port=29602 \
  main.py ...
```

### 6.5 Safe checkpoint-path override (recommended)

To avoid folder collision between baseline/loop2/loop4, create a temporary model config per run:

```bash
RUN_NAME=loop2_formal_20k_$(date +%Y%m%d_%H%M%S)
CKPT_DIR=/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/${RUN_NAME}
TMP_CFG=/tmp/${RUN_NAME}.yml

python3 - <<PY
import yaml
src="model_config/loop_adjust_scan_mix_loop2_formal_20k.yml"
cfg=yaml.safe_load(open(src))
cfg["checkpoint_path"]="${CKPT_DIR}"
yaml.safe_dump(cfg, open("${TMP_CFG}","w"), sort_keys=False)
print("${TMP_CFG}")
PY
```

Then pass `--model_config_path ${TMP_CFG}`.

### 6.6 Baseline / loop command templates

Baseline template:
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
  --multi_gpu --num_processes 4 --num_machines 1 --main_process_port=29603 \
  main.py \
  --deepspeed ./configs/zero2.json \
  --config_path ./configs/base_170m_baseline.yaml \
  --model_config_path /tmp/<baseline_cfg>.yml \
  --pretrained_model_name_or_path "$PRETRAINED_170M" \
  --pretrained_text_encoder_name_or_path "$T5_PATH" \
  --pretrained_vision_encoder_name_or_path "$SIGLIP_PATH" \
  --learning_rate 1e-4 \
  --max_train_steps 5000 \
  --checkpointing_period 1000 \
  --load_from_hdf5 --precomp_lang_embed --mixed_precision bf16 \
  --train_batch_size 8 --sample_batch_size 1 --dataloader_num_workers 12 \
  --dataset_type finetune --state_noise_snr 40 --gradient_accumulation_steps 1 \
  --report_to tensorboard \
  --CONFIG_NAME <baseline_run_name>
```

Loop2 template:
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
  --multi_gpu --num_processes 4 --num_machines 1 --main_process_port=29602 \
  main.py \
  --deepspeed ./configs/zero2.json \
  --config_path ./configs/base_170m_loop2.yaml \
  --model_config_path /tmp/<loop2_cfg>.yml \
  --pretrained_model_name_or_path "$PRETRAINED_170M" \
  --pretrained_text_encoder_name_or_path "$T5_PATH" \
  --pretrained_vision_encoder_name_or_path "$SIGLIP_PATH" \
  --learning_rate 1e-4 \
  --max_train_steps 5000 \
  --checkpointing_period 1000 \
  --load_from_hdf5 --precomp_lang_embed --mixed_precision bf16 \
  --train_batch_size 8 --sample_batch_size 1 --dataloader_num_workers 12 \
  --dataset_type finetune --state_noise_snr 40 --gradient_accumulation_steps 1 \
  --report_to tensorboard \
  --CONFIG_NAME <loop2_run_name>
```

Loop1/loop4: same command, only replace:
- `--config_path` to `base_170m_loop1.yaml` / `base_170m_loop4.yaml`
- `--model_config_path` to matching tmp config
- `--CONFIG_NAME`

---

## 7) Checkpoint and Resume Rules

### 7.1 Actual storage path

Checkpoint path comes from `model_config["checkpoint_path"]`.

### 7.2 Proven collision case

Observed in this project:
- `.../loop2/checkpoint-100~900`: loop2 config
- `.../loop2/checkpoint-1000/2000`: baseline config (`enabled=false, steps=1`)

Cause: different runs reused the same `checkpoint_path`.

### 7.3 Mandatory rules

1. One run one directory.
2. Baseline/loop1/loop2/loop4 must never share one output directory.
3. Before eval, always inspect checkpoint config:

```bash
python3 - <<'PY'
import json
p="/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/loop2/checkpoint-1000/config.json"
c=json.load(open(p))
print(c.get("loop_action"))
PY
```

### 7.4 Resume pattern

- Resume from same loop mode only.
- Keep `--config_path` and checkpoint `config.json` loop settings consistent.
- Prefer `--pretrained_model_name_or_path <run_dir_or_checkpoint_dir>` from same experiment tree.

---

## 8) Eval Operations (How To Run Correctly)

### 8.1 Eval chain

`policy/RDT/eval.sh` -> `/data/xicheng/RoboTwin/script/eval_policy.py` -> `policy/RDT/deploy_policy.py` -> `scripts/agilex_model.py` -> `RDTRunner.from_pretrained(...)`

Key implication:
- Eval loop behavior is loaded from checkpoint directory `config.json` (`loop_action`).

### 8.2 Eval parameters

`eval.sh`:
```bash
bash eval.sh <task_name> <task_config> <ckpt_setting> <checkpoint_id> <seed> <gpu_id>
```

- `task_name`: e.g. `adjust_bottle`, `scan_object`
- `task_config`: e.g. `demo_clean`, `demo_randomized`
- `ckpt_setting`: direct checkpoint/run path (recommended)
- `checkpoint_id`: legacy compatibility id
- `seed`: base seed
- `gpu_id`: eval GPU

### 8.3 Eval episode and seed behavior

In `/data/xicheng/RoboTwin/script/eval_policy.py`:
- Supports `--eval_episode_num N` for smoke runs.
- If set, overrides yaml `episode_num`.
- Uses seed schedule based on input seed; each attempt increments seed.
- Includes expert-check filtering before counting an episode.

### 8.4 Minimal eval templates (after sapien is fixed)

From `/data/xicheng/RoboTwin`:
```bash
# baseline checkpoint smoke (1 episode)
CUDA_VISIBLE_DEVICES=5 python script/eval_policy.py \
  --config policy/RDT/deploy_policy.yml \
  --overrides \
  --task_name adjust_bottle \
  --task_config demo_clean \
  --ckpt_setting /data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/<baseline_run_or_checkpoint> \
  --checkpoint_id 1000 \
  --seed 0 \
  --policy_name RDT \
  --eval_episode_num 1

# loop2 checkpoint smoke (1 episode)
CUDA_VISIBLE_DEVICES=5 python script/eval_policy.py \
  --config policy/RDT/deploy_policy.yml \
  --overrides \
  --task_name adjust_bottle \
  --task_config demo_clean \
  --ckpt_setting /data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/<loop2_run_or_checkpoint> \
  --checkpoint_id 1000 \
  --seed 0 \
  --policy_name RDT \
  --eval_episode_num 1
```

### 8.5 Current blocker

Eval currently blocked by:
- `ModuleNotFoundError: No module named 'sapien'`

Verify after env fix:
```bash
python -c "import sapien.core as sapien; print('sapien ok')"
```

---

## 9) Recommended Execution Plan (Current)

1. Continue 170M only.
2. Keep loop2 as mainline.
3. Run strict paired experiments:
   - baseline and loop2 with same steps, same data, same batch setting.
4. Use unique run folders for every launch.
5. After sapien is fixed:
   - run 1~3 episode smoke eval for baseline and loop2,
   - then expand to 5~10 episodes.

---

## 10) Current Results Summary

Selected tasks:
- `adjust_bottle`
- `scan_object`

Training data:
- `training_data/loop_adjust_scan_mix` (clean+random mixed)

Completed runs:
- baseline: 1000 steps
- loop2: 1000 steps
- loop4: 1000 steps
- loop1: 500 steps

Speed:
- baseline: ~3.953 step/s
- loop2: ~3.597 step/s
- loop4: ~3.115 step/s

Refinement signals (fixed-batch breakdown):
- loop2:
  - `action_loss_loop_0 = 0.04095`
  - `action_loss_loop_1 = 0.03709`
- loop4:
  - `action_loss_loop_0 = 0.04733`
  - `action_loss_loop_1 = 0.04006`
  - `action_loss_loop_2 = 0.03789`
  - `action_loss_loop_3 = 0.03992`

Conclusion now:
- **loop=2 is currently the most promising setting** (refinement gain + reasonable speed overhead).

---

## 11) Troubleshooting

1) `huggingface_hub` / `diffusers` compatibility issues
- Symptom: import error (e.g. `cached_download` related)
- Fix: align package versions in the active conda env used for RDT.

2) `processed_data` not found
- Check absolute paths under `/data/xicheng/RoboTwin/policy/RDT/processed_data`.
- Re-run processing scripts with correct `task_name/task_config/expert_data_num`.

3) `training_data` symlink errors
- Use `ls -l training_data/<name>` to verify links.
- Recreate with `ln -sfn`.

4) GPU scheduling conflicts
- Always run `nvidia-smi` first.
- This project policy: avoid GPU 0/7 when reserved.

5) Wrong loss comparison
- Do not compare loop total loss with baseline total loss directly.
- Compare `action_loss_final` and per-loop trends.

6) Eval missing `sapien`
- Install/activate simulator-ready environment before eval.
- Validate with:
```bash
python -c "import sapien.core as sapien; print('sapien ok')"
```

7) Eval working directory mismatch
- `eval.sh` expects `policy/RDT` as launch dir because it does `cd ../..`.

8) Checkpoint path parse issues
- Prefer direct checkpoint path in `--ckpt_setting`.
- Keep `checkpoint_id` for compatibility.

9) Action shape mismatch during eval
- Verify checkpoint from matching RDT config (chunk/state dims).
- Verify task embodiment and config consistency.

---

## 12) Next Steps

Recommended next actions:
1. Unblock `sapien` runtime in eval environment.
2. Run minimal eval (1~3 episodes) for baseline vs loop2 on `adjust_bottle` and `scan_object`.
3. Expand loop2 training to 2k/5k steps.
4. Run baseline with same steps for controlled comparison.
5. If eval closes successfully, expand to more tasks with clean+random mix.
6. Keep 170M as mainline; postpone 1B migration until 170M eval is stable.

---

## Appendix: script/config map (for quick lookup)

- Data process:
  - `process_data_rdt.sh`
  - `batch_process_robotwin_rdt_data.sh`
  - `run_all_rdt_data_process.sh`
  - `scripts/process_data.py`
- Config generation:
  - `generate.sh`
  - `model_config/_generate_model_config.py`
- Training:
  - `finetune.sh`
  - `main.py`
  - `train/train.py`
  - `train/dataset.py`
  - `configs/base_170m*.yaml`
  - `model_config/*.yml`
- Model:
  - `models/rdt/model.py`
  - `models/rdt_runner.py`
- Eval:
  - `eval.sh`
  - `deploy_policy.py`
  - `/data/xicheng/RoboTwin/script/eval_policy.py`
