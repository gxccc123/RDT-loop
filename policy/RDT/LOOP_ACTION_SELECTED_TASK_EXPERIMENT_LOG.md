# LOOP Action Selected Task Experiment Log

Date: 2026-05-08 (CST)
Repo: /data/xicheng/RoboTwin/policy/RDT
Model: RDT-170M

## P0 - Data and GPU Check

### Processed data scan
Command:
- `python scan processed_data clean/random pair`

Result:
- total dirs: 101
- tasks with clean: 50
- tasks with random: 50
- paired clean+random tasks: 50
- all 50 paired tasks are also present in `/data/xicheng/RoboTwin/data/<task_name>` (eval side task env exists).

### GPU snapshot (before runs)
`nvidia-smi` showed all 8 GPUs idle at this round start.

Planned allocation:
- GPU1: baseline
- GPU2: loop2
- GPU3: loop4
- GPU4: loop1

## P1 - Selected tasks and mixed dataset

Selected tasks (2):
- `adjust_bottle`
- `scan_object`

Reason:
- both have clean and random sets;
- both exist in RoboTwin env task list;
- good first pair for clean+random mixed closure.

Mixed train directory created:
- `training_data/loop_adjust_scan_mix`

Symlinks:
- `adjust_bottle-aloha-agilex_clean_50-50`
- `adjust_bottle-aloha-agilex_randomized_500-500`
- `scan_object-aloha-agilex_clean_50-50`
- `scan_object-aloha-agilex_randomized_500-500`

Integrity:
- recursive HDF5 count: 1100 files.

## P2 - Configs and dataset smoke

New model_config files:
- `model_config/loop_adjust_scan_mix_baseline.yml`
- `model_config/loop_adjust_scan_mix_loop1.yml`
- `model_config/loop_adjust_scan_mix_loop2.yml`
- `model_config/loop_adjust_scan_mix_loop4.yml`

Common key settings:
- `data_path=/data/xicheng/RoboTwin/policy/RDT/training_data/loop_adjust_scan_mix`
- `pretrained_model_name_or_path=/data/xicheng/rdt_assets/models/rdt-170m`
- `checkpointing_period=100`
- `max_train_steps=1000` (loop1 extra run later uses CLI override 500)

Dataset smoke command:
- load `VLAConsumerDataset(... use_hdf5=True, use_precomp_lang_embed=True)`

Result:
- length: 1100
- sample keys include `states/actions/images/lang_embed/...`
- `states=(1,128)`, `actions=(64,128)`.

## P3 - 1-step smoke (baseline/loop1/loop2/loop4)

Parallel commands with explicit CUDA:
- baseline: GPU1
- loop1: GPU2
- loop2: GPU3
- loop4: GPU4

Logs:
- `/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/smoke_logs/baseline_1step.log`
- `/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/smoke_logs/loop1_1step.log`
- `/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/smoke_logs/loop2_1step.log`
- `/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/smoke_logs/loop4_1step.log`

Result:
- baseline: PASS, loss ~0.0116
- loop1: PASS, loss ~0.0314
- loop2: PASS, loss ~0.0515
- loop4: PASS, loss ~0.155

All saved model dirs created under:
- `/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/{baseline,loop1,loop2,loop4}`

## P4 - Longer training runs (ongoing)

### 1000-step runs (parallel)
Started with explicit CUDA:
- baseline on GPU1 -> `train_logs/baseline_1000.log`
- loop2 on GPU2 -> `train_logs/loop2_1000.log`
- loop4 on GPU3 -> `train_logs/loop4_1000.log`

### extra control run
- loop1 500-step on GPU4 -> `train_logs/loop1_500.log`

Runtime snapshot (latest parsed from logs):
- baseline_1000: step 341/1000, latest shown loss ~0.034
- loop2_1000: step 306/1000, latest shown loss ~0.11
- loop4_1000: step 263/1000, latest shown loss ~0.0651
- loop1_500: step 11/500, latest shown loss ~0.0663

Checkpoint snapshot already generated during run:
- baseline: checkpoint-100, checkpoint-200
- loop2: checkpoint-100, checkpoint-200
- loop4: checkpoint-100

## P5 - Eval path analysis and blocker

### Eval code mapping confirmed
Files checked:
- `policy/RDT/eval.sh`
- `script/eval_policy.py`
- `policy/RDT/deploy_policy.py`

Findings:
- eval script should be launched from `policy/RDT` directory.
- `task_name` maps to RoboTwin env module `envs.<task_name>`.
- `task_config` maps to `task_config/<name>.yml`.
- `ckpt_setting` passed into `policy/RDT/deploy_policy.py::get_model`.

### Small eval usability patch
Patched `script/eval_policy.py`:
- old: fixed `test_num=100`
- new: `test_num = int(usr_args.get("eval_episode_num", args.get("episode_num", 100)))`
- now we can run 1-3 episode smoke via override.

### Current hard blocker
- `sapien` missing in current runtime env (`rdt`):
  - `importlib.util.find_spec('sapien') == False`
- full RoboTwin eval rollout cannot proceed until simulator dependency is ready.

## Git snapshot

`policy/RDT` diff summary currently includes loop-related files and eval helper patch. No auto-commit performed.

## P6 - Completed training results (this round)

### Final step completion
- baseline_1000: completed 1000/1000
- loop2_1000: completed 1000/1000
- loop4_1000: completed 1000/1000
- loop1_500: completed 500/500

### Final parsed last-step loss from train logs
- baseline_1000: loss ~0.0454
- loop1_500: loss ~0.0436
- loop2_1000: loss ~0.0683
- loop4_1000: loss ~0.0238

### Throughput estimate (from log timestamps)
- baseline_1000: duration ~253s, ~3.953 step/s
- loop2_1000: duration ~278s, ~3.597 step/s
- loop4_1000: duration ~321s, ~3.115 step/s
- loop1_500: duration ~137s, ~3.650 step/s

Latency overhead vs baseline:
- loop2: about +9.9% slower
- loop4: about +26.8% slower

### Stability
Error scan (`Traceback|RuntimeError|NaN|OOM`) on all train logs:
- baseline_1000.log: clean
- loop1_500.log: clean
- loop2_1000.log: clean
- loop4_1000.log: clean

No NaN/OOM observed.

### Checkpoint coverage
- baseline: checkpoint-100 ... checkpoint-1000 (every 100)
- loop2: checkpoint-100 ... checkpoint-1000 (every 100)
- loop4: checkpoint-100 ... checkpoint-1000 (every 100)
- loop1: checkpoint-100 ... checkpoint-500 (every 100)

## P7 - Fixed-batch loss breakdown comparison (post-train)

Method:
- single fixed mixed batch from `loop_adjust_scan_mix`
- same random seed before each model loss call
- load final model dirs via `RDTRunner.from_pretrained(...)`

Results:
- baseline:
  - total/action_loss = 0.0376099
  - action_loss_final = 0.0376099

- loop1:
  - total/action_loss = 0.0513899
  - action_loss_final = 0.0513899

- loop2:
  - total_loss = 0.0761135
  - action_loss (intermediate aggregate) = 0.0390200
  - action_loss_final = 0.0370936
  - action_loss_loop_0 = 0.0409464
  - action_loss_loop_1 = 0.0370936
  - refinement trend: loop1 better than loop0 on this batch.

- loop4:
  - total_loss = 0.0812136
  - action_loss (intermediate aggregate) = 0.0412972
  - action_loss_final = 0.0399164
  - action_loss_loop_0 = 0.0473254
  - action_loss_loop_1 = 0.0400575
  - action_loss_loop_2 = 0.0378897
  - action_loss_loop_3 = 0.0399164
  - refinement trend: strong improvement from loop0->loop2, slight rebound at loop3.

## P8 - Eval smoke attempt (after eval_episode_num patch)

Command attempted (direct):
- `CUDA_VISIBLE_DEVICES=5 python script/eval_policy.py --config policy/RDT/deploy_policy.yml --overrides --task_name adjust_bottle --task_config demo_clean --ckpt_setting /data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/baseline --checkpoint_id 1000 --seed 0 --policy_name RDT --eval_episode_num 1`

Result:
- Failed before env construction with:
  - `ModuleNotFoundError: No module named 'sapien'`

Log saved:
- `/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/eval_adjust_baseline_ep1.log`

## Final git snapshot (this round)
`git status -sb` at `policy/RDT`:
- modified tracked files include:
  - `data/hdf5_vla_dataset.py`
  - `deploy_policy.py`
  - `models/rdt/model.py`
  - `models/rdt_runner.py`
  - `scripts/encode_lang_batch_once.py`
  - `train/dataset.py`
  - `train/train.py`
  - `../../script/_install.sh`
  - `../../script/eval_policy.py`
- untracked includes this round docs and existing local helper/config files.

`git diff --stat` summary:
- 9 files changed, 258 insertions(+), 114 deletions(-)

No auto commit performed.
