# LOOP Action Selected Task - Next Steps

## 0. Current best status
- Mixed clean+random training closure is done on selected tasks.
- Recommended next setting: **loop=2** (better refinement/latency tradeoff than loop=4).

## 1. Unblock evaluation runtime (highest priority)
Problem:
- `sapien` missing in current `rdt` env blocks all RoboTwin eval.

Action:
- prepare simulator-capable conda env with sapien + RoboTwin runtime deps.
- verify with:
  - `python -c "import sapien.core as sapien; print('ok')"`

## 2. Minimal eval smoke once env is ready
Run from repo root (`/data/xicheng/RoboTwin`) using direct script for episode control:

```bash
# baseline, 1 episode
CUDA_VISIBLE_DEVICES=5 python script/eval_policy.py \
  --config policy/RDT/deploy_policy.yml \
  --overrides \
  --task_name adjust_bottle \
  --task_config demo_clean \
  --ckpt_setting /data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/baseline \
  --checkpoint_id 1000 \
  --seed 0 \
  --policy_name RDT \
  --eval_episode_num 1

# loop2, 1 episode
CUDA_VISIBLE_DEVICES=5 python script/eval_policy.py \
  --config policy/RDT/deploy_policy.yml \
  --overrides \
  --task_name adjust_bottle \
  --task_config demo_clean \
  --ckpt_setting /data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/loop2 \
  --checkpoint_id 1000 \
  --seed 0 \
  --policy_name RDT \
  --eval_episode_num 1
```

Then extend to:
- `eval_episode_num=3`, then `5`, then `10`.

## 3. Eval matrix to run after smoke
Tasks:
- adjust_bottle
- scan_object

Models:
- baseline@1000
- loop2@1000
- loop4@1000

Configs:
- demo_clean
- demo_randomized

Metrics:
- success rate
- failure reason
- per-episode latency
- loop latency overhead

## 4. Training scale-up
After eval smoke validates checkpoint loading + action shape:
- extend to 2k / 5k / 20k for baseline + loop2
- keep loop4 as secondary comparison
- add 3rd/4th task mixture after first two-task eval stabilizes

## 5. Additional ablations
- loop2/loop4 intermediate loss weights:
  - equal weights (current)
  - final-heavy
  - normalized by loop count
- compare effect on:
  - action_loss_final
  - per-loop refinement slope
  - eval success/latency
