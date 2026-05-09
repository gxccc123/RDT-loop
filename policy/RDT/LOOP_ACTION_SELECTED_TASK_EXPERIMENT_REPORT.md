# LOOP Action Selected Task Experiment Report

Date: 2026-05-08
Repo: /data/xicheng/RoboTwin/policy/RDT

## 1) Selected tasks
- adjust_bottle
- scan_object

## 2) Why selected
- Both have paired clean and randomized processed RDT datasets.
- Both are valid RoboTwin task envs in `/data/xicheng/RoboTwin/data`.
- Suitable for first clean+random mixed training/eval closure.

## 3) clean/random integration
Completed using symlink (no data copy):
- mixed root: `training_data/loop_adjust_scan_mix`
- includes 4 linked subsets:
  - adjust_bottle clean + random
  - scan_object clean + random

Dataset smoke passed:
- samples readable with `VLAConsumerDataset(use_hdf5=True)`
- shape checks passed (`states (1,128)`, `actions (64,128)`).

## 4) Training experiments completed

### 1-step smoke
All PASS:
- baseline, loop=1, loop=2, loop=4

### Main runs
- baseline: 1000 steps (GPU1)
- loop=2: 1000 steps (GPU2)
- loop=4: 1000 steps (GPU3)
- loop=1: 500 steps (GPU4, control)

All runs completed without NaN/OOM/RuntimeError.

### Final train-log last-step loss
- baseline_1000: 0.0454
- loop1_500: 0.0436
- loop2_1000: 0.0683
- loop4_1000: 0.0238

### Checkpoint coverage
- baseline: checkpoint-100 ... checkpoint-1000
- loop2: checkpoint-100 ... checkpoint-1000
- loop4: checkpoint-100 ... checkpoint-1000
- loop1: checkpoint-100 ... checkpoint-500

### Speed / latency overhead
(Estimated from log timestamps)
- baseline: ~3.953 step/s
- loop2: ~3.597 step/s (~9.9% slower than baseline)
- loop4: ~3.115 step/s (~26.8% slower than baseline)
- loop1: ~3.650 step/s

## 5) Post-train fixed-batch loss comparison
Method: same mixed batch + same random seed for noise/timestep.

- baseline:
  - action_loss_final = 0.0376099

- loop1:
  - action_loss_final = 0.0513899

- loop2:
  - action_loss_final = 0.0370936
  - action_loss_loop_0 = 0.0409464
  - action_loss_loop_1 = 0.0370936
  - trend: improved from loop_0 to loop_1.

- loop4:
  - action_loss_final = 0.0399164
  - action_loss_loop_0 = 0.0473254
  - action_loss_loop_1 = 0.0400575
  - action_loss_loop_2 = 0.0378897
  - action_loss_loop_3 = 0.0399164
  - trend: strong refinement up to loop_2, slight rebound at loop_3.

Interpretation:
- Do not compare total loss directly with baseline due intermediate supervision terms.
- Per-loop refinement signal is visible in loop2/loop4.

## 6) Eval path and current status

### Mapping confirmed
- `policy/RDT/eval.sh` -> `script/eval_policy.py` -> `policy/RDT/deploy_policy.py`
- `task_name` maps to `envs.<task_name>`.
- `task_config` maps to `task_config/<name>.yml`.

### Episode control update
Patched:
- `script/eval_policy.py` supports `eval_episode_num` override.

### Eval smoke result
Still blocked by simulator runtime dependency:
- `ModuleNotFoundError: No module named 'sapien'`
- confirmed by direct command attempt (baseline, `eval_episode_num=1`).

## 7) Answers to requested checkpoints
1. selected tasks: adjust_bottle, scan_object.
2. why: paired clean+random + eval task availability.
3. clean/random both integrated: yes.
4. eval correspondence: confirmed via env/task_config/deploy chain.
5. trained steps:
   - baseline 1000, loop1 500, loop2 1000, loop4 1000.
6. GPU usage and parallelization:
   - GPUs 1/2/3/4 in parallel; explicit CUDA_VISIBLE_DEVICES used.
7. checkpoints:
   - under `/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/selected_mix_adjust_scan/*`.
8. loss/per-loop:
   - provided above with fixed-batch breakdown.
9. refinement trend:
   - yes, loop2 clear improvement; loop4 improves through loop2 then slight rebound at loop3.
10. eval runnable?:
   - no, blocked by missing `sapien`.
11. baseline vs loop success/failure:
   - training success for all; eval not yet due blocker.
12. loop speed overhead:
   - loop2 +9.9%, loop4 +26.8% vs baseline.
13. most promising current setting:
   - loop2 (good refinement signal with moderate latency overhead).
14. recommended next step:
   - unblock sapien env, run 1-3 episode eval smoke for baseline vs loop2 first, then expand to 5-10 episodes and add loop4.
