# LOOP Action RoboTwin RDT - Next Steps

## Immediate (P0)
1. Keep using 170M as default validation model.
2. Freeze current loop implementation and config set (`baseline/loop1/loop2`) for reproducible comparisons.

## Eval blocker clearance (P1)
1. Build/activate RoboTwin simulator environment with `sapien` available.
2. Re-run minimal eval smoke:
   - from `policy/RDT` directory
   - task: `adjust_bottle`
   - task_config: `demo_clean` (or dedicated adjust_bottle config)
   - ckpt: `/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/loop2`
3. Confirm end-to-end policy call and action execution loop.

## Training extension (P2)
1. Run baseline and loop=2 for 100 / 500 / 1000 steps.
2. Track:
   - train loss
   - per-loop loss terms (`action_loss_loop_k`, `action_loss_final`)
   - speed (step/s)
   - memory peak
   - NaN/OOM status
3. Save checkpoints at fixed milestones for eval comparability.

## Ablation tightening (P3)
1. Compare loss weighting schemes for loop=2:
   - equal intermediate weights
   - final-heavy weighting
2. Decide whether to normalize total loop loss by number of loop steps.
3. Validate `loop=1` equivalence against baseline on identical mini-batches.

## Evaluation plan (P4)
1. Minimal closed-loop smoke (few episodes).
2. Then small-batch eval comparison:
   - baseline checkpoint
   - loop=2 checkpoint
3. Collect:
   - success/failure
   - rollout stability
   - latency impact from loop steps

## 1B migration (P5, after 170M stable)
1. Diff 170M vs 1B config (depth/hidden/heads/checkpoint keys).
2. Run 1-step smoke only first:
   - baseline / loop=1 / loop=2
3. Then short 50-step baseline and loop=2 on 1B.
4. Only after successful smoke: proceed to longer 1B training.

## Adaptive loop inference (future, not implemented now)
1. Candidate early-exit metric: `||pred_k - pred_{k-1}||`.
2. Add config knobs:
   - `adaptive_loop.enabled`
   - `adaptive_loop.min_loop_steps`
   - `adaptive_loop.max_loop_steps`
   - `adaptive_loop.exit_threshold`
   - `adaptive_loop.metric`
3. Compare fixed (1/2/4) vs adaptive (max=4/8) on success and latency.
