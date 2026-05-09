# LOOP Action Model on RoboTwin RDT (170M) - Current Report

Date: 2026-05-07
Workspace: `/data/xicheng/RoboTwin/policy/RDT`

## 1) RoboTwin RDT data usability
Yes. The dataset path is valid and readable:
- `/data/xicheng/RoboTwin/policy/RDT/training_data/loop/adjust_bottle-franka_clean_50-50`
- 50 episodes detected (`episode_0 ... episode_49`), each with `.hdf5` + precomputed `instructions/lang_embed_*.pt`.

## 2) Whether RDT-170M loop is integrated into RoboTwin policy/RDT
Yes. Current code already contains DiT middle-block loop integration in:
- `models/rdt/model.py` (loop over middle block range)
- `models/rdt_runner.py` (intermediate supervision + per-loop loss)
- `train/train.py` (loop config injection, loss logging path)

## 3) Integration strategy chosen
Chosen: **migrate and test directly inside `RoboTwin/policy/RDT`**.
Reason:
- smallest distance to official RoboTwin train/eval entrypoints (`main.py`, `finetune.sh`, `eval.sh`)
- easiest path for later closed-loop evaluation
- avoids adding an extra adapter layer between two repos during smoke phase.

## 4) baseline 1-step result
PASS (real training entry):
- `main.py -> train/train.py`
- forward/loss/backward succeeded
- checkpoint/model saved to `/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/baseline`

## 5) loop=1 1-step result
PASS.
- saved to `/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/loop1`

## 6) loop=2 1-step result
PASS.
- saved to `/data/xicheng/rdt_assets/logs/robotwin_rdt_loop/loop2`

## 7) baseline / loop=2 50-step result
PASS / PASS.
- baseline 50-step: checkpoint-50 saved
- loop=2 50-step: checkpoint-50 saved

## 8) Loss stability
- No NaN observed.
- No OOM observed.
- Short-run training is stable on single GPU (GPU1).
- loop=2 has higher total loss scale than baseline under current loss composition (`intermediate aggregate + final term`), which is expected and should be compared with normalized metrics in later ablations.

## 9) Checkpoint saving
Works for both baseline and loop=2:
- final model dirs include `config.json` + `pytorch_model.bin`
- training states/checkpoints include `checkpoint-50`.

## 10) RoboTwin eval minimal closed-loop
Not fully passed yet due environment dependency blocker.
- Eval script was invoked successfully to policy layer.
- Blocking error: `ModuleNotFoundError: No module named 'sapien'`.

## 11) GPU usage and constraint compliance
Complied.
- Explicitly used `CUDA_VISIBLE_DEVICES=1` for all smoke/short runs.
- Did not use GPU0 or GPU7.

## 12) Code/config modifications made this round
1. Environment fix (no repo code):
   - `pip install huggingface_hub==0.25.2` in `rdt` env (compat with `diffusers==0.27.2`).
2. Minimal code patch:
   - `deploy_policy.py`
   - Added checkpoint path resolver compatibility:
     - direct existing path in `ckpt_setting` supported
     - optional `RDT_CKPT_ROOT` fallback
     - legacy path behavior kept.
3. Logs/docs:
   - `LOOP_ACTION_ROBOTWIN_RDT_LOG.md`
   - this report
   - next-steps file

## 13) Current blockers
Primary blocker for minimal eval closure:
- missing simulator dependency `sapien` in available conda envs.

Secondary caution:
- `eval.sh` expects to be run from `policy/RDT` (relative path assumption). Running from repo root fails path resolution.

## 14) Recommended next step
1. Prepare RoboTwin eval runtime env with `sapien` (and verify simulator stack), then rerun minimal `adjust_bottle` eval smoke.
2. Keep training on 170M and run controlled comparison:
   - baseline vs loop=2 at 100/500/1k steps
   - export per-loop loss trend.
3. After eval smoke and short-train stability are both confirmed, start 1B migration plan.

---
Detailed commands, outputs, and intermediate failures are recorded in:
- `LOOP_ACTION_ROBOTWIN_RDT_LOG.md`
