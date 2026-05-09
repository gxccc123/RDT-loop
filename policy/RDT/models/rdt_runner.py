import re
from pathlib import Path
import sys
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_dpmsolver_multistep import DPMSolverMultistepScheduler

# get current workspace
current_file = Path(__file__)
sys.path.append(os.path.join(current_file.parent))
from hub_mixin import CompatiblePyTorchModelHubMixin
from rdt.model import RDT


class RDTRunner(nn.Module,
                CompatiblePyTorchModelHubMixin,
                repo_url="https://huggingface.co/robotics-diffusion-transformer/rdt-1b"):

    def __init__(self,
                 *,
                 action_dim,
                 pred_horizon,
                 config,
                 lang_token_dim,
                 img_token_dim,
                 state_token_dim,
                 max_lang_cond_len,
                 img_cond_len,
                 lang_pos_embed_config=None,
                 img_pos_embed_config=None,
                 dtype=torch.bfloat16,
                 loop_action=None):
        super(RDTRunner, self).__init__()

        loop_action = loop_action if loop_action is not None else config.get("loop_action", None)
        self.loop_action = self._build_loop_action_config(loop_action)
        self._last_loss_breakdown = {}

        # Create diffusion model
        hidden_size = config["rdt"]["hidden_size"]
        self.model = RDT(
            output_dim=action_dim,
            horizon=pred_horizon,
            hidden_size=hidden_size,
            depth=config["rdt"]["depth"],
            num_heads=config["rdt"]["num_heads"],
            max_lang_cond_len=max_lang_cond_len,
            img_cond_len=img_cond_len,
            lang_pos_embed_config=lang_pos_embed_config,
            img_pos_embed_config=img_pos_embed_config,
            dtype=dtype,
            loop_action_config=self.loop_action,
        )

        # Create adaptors for various conditional inputs
        self.lang_adaptor = self.build_condition_adapter(config["lang_adaptor"],
                                                         in_features=lang_token_dim,
                                                         out_features=hidden_size)
        self.img_adaptor = self.build_condition_adapter(config["img_adaptor"],
                                                        in_features=img_token_dim,
                                                        out_features=hidden_size)
        # A `state` refers to an action or a proprioception vector
        self.state_adaptor = self.build_condition_adapter(config["state_adaptor"],
                                                          in_features=state_token_dim * 2,
                                                          out_features=hidden_size)

        # Create the noise scheduler
        noise_scheduler_config = config["noise_scheduler"]
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=noise_scheduler_config["num_train_timesteps"],
            beta_schedule=noise_scheduler_config["beta_schedule"],
            prediction_type=noise_scheduler_config["prediction_type"],
            clip_sample=noise_scheduler_config["clip_sample"],
        )
        self.noise_scheduler_sample = DPMSolverMultistepScheduler(
            num_train_timesteps=noise_scheduler_config["num_train_timesteps"],
            beta_schedule=noise_scheduler_config["beta_schedule"],
            prediction_type=noise_scheduler_config["prediction_type"],
        )

        self.num_train_timesteps = noise_scheduler_config["num_train_timesteps"]
        self.num_inference_timesteps = noise_scheduler_config["num_inference_timesteps"]
        self.prediction_type = noise_scheduler_config["prediction_type"]

        self.pred_horizon = pred_horizon
        self.action_dim = action_dim

        print("Diffusion params: %e" %
              sum([p.numel() for p in self.model.parameters()] + [p.numel() for p in self.lang_adaptor.parameters()] +
                  [p.numel() for p in self.img_adaptor.parameters()] + [p.numel() for p in self.state_adaptor.parameters()]))

    def _build_loop_action_config(self, loop_action):
        cfg = loop_action or {}
        num_loop_steps = max(1, int(cfg.get("num_loop_steps", 1)))
        ilsd_enabled = bool(cfg.get("ilsd_enabled", False))
        ilsd_l_min = int(cfg.get("ilsd_l_min", 1))
        if ilsd_l_min < 1:
            ilsd_l_min = 1

        # ILSD requires at least one intermediate loop and one teacher loop.
        if ilsd_enabled and num_loop_steps <= 1:
            ilsd_enabled = False
        if ilsd_enabled and ilsd_l_min >= num_loop_steps:
            raise ValueError(
                f"loop_action.ilsd_l_min must satisfy 1 <= ilsd_l_min < num_loop_steps. "
                f"Got ilsd_l_min={ilsd_l_min}, num_loop_steps={num_loop_steps}."
            )

        return {
            "enabled": bool(cfg.get("enabled", False)),
            "num_loop_steps": num_loop_steps,
            "return_intermediate_train": bool(cfg.get("return_intermediate_train", True)),
            "intermediate_loss_weights": cfg.get("intermediate_loss_weights", None),
            "final_loss_weight": float(cfg.get("final_loss_weight", 1.0)),
            "ilsd_enabled": ilsd_enabled,
            "ilsd_l_min": ilsd_l_min,
            "ilsd_lambda_start": float(cfg.get("ilsd_lambda_start", 1.0)),
            "ilsd_lambda_end": float(cfg.get("ilsd_lambda_end", 0.0)),
            "ilsd_lambda_decay_steps": max(1, int(cfg.get("ilsd_lambda_decay_steps", 10000))),
            "ilsd_distill_weight": float(cfg.get("ilsd_distill_weight", 1.0)),
        }

    def get_last_loss_breakdown(self):
        return dict(self._last_loss_breakdown)

    def _compute_ilsd_lambda(self, global_step):
        if global_step is None:
            global_step = 0
        progress = max(0.0, min(1.0, float(global_step) / float(self.loop_action["ilsd_lambda_decay_steps"])))
        lambda_start = self.loop_action["ilsd_lambda_start"]
        lambda_end = self.loop_action["ilsd_lambda_end"]
        return lambda_start * (1.0 - progress) + lambda_end * progress

    def build_condition_adapter(self, projector_type, in_features, out_features):
        projector = None
        if projector_type == "linear":
            projector = nn.Linear(in_features, out_features)
        else:
            mlp_gelu_match = re.match(r"^mlp(\d+)x_gelu$", projector_type)
            if mlp_gelu_match:
                mlp_depth = int(mlp_gelu_match.group(1))
                modules = [nn.Linear(in_features, out_features)]
                for _ in range(1, mlp_depth):
                    modules.append(nn.GELU(approximate="tanh"))
                    modules.append(nn.Linear(out_features, out_features))
                projector = nn.Sequential(*modules)

        if projector is None:
            raise ValueError(f"Unknown projector type: {projector_type}")

        return projector

    def adapt_conditions(self, lang_tokens, img_tokens, state_tokens):
        adpated_lang = self.lang_adaptor(lang_tokens)
        adpated_img = self.img_adaptor(img_tokens)
        adpated_state = self.state_adaptor(state_tokens)

        return adpated_lang, adpated_img, adpated_state

    def conditional_sample(self,
                           lang_cond,
                           lang_attn_mask,
                           img_cond,
                           state_traj,
                           action_mask,
                           ctrl_freqs,
                           loop_steps_override=None):
        device = state_traj.device
        dtype = state_traj.dtype
        noisy_action = torch.randn(size=(state_traj.shape[0], self.pred_horizon, self.action_dim),
                                   dtype=dtype,
                                   device=device)
        action_mask = action_mask.expand(-1, self.pred_horizon, -1)

        # Set step values
        self.noise_scheduler_sample.set_timesteps(self.num_inference_timesteps)

        for t in self.noise_scheduler_sample.timesteps:
            # Prepare state-action trajectory
            action_traj = torch.cat([noisy_action, action_mask], dim=2)
            action_traj = self.state_adaptor(action_traj)
            state_action_traj = torch.cat([state_traj, action_traj], dim=1)

            # Predict the model output
            model_output = self.model(state_action_traj,
                                      ctrl_freqs,
                                      t.unsqueeze(-1).to(device),
                                      lang_cond,
                                      img_cond,
                                      lang_mask=lang_attn_mask,
                                      loop_steps_override=loop_steps_override)

            # Compute previous actions: x_t -> x_t-1
            noisy_action = self.noise_scheduler_sample.step(model_output, t, noisy_action).prev_sample
            noisy_action = noisy_action.to(state_traj.dtype)

        # Finally apply the action mask to mask invalid action dimensions
        noisy_action = noisy_action * action_mask

        return noisy_action

    def _normalize_intermediate_weights(self, num_preds):
        weights = self.loop_action["intermediate_loss_weights"]
        if weights is None:
            return [1.0 / num_preds] * num_preds
        if len(weights) != num_preds:
            raise ValueError(f"intermediate_loss_weights expects {num_preds} entries, got {len(weights)}")
        total = float(sum(weights))
        if total <= 0:
            raise ValueError("intermediate_loss_weights sum must be > 0")
        return [float(w) / total for w in weights]

    # ========= Train  ============
    def compute_loss(self,
                     lang_tokens,
                     lang_attn_mask,
                     img_tokens,
                     state_tokens,
                     action_gt,
                     action_mask,
                     ctrl_freqs,
                     global_step=None) -> torch.Tensor:
        batch_size = lang_tokens.shape[0]
        device = lang_tokens.device
        # Sample noise that we'll add to the actions
        noise = torch.randn(action_gt.shape, dtype=action_gt.dtype, device=device)
        # Sample random diffusion timesteps
        timesteps = torch.randint(0, self.num_train_timesteps, (batch_size, ), device=device).long()
        # Add noise to the clean actions according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_action = self.noise_scheduler.add_noise(action_gt, noise, timesteps)

        # Concatenate the state and action tokens to form the input sequence
        state_action_traj = torch.cat([state_tokens, noisy_action], dim=1)
        # Append the action mask to the input sequence
        action_mask = action_mask.expand(-1, state_action_traj.shape[1], -1)
        state_action_traj = torch.cat([state_action_traj, action_mask], dim=2)
        # Align the dimension with the hidden size
        lang_cond, img_cond, state_action_traj = self.adapt_conditions(lang_tokens, img_tokens, state_action_traj)

        loop_enabled = self.model.is_loop_enabled()
        use_ilsd = self.loop_action["ilsd_enabled"] and loop_enabled
        return_intermediate = loop_enabled and (self.loop_action["return_intermediate_train"] or use_ilsd)
        pred_output = self.model(state_action_traj,
                                 ctrl_freqs,
                                 timesteps,
                                 lang_cond,
                                 img_cond,
                                 lang_mask=lang_attn_mask,
                                 return_intermediate=return_intermediate)

        pred_type = self.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = action_gt
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        if isinstance(pred_output, dict):
            final_pred = pred_output["final_prediction"]
            intermediate = pred_output["intermediate_predictions"]
            if use_ilsd and len(intermediate) > 1:
                l_max = len(intermediate)
                l_min = self.loop_action["ilsd_l_min"]
                if l_min >= l_max:
                    raise ValueError(
                        f"ILSD requires ilsd_l_min < loop count. Got ilsd_l_min={l_min}, L_max={l_max}."
                    )

                # Sample L_int in [L_min, L_max), where loop index is 1-based.
                l_int = int(torch.randint(l_min, l_max, (1,), device=device).item())
                student_pred = intermediate[l_int - 1]
                teacher_pred = intermediate[-1]

                teacher_gt_loss = F.mse_loss(teacher_pred, target)
                student_gt_loss = F.mse_loss(student_pred, target)
                student_teacher_mse = F.mse_loss(student_pred, teacher_pred.detach())
                lambda_t = self._compute_ilsd_lambda(global_step)
                distill_weight = self.loop_action["ilsd_distill_weight"]
                distill_loss = (1.0 - lambda_t) * distill_weight * student_teacher_mse

                loss = teacher_gt_loss + lambda_t * student_gt_loss + distill_loss

                per_loop_losses = [F.mse_loss(pred_i, target) for pred_i in intermediate]
                loss_breakdown = {
                    "action_loss": loss.detach().item(),
                    "action_loss_final": teacher_gt_loss.detach().item(),
                    "ilsd_teacher_gt_loss": teacher_gt_loss.detach().item(),
                    "ilsd_student_gt_loss": student_gt_loss.detach().item(),
                    "ilsd_distill_loss": distill_loss.detach().item(),
                    "ilsd_lambda": float(lambda_t),
                    "ilsd_l_int": float(l_int),
                    "ilsd_l_max": float(l_max),
                    "ilsd_loop_count": float(self.loop_action["num_loop_steps"]),
                    "ilsd_student_teacher_mse": student_teacher_mse.detach().item(),
                    "ilsd_teacher_pred_mean": teacher_pred.mean().detach().item(),
                    "ilsd_teacher_pred_std": teacher_pred.std(unbiased=False).detach().item(),
                    "ilsd_student_pred_mean": student_pred.mean().detach().item(),
                    "ilsd_student_pred_std": student_pred.std(unbiased=False).detach().item(),
                }
                for i, loop_loss in enumerate(per_loop_losses):
                    loss_breakdown[f"action_loss_loop_{i}"] = loop_loss.detach().item()
                self._last_loss_breakdown = loss_breakdown
            else:
                weights = self._normalize_intermediate_weights(len(intermediate))
                per_loop_losses = [F.mse_loss(pred_i, target) for pred_i in intermediate]
                action_loss = sum(w * l for w, l in zip(weights, per_loop_losses))
                final_loss = F.mse_loss(final_pred, target)
                loss = action_loss + self.loop_action["final_loss_weight"] * final_loss

                loss_breakdown = {
                    "action_loss": action_loss.detach().item(),
                    "action_loss_final": final_loss.detach().item(),
                }
                for i, loop_loss in enumerate(per_loop_losses):
                    loss_breakdown[f"action_loss_loop_{i}"] = loop_loss.detach().item()
                self._last_loss_breakdown = loss_breakdown
        else:
            loss = F.mse_loss(pred_output, target)
            self._last_loss_breakdown = {
                "action_loss": loss.detach().item(),
                "action_loss_final": loss.detach().item(),
            }

        return loss

    # ========= Inference  ============
    def predict_action(self,
                       lang_tokens,
                       lang_attn_mask,
                       img_tokens,
                       state_tokens,
                       action_mask,
                       ctrl_freqs,
                       loop_steps_override=None):
        # Prepare the state and conditions
        state_tokens = torch.cat([state_tokens, action_mask], dim=2)
        lang_cond, img_cond, state_traj = self.adapt_conditions(lang_tokens, img_tokens, state_tokens)

        # Run sampling
        action_pred = self.conditional_sample(
            lang_cond,
            lang_attn_mask,
            img_cond,
            state_traj,
            action_mask,
            ctrl_freqs,
            loop_steps_override=loop_steps_override,
        )

        return action_pred

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.compute_loss(*args, **kwargs)
