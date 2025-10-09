import math
from metrics_async import get_metrics_from_texts
from utils import _maybe_print_sample
import numpy as np

def reward_from_metrics(cd: float, iou: float, auc: float = 0, mode: str = "default") -> float:
    if cd is None or math.isnan(cd) or cd <= 0: cd = 1.0
    if mode == "10_iou":
        r = 10.0 * float(iou)
    elif mode == "cd_to_reward":
        ln = math.log(max(cd, 1e-8))
        denom = (ln - 1.0)
        if abs(denom) < 1e-4: denom = 1e-4 if denom >= 0 else -1e-4
        r = 10.0 * (1.0 + 1.0 / denom)
    elif mode == "iou":
        r = float(iou)
    elif mode == "10_normal_auc":
        r  = 10.0 * auc
    elif mode == "5nc_5iou":
        r  = 5 * reward_from_auc_blend(auc) + 5 *iou
    else:
        r = 10.0 * float(iou)
    return float(np.clip(r, -10.0, 10.0))


def get_reward_function(failure_reward, iou_coef=10, cd_coef=0, auc_coef=0, nc_params=None, mode="10_iou", print_every=50):
    def combined_reward(completions, mesh_path, trainer_state=None, **kwargs):
        # Get individual rewards
        rewards = []
        """
        if nc_params.get("get_nc") == True:
            updt_tol = update_step_tol(step=getattr(trainer_state, "global_step", 0))
            nc_params["tol"] = updt_tol"""
        pred_metrics = get_metrics_from_texts(
            completions, mesh_path, nc_params, var_name="result")
        for m in pred_metrics:
            reward = 0
            iou = m["iou"] if m is not None else None
            cd =  m["cd"] if m is not None else None
            auc =  m["auc"] if m is not None else None
            if iou is None and iou_coef > 0:
                reward = failure_reward
            else:
                reward = reward_from_metrics(cd, iou, auc=auc, mode=None)
            if not math.isfinite(reward): reward = failure_reward
            rewards.append(float(reward))

        # ---- print one sample every 50 steps ----
        top_idx = rewards.index(max(rewards))
        top_generation = completions[top_idx]
        top_mesh_path = mesh_path[top_idx]
        _maybe_print_sample(top_generation, top_mesh_path, step=trainer_state.global_step, every=print_every)
        return rewards
    return combined_reward

def reward_from_auc_blend(auc, pivot=0.98, L=0.60, beta=3.0, q=3.0, lam=0.5):
    """
    exponentially increase reward for increases larger than 0.98
    """
    a = np.asarray(auc, dtype=float)
    alpha = L / pivot
    left = alpha * a
    t = np.clip((a - pivot) / (1.0 - pivot), 0.0, 1.0)
    S_power = t ** beta
    S_soft  = 1.0 - (1.0 - t) ** q
    S_mix   = (1 - lam) * S_power + lam * S_soft
    right = L + (1.0 - L) * S_mix
    return np.where(a < pivot, left, right)