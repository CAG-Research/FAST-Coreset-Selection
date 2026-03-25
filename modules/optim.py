from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class AdamOptimizer:
    def __init__(
        self,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        warmup_ratio: float = 0.1,
        max_grad_norm: float = 1.0,
        use_adam: bool = True,
        min_lr_ratio: float = 0.01,
        use_cosine_schedule: bool = True,
        verbose: bool = False,
    ):
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.warmup_ratio = warmup_ratio
        self.max_grad_norm = max_grad_norm
        self.use_adam = use_adam
        self.min_lr_ratio = min_lr_ratio
        self.use_cosine_schedule = use_cosine_schedule
        self.verbose = verbose

        self.m = None
        self.v = None
        self.t = 0

        self.total_steps = None
        self.warmup_steps = None
        self.grad_clip_count = 0

    def update(
        self,
        params: np.ndarray,
        grad: np.ndarray,
        base_lr: float,
        current_step: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> Tuple[np.ndarray, float]:
        if self.total_steps is None and total_steps is not None:
            self.total_steps = total_steps
            self.warmup_steps = int(self.warmup_ratio * total_steps)
            if self.verbose:
                print(
                    f"[AdamOptimizer] Initialized: total_steps={self.total_steps}, warmup_steps={self.warmup_steps}"
                )

        grad_norm = np.linalg.norm(grad)
        if grad_norm > self.max_grad_norm:
            grad = grad * (self.max_grad_norm / grad_norm)
            self.grad_clip_count += 1
            if self.verbose and self.grad_clip_count % 10 == 1:
                print(
                    f"[GradClip] Clipped gradient: {grad_norm:.4f} -> {self.max_grad_norm:.4f} (count: {self.grad_clip_count})"
                )

        if self.use_cosine_schedule and current_step is not None and self.total_steps is not None:
            actual_lr = self._get_lr_with_schedule(base_lr, current_step)
        else:
            if self.t < (self.warmup_steps or 0) and (self.warmup_steps or 0) > 0:
                actual_lr = base_lr * (self.t + 1) / self.warmup_steps
            else:
                actual_lr = base_lr

        if not self.use_adam:
            return params - actual_lr * grad, actual_lr

        if self.m is None or self.m.shape != params.shape:
            self.m = np.zeros_like(params)
            self.v = np.zeros_like(params)
            self.t = 0
            if self.verbose:
                print(f"[AdamOptimizer] Initialized Adam state with shape {params.shape}")

        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * (grad**2)

        bias_correction1 = max(1 - self.beta1**self.t, 1e-8)
        bias_correction2 = max(1 - self.beta2**self.t, 1e-8)
        m_hat = self.m / bias_correction1
        v_hat = self.v / bias_correction2

        updated_params = params - actual_lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return updated_params, actual_lr

    def _get_lr_with_schedule(self, base_lr: float, current_step: int) -> float:
        if current_step < (self.warmup_steps or 0):
            lr = base_lr * (current_step + 1) / max(1, (self.warmup_steps or 0))
        else:
            progress = (current_step - (self.warmup_steps or 0)) / max(
                1, (self.total_steps or 1) - (self.warmup_steps or 0)
            )
            min_lr = base_lr * self.min_lr_ratio
            lr = min_lr + (base_lr - min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
        return float(lr)

    def reset(self):
        self.m = None
        self.v = None
        self.t = 0
        self.grad_clip_count = 0
        self.total_steps = None
        self.warmup_steps = None
        if self.verbose:
            print("[AdamOptimizer] State reset")

