# SPDX-License-Identifier: Apache-2.0
"""Deterministic two-step rectified-flow updates for MiniMax H3."""

import itertools
import math

import torch


def _coefficients(previous: float, current: float, following: float):
    if not previous > current > following > 0:
        return None
    h = math.log(current / following)
    c2 = math.log(current / previous) / h
    phi1 = math.expm1(-h) / (-h)
    phi2 = (phi1 - 1) / (-h)
    return h * (phi1 - phi2 / c2), h * (phi2 / c2)


class ResMultistepUpdate:
    """Keep one previous x0 per modality for the lifetime of a single request."""

    def __init__(self, sigmas: list[float], device: torch.device):
        # Compute ratios before casting to fp32 to preserve the original H3
        # rounding order. Video and audio can have different flow shifts.
        self.ratios = torch.tensor(
            [b / a if a else 0.0 for a, b in itertools.pairwise(sigmas)],
            dtype=torch.float32,
            device=device,
        )
        self.coefficients = [None] + [
            _coefficients(a, b, c) for a, b, c in zip(sigmas, sigmas[1:], sigmas[2:])
        ]
        self.sigmas = sigmas
        self.previous = None

    def __call__(self, state, velocity, sigma_t, step: int) -> None:
        if self.sigmas[step] == 0:
            return
        denoised = state + sigma_t * velocity
        ratio = self.ratios[step]
        coeff = self.coefficients[step]
        if self.sigmas[step + 1] == 0:
            updated = denoised
        elif coeff is not None and self.previous is not None:
            updated = ratio * state + coeff[0] * denoised + coeff[1] * self.previous
        else:
            updated = ratio * state + (1 - ratio) * denoised
        self.previous = denoised
        state.copy_(updated)
