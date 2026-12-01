"""Fixed, parameter-free differential readouts for anatomical neuron groups.

CenteredSignedPool reads neuron activity; it has no path from raw observations
to the prediction head. The signs are an engineering projection, not measured
biological output synapses. Input neurons remain eligible for the readout.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_REFERENCE_RATE = float(F.softplus(torch.tensor(-4.0, dtype=torch.float32)))


class CenteredSignedPool(nn.Module):
    """Pool ``features[N, B]`` into ``[B, ngroups]`` without learned weights.

    A local NumPy RNG generates Rademacher signs in node order. Within each
    group the signs are centered, then normalized to unit L2 norm. An all-equal
    sign draw uses deterministic alternating signs starting with +1. A singleton
    instead has weight 1 and subtracts ``reference_rate`` before scaling.

    Weights are constructed once on CPU in float32 and registered as buffers.
    This gives all topology controls the same exact projection. CUDA and CPU
    float32 reduction orders can differ by a few ULPs when independently
    constructing the same mathematical projection; the metadata records the
    actual stored weight bytes and both float32/float64 residual sums.

    A constant activity within any nonsingleton group cancels to float32
    precision. A singleton cancels only its specified reference activity, so
    that its varying activity remains observable.
    """

    def __init__(self, groups, ngroups: int, seed: int = 809,
                 reference_rate: float = DEFAULT_REFERENCE_RATE):
        super().__init__()
        if not isinstance(ngroups, (int, np.integer)) or int(ngroups) < 1:
            raise ValueError('ngroups must be a positive integer')
        ngroups = int(ngroups)
        raw_groups = torch.as_tensor(groups, device='cpu')
        if raw_groups.ndim != 1 or raw_groups.numel() == 0:
            raise ValueError('groups must be a nonempty one-dimensional array')
        if raw_groups.is_floating_point() and (
                not torch.isfinite(raw_groups).all()
                or not torch.equal(raw_groups, raw_groups.round())):
            raise ValueError('group IDs must be finite integers')
        group_ids = raw_groups.to(dtype=torch.int64).contiguous().clone()
        if bool((group_ids < 0).any()) or bool((group_ids >= ngroups).any()):
            raise ValueError('group IDs must lie in [0, ngroups)')
        rate = float(reference_rate)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('reference_rate must be finite and positive')
        rate32 = torch.tensor(rate, dtype=torch.float32)
        if not bool(torch.isfinite(rate32)) or float(rate32) <= 0:
            raise ValueError('reference_rate must be representable in float32')

        sizes = torch.bincount(group_ids, minlength=ngroups).to(torch.float32)
        rng = np.random.default_rng(seed)
        raw = torch.tensor(rng.choice([-1.0, 1.0], size=group_ids.numel()),
                           dtype=torch.float32)
        averages = raw.new_zeros(ngroups).index_add_(0, group_ids, raw)
        averages = averages / sizes.clamp_min(1)
        weights = raw - averages[group_ids]
        sums_of_squares = weights.new_zeros(ngroups).index_add_(
            0, group_ids, weights.square())
        fallback_groups = []
        for group in torch.nonzero((sums_of_squares == 0) & (sizes > 0)).flatten().tolist():
            indices = torch.nonzero(group_ids == group).flatten()
            if indices.numel() == 1:
                weights[indices] = 1.0
            else:
                # Match the development probe: even local indices are +1.
                fallback = torch.where(torch.arange(indices.numel()) % 2 == 0,
                                       1.0, -1.0)
                weights[indices] = fallback - fallback.mean()
            fallback_groups.append(group)
        sums_of_squares = weights.new_zeros(ngroups).index_add_(
            0, group_ids, weights.square())
        weights = weights / sums_of_squares[group_ids].sqrt().clamp_min(1e-8)

        self.n = int(group_ids.numel())
        self.ngroups = ngroups
        self.seed = int(seed)
        self._fallback_groups = tuple(fallback_groups)
        self.register_buffer('groups', group_ids)
        self.register_buffer('group_sizes', sizes)
        self.register_buffer('weights', weights)
        self.register_buffer('singleton_groups', (sizes == 1).to(torch.float32))
        self.register_buffer('reference_rate', rate32)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[0] != self.n:
            raise ValueError(f'features must have shape [{self.n}, batch]')
        if not features.is_floating_point():
            raise TypeError('features must be floating point')
        if features.device != self.groups.device:
            raise ValueError('features and pooling buffers must be on the same device')
        pooled = features.new_zeros((self.ngroups, features.shape[1]))
        pooled.index_add_(0, self.groups, features * self.weights[:, None])
        pooled = pooled - self.singleton_groups[:, None] * self.reference_rate
        return (pooled / self.reference_rate).T

    def metadata(self) -> dict:
        """Return JSON-safe hashes and diagnostics of the actual fixed buffers."""
        weights = self.weights.detach().cpu().contiguous()
        groups = self.groups.detach().cpu().contiguous()
        sizes = self.group_sizes.detach().cpu()
        sums32 = weights.new_zeros(self.ngroups).index_add_(0, groups, weights)
        norms32 = weights.new_zeros(self.ngroups).index_add_(0, groups, weights.square()).sqrt()
        sums64 = torch.zeros(self.ngroups, dtype=torch.float64).index_add_(
            0, groups, weights.to(torch.float64))
        nonsingleton = sizes > 1
        active = sizes > 0
        reference = float(self.reference_rate.detach().cpu())
        return {
            'readout': 'centered_signed_anatomical_pool',
            'trainable_parameters': 0,
            'neurons': self.n,
            'groups': self.ngroups,
            'seed': self.seed,
            'rng': 'numpy.random.default_rng(seed).choice([-1.,1.], size=N)',
            'construction': 'CPU float32; group-centered Rademacher signs; group L2 norm one',
            'fallback': 'zero-norm nonsingleton: alternating +1,-1 starting at even local index +1, then centered',
            'fallback_groups': list(self._fallback_groups),
            'singleton_groups': torch.nonzero(sizes == 1).flatten().tolist(),
            'singleton_rule': 'weight one; subtract reference activity before scaling',
            'empty_groups': torch.nonzero(sizes == 0).flatten().tolist(),
            'reference_rate_float32': reference,
            'output_scale_inverse_reference': 1.0 / reference,
            'weight_dtype': str(weights.dtype),
            'weight_sha256': hashlib.sha256(weights.numpy().tobytes()).hexdigest(),
            'weight_sha256_float32': hashlib.sha256(weights.to(torch.float32).numpy().tobytes()).hexdigest(),
            'groups_sha256_int64': hashlib.sha256(groups.numpy().tobytes()).hexdigest(),
            'nonsingleton_max_abs_group_weight_sum_float32': float(sums32[nonsingleton].abs().max()) if bool(nonsingleton.any()) else 0.0,
            'nonsingleton_max_abs_group_weight_sum_float64': float(sums64[nonsingleton].abs().max()) if bool(nonsingleton.any()) else 0.0,
            'active_group_weight_l2_min_float32': float(norms32[active].min()),
            'active_group_weight_l2_max_float32': float(norms32[active].max()),
            'limits': [
                'Arbitrary fixed engineering projection, not a biological output wiring reconstruction.',
                'Sensory-input neuron activity is included; graph dependence requires separate ablation.',
                'No raw-observation bypass; input must be neuron activity.',
                'GPU and CPU independent construction can differ by reduction-order rounding; final controls share these exact stored CPU weight bytes.'
            ]
        }

    def extras(self) -> dict:
        """Alias used when assembling a model manifest."""
        return self.metadata()
