"""Whole-brain shared-parameter rate and point-LIF resource models.

Fixed signed count-normalized connectivity; shared pre/post gains are factored
outside SpMM. Thus gradients reach every shared gain without E trainable weights.
No biological activity or real-task accuracy claims are made by this benchmark.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class FixedSpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, rowptr, col, values, trowptr, tcol, tvalues):
        ctx.save_for_backward(trowptr, tcol, tvalues)
        n = h.shape[0]
        a = torch.sparse_csr_tensor(rowptr, col, values, size=(n, n), device=h.device)
        return torch.sparse.mm(a, h.contiguous())

    @staticmethod
    def backward(ctx, grad_output):
        rp, col, val = ctx.saved_tensors
        n = grad_output.shape[0]
        at = torch.sparse_csr_tensor(rp, col, val, size=(n, n), device=grad_output.device)
        return torch.sparse.mm(at, grad_output.contiguous()), None, None, None, None, None, None


class SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return g / (1 + x.abs()).square()


def invsoftplus(x):
    return math.log(math.expm1(x))


class WholeBrain(nn.Module):
    def __init__(self, graph, mode='rate', features=32, outputs=4, microsteps=4,
                 checkpoint_tokens=0, input_amplitude=None):
        super().__init__()
        self.mode, self.microsteps = mode, microsteps
        self.checkpoint_tokens = checkpoint_tokens
        self.n = len(graph['groups'])
        self.ngroups = int(np.max(graph['groups'])) + 1
        self.dense_reference = False
        self.capture_activity = False
        for name in ['rowptr', 'col', 'values', 'trowptr', 'tcol', 'tvalues', 'groups', 'inputs']:
            kind = torch.float32 if name in ('values', 'tvalues') else torch.int64
            self.register_buffer(name, torch.as_tensor(graph[name], dtype=kind))
        self.register_buffer('group_sizes', torch.bincount(self.groups, minlength=self.ngroups).float().clamp_min(1))
        # Fixed routes have no learned N x features matrix. Only input neurons are driven.
        self.register_buffer('routes', torch.arange(len(self.inputs)) % features)
        self.adapter = nn.Linear(features, features)
        self.pre_gain_raw = nn.Parameter(torch.full((self.ngroups,), invsoftplus(.1)))
        self.post_gain_raw = nn.Parameter(torch.zeros(self.ngroups))
        self.tau_mem_raw = nn.Parameter(torch.full((self.ngroups,), invsoftplus(20.0)))
        self.tau_syn_raw = nn.Parameter(torch.full((self.ngroups,), invsoftplus(5.0)))
        self.bias = nn.Parameter(torch.full((self.ngroups,), -4.0 if mode == 'rate' else 0.0))
        self.readout = nn.Sequential(nn.Linear(self.ngroups, 64), nn.SiLU(), nn.Linear(64, outputs))
        self.input_amplitude = input_amplitude if input_amplitude is not None else (1.0 if mode == 'rate' else 60.0)

    def sparse(self, h):
        if self.dense_reference:
            a = torch.sparse_csr_tensor(self.rowptr, self.col, self.values, size=(self.n, self.n)).to_dense()
            return a @ h
        return FixedSpMM.apply(h, self.rowptr, self.col, self.values, self.trowptr, self.tcol, self.tvalues)

    def constants(self):
        pre = F.softplus(self.pre_gain_raw)[self.groups, None]
        # Zero raw post gain means a gain of 1, with a positive parameterization.
        post = (F.softplus(self.post_gain_raw) / math.log(2))[self.groups, None]
        lm = torch.exp(-1.0 / F.softplus(self.tau_mem_raw).clamp_min(1.0))[self.groups, None]
        beta = torch.exp(-1.0 / F.softplus(self.tau_syn_raw).clamp_min(1.0))[self.groups, None]
        bias = self.bias[self.groups, None]
        return pre, post, lm, beta, bias

    def advance(self, state, tokens, const):
        pre, post, lm, beta, bias = const
        encoded = self.adapter(tokens)
        if self.mode == 'rate':
            v, q = state
            for t in range(tokens.shape[1]):
                inp = v.new_zeros(v.shape).index_copy(0, self.inputs,
                       encoded[:, t, self.routes].T * self.input_amplitude)
                for _ in range(self.microsteps):
                    r = F.softplus(v)
                    recurrence = post * self.sparse(pre * q)
                    q_new = beta * q + (1-beta) * r
                    v = lm * v + (1-lm) * (bias + inp + recurrence)
                    q = q_new
            return v, q
        v, current, spike, refractory = state
        for t in range(tokens.shape[1]):
            inp = v.new_zeros(v.shape).index_copy(0, self.inputs,
                       encoded[:, t, self.routes].T * self.input_amplitude)
            for _ in range(self.microsteps):
                recurrent = post * self.sparse(pre * spike)
                current = beta * current + (1-beta) * recurrent
                voltage = lm * v + (1-lm) * (current + inp + bias)
                ready = (refractory <= 0).to(v.dtype)
                voltage = voltage * ready
                spike = SurrogateSpike.apply(voltage - 1.0) * ready
                if self.capture_activity:
                    self.spikes_in_window = self.spikes_in_window + spike.detach().sum()
                # Refractory/reset decisions are not differentiated.
                v = voltage * (1-spike.detach())
                refractory = torch.where(spike.detach() > 0, 2.0, (refractory-1).clamp_min(0))
        return v, current, spike, refractory

    def pooled(self, features):
        if hasattr(self, 'differential_pool'):
            return self.differential_pool(features)
        p = features.new_zeros((self.ngroups, features.shape[1]))
        p.index_add_(0, self.groups, features)
        return (p / self.group_sizes[:, None]).T

    def forward(self, x, diagnostics=False):
        if self.capture_activity:
            self.spikes_in_window=x.new_zeros(())
        const = self.constants()
        shape = (self.n, x.shape[0])
        if self.mode == 'rate':
            v = x.new_full(shape, -4.0)
            q = F.softplus(v)
            state = (v, q)
            # Same fixed no-input warm-up in all runs; gradients remain connected.
            for _ in range(8):
                pre, post, lm, beta, bias = const
                v, q = state
                recurrence = post * self.sparse(pre*q)
                state = (lm*v+(1-lm)*(bias+recurrence), beta*q+(1-beta)*F.softplus(v))
        else:
            state = tuple(x.new_zeros(shape) for _ in range(4))
        chunk = self.checkpoint_tokens
        if chunk and self.training and torch.is_grad_enabled():
            for start in range(0, x.shape[1], chunk):
                state = checkpoint(lambda *args: self.advance(args[:-1], args[-1], const),
                                   *state, x[:,start:start+chunk], use_reentrant=False)
        else:
            state = self.advance(state, x, const)
        activity = F.softplus(state[0]) if self.mode == 'rate' else state[2]
        logits = self.readout(self.pooled(activity))
        if diagnostics:
            return logits, {'finite_state': bool(all(torch.isfinite(s).all() for s in state)),
                            'final_activity_mean': float(activity.detach().mean()),
                            'final_activity_nonzero_fraction': float((activity.detach()>0).float().mean()),
                            'final_voltage_abs_max': float(state[0].detach().abs().max())}
        return logits
