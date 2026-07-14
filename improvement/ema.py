"""Exponential moving average of model weights (Improvement F).

Keeps a shadow copy of the model whose parameters are an exponentially
weighted average of the training trajectory. EMA weights generalize better
than the last (or even best-epoch) raw weights, especially late in a cosine
schedule where the raw weights oscillate around a minimum.

Usage inside a training loop::

    ema = ModelEMA(model, decay=0.999)
    for x, y in loader:
        ...
        opt.step()
        ema.update(model)          # after every optimizer step
    validate(ema.module)           # evaluate / checkpoint the EMA weights

How to run
----------
Not executed directly; enabled in ``improvement.train_improved`` via
``--ema-decay 0.999`` (0 disables).
"""

import copy

import torch


class ModelEMA:
    """Shadow model tracking an exponential moving average of parameters.

    Parameters
    ----------
    model : nn.Module
        The live training model. A deep copy is taken at construction.
    decay : float
        Per-update decay. With ~350 steps/epoch, 0.999 averages over roughly
        the last 3 epochs; use 0.9995-0.9999 for longer runs.
    warmup_steps : int
        Ramp the effective decay from 0 to ``decay`` over this many updates
        so early (random-ish) weights wash out quickly.
    """

    def __init__(self, model, decay=0.999, warmup_steps=500):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.warmup_steps = max(1, warmup_steps)
        self.updates = 0

    def _effective_decay(self):
        # Linear ramp: behaves like a plain average early on, EMA later.
        return self.decay * min(1.0, self.updates / self.warmup_steps)

    @torch.no_grad()
    def update(self, model):
        """Blend the live model's parameters and buffers into the shadow."""
        self.updates += 1
        d = self._effective_decay()
        shadow = dict(self.module.state_dict())
        for name, value in model.state_dict().items():
            s = shadow[name]
            if value.dtype.is_floating_point:
                s.mul_(d).add_(value.detach().to(s.device), alpha=1.0 - d)
            else:  # int buffers (e.g. num_batches_tracked): copy through
                s.copy_(value)

    def state_dict(self):
        return self.module.state_dict()
