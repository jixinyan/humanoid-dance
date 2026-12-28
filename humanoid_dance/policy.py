"""A trained SuperMimic policy as plain NumPy: two small networks and the controller settings they were trained with.

The encoder turns the upcoming half second or so of reference motion into 32 numbers, the decoder turns those and the
robot's own state into joint targets. `training/export_policy.py` writes the weights.
"""

import json
from pathlib import Path

import numpy as np
from scipy.special import erf


class Mlp:
    """Linear layers with LayerNorm and GELU between them, inputs standardised first."""

    def __init__(self, weights, prefix):
        self.mean, self.scale = weights[f"{prefix}.mean"], weights[f"{prefix}.scale"]
        self.layers = []
        while f"{prefix}.{len(self.layers)}.weight" in weights:
            name = f"{prefix}.{len(self.layers)}"
            self.layers.append({k: weights.get(f"{name}.{k}") for k in ("weight", "bias", "norm_weight", "norm_bias")})

    def forward(self, x):
        for layer in self.layers:
            x = layer["weight"] @ x + layer["bias"]
            if layer["norm_weight"] is not None:
                x = (x - x.mean()) / np.sqrt(x.var() + 1e-5) * layer["norm_weight"] + layer["norm_bias"]
                x = 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
        return x


class Policy:
    def __init__(self, weights_path, controller_path):
        with np.load(weights_path) as z:
            weights = {k: z[k].astype(np.float32) for k in z.files}
        self.controller = json.loads(Path(controller_path).read_text())
        self.encoder, self.decoder = Mlp(weights, "encoder"), Mlp(weights, "decoder")
        self.goal_size, self.state_size = len(self.encoder.mean), len(self.decoder.mean)

    def __call__(self, state, goal):
        goal = (goal.astype(np.float32) - self.encoder.mean) / self.encoder.scale
        state = (state.astype(np.float32) - self.decoder.mean) / self.decoder.scale
        return self.decoder.forward(np.concatenate([np.tanh(self.encoder.forward(goal)), state])).astype(float)
