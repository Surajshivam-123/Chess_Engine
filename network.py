"""
network.py -- policy/value neural network written from scratch in NumPy,
including hand-derived backpropagation and the Adam optimiser.

Architecture (all dense layers)
-------------------------------
    x (INPUT_SIZE)
      -> W1,b1 -> ReLU -> h1 (hidden)
      -> W2,b2 -> ReLU -> h2 (hidden)          <- shared trunk
          |-> Wp,bp                -> logits (POLICY_SIZE) -> masked softmax -> policy
          |-> Wv1,bv1 -> ReLU -> a -> Wv2,bv2 -> tanh      -> value in [-1, 1]

Loss (per sample, averaged over the batch)
------------------------------------------
    L = -sum_i pi_i * log p_i          policy cross-entropy vs MCTS visit distribution
        + value_weight * (z - v)^2     value MSE vs game outcome
        + 0.5 * l2 * sum(W^2)          weight decay (weights only, not biases)

Backprop shortcuts used below
-----------------------------
  * softmax + cross-entropy:   dL/dlogits = p - pi
  * tanh:                      d tanh(u)/du = 1 - tanh(u)^2
  * ReLU:                      gradient passes where the pre-activation > 0
"""
import numpy as np
from encoding import INPUT_SIZE, POLICY_SIZE, encode_state_flat, legal_move_indices

WEIGHT_NAMES = ("W1", "W2", "Wp", "Wv1", "Wv2")
PARAM_NAMES = ("W1", "b1", "W2", "b2", "Wp", "bp", "Wv1", "bv1", "Wv2", "bv2")


def masked_softmax_batch(logits, mask):
    """Row-wise softmax over legal entries only. Every row needs >= 1 legal move."""
    z = np.where(mask, logits, -np.inf)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class PolicyValueNet:
    def __init__(self, input_size=INPUT_SIZE, hidden=256, policy_size=POLICY_SIZE,
                 value_hidden=64, dtype=np.float32, seed=0):
        self.dtype = dtype
        rng = np.random.RandomState(seed)

        def he(fan_in, fan_out):             # He init suits ReLU layers
            return (rng.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)).astype(dtype)

        self.p = {
            "W1": he(input_size, hidden), "b1": np.zeros(hidden, dtype),
            "W2": he(hidden, hidden), "b2": np.zeros(hidden, dtype),
            "Wp": (he(hidden, policy_size) * 0.1), "bp": np.zeros(policy_size, dtype),
            "Wv1": he(hidden, value_hidden), "bv1": np.zeros(value_hidden, dtype),
            "Wv2": he(value_hidden, 1) * 0.1, "bv2": np.zeros(1, dtype),
        }
        # Adam state
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    # ------------------------------------------------------------------ forward
    def forward(self, x, cache=False):
        """x: (B, input_size). Returns logits (B, policy_size), value (B,)."""
        p = self.p
        x = x.astype(self.dtype, copy=False)
        h1 = np.maximum(0, x @ p["W1"] + p["b1"])
        h2 = np.maximum(0, h1 @ p["W2"] + p["b2"])
        logits = h2 @ p["Wp"] + p["bp"]
        a = np.maximum(0, h2 @ p["Wv1"] + p["bv1"])
        v = np.tanh(a @ p["Wv2"] + p["bv2"])[:, 0]
        if cache:
            return logits, v, (x, h1, h2, a)
        return logits, v

    # --------------------------------------------------------------------- loss
    def loss(self, x, mask, pi, z, value_weight=1.0, l2=0.0):
        logits, v = self.forward(x)
        return self._loss_from_outputs(logits, v, mask, pi, z, value_weight, l2)[0]

    def _loss_from_outputs(self, logits, v, mask, pi, z, value_weight, l2):
        zl = np.where(mask, logits, -np.inf)
        zl = zl - zl.max(axis=1, keepdims=True)
        logp = zl - np.log(np.exp(zl).sum(axis=1, keepdims=True))   # -inf where illegal
        policy_loss = -(pi * np.where(pi > 0, logp, 0.0)).sum(axis=1).mean()
        value_loss = ((z - v) ** 2).mean()
        reg = 0.5 * l2 * sum((self.p[k].astype(np.float64) ** 2).sum() for k in WEIGHT_NAMES)
        return policy_loss + value_weight * value_loss + reg, policy_loss, value_loss

    # ----------------------------------------------------------------- backward
    def gradients(self, x, mask, pi, z, value_weight=1.0, l2=0.0):
        """Returns (total_loss, policy_loss, value_loss, grads dict)."""
        p = self.p
        B = x.shape[0]
        logits, v, (x, h1, h2, a) = self.forward(x, cache=True)
        total, pl, vl = self._loss_from_outputs(logits, v, mask, pi, z, value_weight, l2)

        probs = masked_softmax_batch(logits, mask)
        dlogits = ((probs - pi) / B).astype(self.dtype)          # softmax + CE

        # value head
        dv = value_weight * 2.0 * (v - z) / B                    # dL/dv
        d_u = (dv * (1.0 - v ** 2))[:, None].astype(self.dtype)  # through tanh
        g = {}
        g["Wv2"] = a.T @ d_u
        g["bv2"] = d_u.sum(axis=0)
        da = (d_u @ p["Wv2"].T) * (a > 0)                        # through ReLU
        g["Wv1"] = h2.T @ da
        g["bv1"] = da.sum(axis=0)

        # policy head
        g["Wp"] = h2.T @ dlogits
        g["bp"] = dlogits.sum(axis=0)

        # shared trunk: both heads feed gradient into h2
        dh2 = dlogits @ p["Wp"].T + da @ p["Wv1"].T
        d2 = dh2 * (h2 > 0)
        g["W2"] = h1.T @ d2
        g["b2"] = d2.sum(axis=0)
        dh1 = d2 @ p["W2"].T
        d1 = dh1 * (h1 > 0)
        g["W1"] = x.T @ d1
        g["b1"] = d1.sum(axis=0)

        if l2:
            for k in WEIGHT_NAMES:
                g[k] = g[k] + l2 * p[k]
        return total, pl, vl, g

    # ---------------------------------------------------------------- optimiser
    def adam_step(self, grads, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for k in PARAM_NAMES:
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * grads[k]
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - beta1 ** self.t)
            v_hat = self.v[k] / (1 - beta2 ** self.t)
            self.p[k] -= (lr * m_hat / (np.sqrt(v_hat) + eps)).astype(self.dtype)

    def train_step(self, x, mask, pi, z, lr=1e-3, value_weight=1.0, l2=1e-4):
        total, pl, vl, g = self.gradients(x, mask, pi, z, value_weight, l2)
        self.adam_step(g, lr)
        return total, pl, vl

    # ---------------------------------------------------------------- inference
    def predict_board(self, board):
        """
        Convenience for MCTS: returns (priors, value) where priors is a float array
        aligned with board.legal_moves() and sums to 1; value is for the side to move.
        """
        idx = legal_move_indices(board)
        x = encode_state_flat(board)[None, :]
        logits, v = self.forward(x)
        l = logits[0, idx].astype(np.float64)
        e = np.exp(l - l.max())
        return e / e.sum(), float(v[0])

    # --------------------------------------------------------------- save / load
    def save(self, path):
        np.savez(path, t=self.t, **{"p_" + k: v for k, v in self.p.items()},
                 **{"m_" + k: v for k, v in self.m.items()},
                 **{"v_" + k: v for k, v in self.v.items()})

    def load(self, path):
        d = np.load(path)
        for k in PARAM_NAMES:
            self.p[k] = d["p_" + k].astype(self.dtype)
            self.m[k] = d["m_" + k].astype(self.dtype)
            self.v[k] = d["v_" + k].astype(self.dtype)
        self.t = int(d["t"])

    def copy(self):
        n = PolicyValueNet.__new__(PolicyValueNet)
        n.dtype = self.dtype
        n.p = {k: v.copy() for k, v in self.p.items()}
        n.m = {k: v.copy() for k, v in self.m.items()}
        n.v = {k: v.copy() for k, v in self.v.items()}
        n.t = self.t
        return n