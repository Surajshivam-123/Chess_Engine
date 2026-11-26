# =============================================================================
# Cell 4: Neural Network Architecture (PyTorch GPU + NumPy Fallback)
# =============================================================================
# Purpose:
#   Implements the AlphaZero dual-head Convolutional Residual Network (ResNet).
#
# Architecture Breakdown:
#   1. Shared Trunk:
#      - Initial 3x3 Convolution (18 input planes -> 64 feature channels) + BatchNorm + ReLU.
#      - Stack of Residual Blocks: Each block consists of 2 Conv layers with skip connections
#        (x + F(x)) to preserve gradient flow and prevent degradation.
#   2. Policy Head:
#      - 1x1 Conv (reducing channels to 32) + BatchNorm + ReLU.
#      - Dense projection to 4,168 logits representing move probabilities.
#      - Legality masking ensures only legal moves receive probability mass.
#   3. Value Head:
#      - 1x1 Conv (reducing channels to 16) + BatchNorm + ReLU.
#      - Fully connected hidden layer (64 units) + ReLU.
#      - Dense projection to 1 scalar with tanh activation -> output in [-1, +1].
# =============================================================================

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from chess_rl.encoder import NUM_PLANES, POLICY_SIZE, encode_state, legal_move_indices

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class ResBlock(nn.Module):
    """
    Standard Residual Block with two 3x3 convolutional layers,
    Batch Normalization, and an identity skip connection.
    """
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual  # Skip connection
        return F.relu(out)

class ChessResNet(nn.Module):
    """
    Multi-head AlphaZero ResNet predicting:
      1. Move policy priors P(s, a) over 4,168 actions
      2. Scalar position value v(s) in [-1, +1]
      3. Categorical Win-Draw-Loss (WDL) probabilities (p_W, p_D, p_L)
      4. Auxiliary Dense Heads: Material delta and spatial Threat heatmap
    """
    def __init__(self, in_channels=18, channels=64, num_blocks=4, policy_size=POLICY_SIZE):
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks

        # Initial Convolutional Trunk
        self.conv_in = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(channels)

        # Stack of Residual Blocks
        self.blocks = nn.ModuleList([ResBlock(channels) for _ in range(num_blocks)])

        # Policy Head (Outputs distribution over all 4,168 actions)
        self.policy_conv = nn.Conv2d(channels, 32, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * 8 * 8, policy_size)

        # Value Head (Outputs expected game outcome in [-1, +1])
        self.value_conv = nn.Conv2d(channels, 16, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(16)
        self.value_fc1 = nn.Linear(16 * 8 * 8, 64)
        self.value_fc2 = nn.Linear(64, 1)

        # Research Gap 1: Categorical WDL Head (Win, Draw, Loss logits)
        self.wdl_fc = nn.Linear(64, 3)

        # Research Gap 3: Auxiliary Head 1 - Material Balance Prediction
        self.aux_mat_fc = nn.Linear(64, 1)

        # Research Gap 3: Auxiliary Head 2 - Spatial 8x8 Threat Map (pieces under attack)
        self.aux_threat_conv = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, x, return_aux=False):
        # Shared Residual Trunk
        h = F.relu(self.bn_in(self.conv_in(x)))
        for block in self.blocks:
            h = block(h)

        # Policy Head forward
        p = F.relu(self.policy_bn(self.policy_conv(h)))
        p = p.flatten(start_dim=1)
        logits = self.policy_fc(p)

        # Value Head forward
        v = F.relu(self.value_bn(self.value_conv(h)))
        v = v.flatten(start_dim=1)
        v_feat = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v_feat)).squeeze(-1)

        if not return_aux:
            return logits, value

        # WDL Head (3 logits: Win, Draw, Loss)
        wdl_logits = self.wdl_fc(v_feat)

        # Auxiliary Material Head
        pred_mat = torch.tanh(self.aux_mat_fc(v_feat)).squeeze(-1)

        # Auxiliary Threat Map (Sigmoid activation for square attack probabilities)
        pred_threat = torch.sigmoid(self.aux_threat_conv(h)).squeeze(1)

        return logits, value, wdl_logits, pred_mat, pred_threat

    def extract_layer_representations(self, x):
        """
        Extracts intermediate layer activations for linear concept probing.
        Returns a dict of tensors: {'trunk_in', 'block_1', 'block_2', 'block_3', 'block_4'}.
        """
        activations = {}
        h0 = F.relu(self.bn_in(self.conv_in(x)))
        activations["trunk_in"] = h0
        h = h0
        for i, block in enumerate(self.blocks):
            h = block(h)
            activations[f"block_{i+1}"] = h
        return activations

class TorchPolicyValueNet:
    """
    High-level wrapper managing PyTorch model inference, GPU placement,
    and batched training steps with Adam optimizer.
    """
    def __init__(self, channels=64, num_blocks=4, lr=1e-3, device=DEVICE):
        self.device = device
        self.has_wdl_head = True
        self.model = ChessResNet(in_channels=NUM_PLANES, channels=channels,
                                num_blocks=num_blocks, policy_size=POLICY_SIZE).to(self.device)
        # Adam optimizer with L2 weight decay for regularization
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)

    def predict_board(self, board, return_wdl=False):
        """
        Evaluates a single board position on GPU.
        
        Returns:
            priors (np.ndarray): Normalized probability distribution over legal moves.
            v (float): Position evaluation in [-1, +1] from mover's perspective.
            (optional if return_wdl=True) wdl (dict): {'win': p, 'draw': p, 'loss': p}
        """
        self.model.eval()
        x = encode_state(board)
        x_t = torch.from_numpy(x).unsqueeze(0).to(self.device)
        idx = legal_move_indices(board)

        with torch.no_grad():
            logits, val, wdl_logits, pred_mat, pred_threat = self.model(x_t, return_aux=True)
            if not idx:
                priors = np.zeros(0, dtype=np.float64)
            else:
                # Extract logits for legal moves and apply softmax
                logits_sub = logits[0, idx].cpu().numpy().astype(np.float64)
                e = np.exp(logits_sub - logits_sub.max())
                sum_e = e.sum()
                priors = e / sum_e if sum_e > 0 else np.ones(len(idx), dtype=np.float64) / len(idx)
            v = float(val[0].cpu().item())

            wdl_probs = F.softmax(wdl_logits[0], dim=-1).cpu().numpy().astype(np.float64)
            wdl_dict = {
                "win": float(wdl_probs[0]),
                "draw": float(wdl_probs[1]),
                "loss": float(wdl_probs[2])
            }

        if return_wdl:
            return priors, v, wdl_dict
        return priors, v

    def train_step(self, x_batch, mask_batch, pi_batch, z_batch, lr=None,
                   wdl_batch=None, mat_batch=None, threat_batch=None,
                   lambda_wdl=0.5, lambda_mat=0.2, lambda_threat=0.1):
        """
        Executes one minibatch gradient descent update on GPU with multi-task loss.
        
        Loss = CrossEntropy(pi, p) + MSE(z, v) + lambda_wdl * CE(wdl_target, wdl_pred)
               + lambda_mat * MSE(mat_target, mat_pred) + lambda_threat * BCE(threat_target, threat_pred)
        """
        self.model.train()
        if lr is not None:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

        # Asynchronously transfer training tensors to GPU VRAM
        x_t = torch.from_numpy(x_batch).to(self.device)
        mask_t = torch.from_numpy(mask_batch).to(self.device)
        pi_t = torch.from_numpy(pi_batch).to(self.device)
        z_t = torch.from_numpy(z_batch).to(self.device)

        self.optimizer.zero_grad()
        logits, val, wdl_logits, pred_mat, pred_threat = self.model(x_t, return_aux=True)

        # Policy Loss: Masked Softmax Cross-Entropy over legal moves
        masked_logits = torch.where(mask_t, logits, torch.tensor(-1e9, device=self.device))
        log_probs = F.log_softmax(masked_logits, dim=-1)
        policy_loss = -(pi_t * log_probs).sum(dim=-1).mean()

        # Value Loss: Mean Squared Error against final game outcome
        value_loss = F.mse_loss(val, z_t)

        # Research Gap 1: Categorical WDL Cross-Entropy Loss
        if wdl_batch is not None:
            wdl_t = torch.from_numpy(wdl_batch).to(self.device)
        else:
            # Construct smooth WDL targets from z_t:
            z_clamped = torch.clamp(z_t, -1.0, 1.0)
            win_target = torch.clamp(z_clamped, min=0.0)
            loss_target = torch.clamp(-z_clamped, min=0.0)
            draw_target = torch.clamp(1.0 - (win_target + loss_target), min=0.0)
            wdl_t = torch.stack([win_target, draw_target, loss_target], dim=-1)
        wdl_log_probs = F.log_softmax(wdl_logits, dim=-1)
        wdl_loss = -(wdl_t * wdl_log_probs).sum(dim=-1).mean()

        # Research Gap 3: Auxiliary Dense Heads (Material & Threat Map)
        mat_loss = torch.tensor(0.0, device=self.device)
        if mat_batch is not None:
            mat_t = torch.from_numpy(mat_batch).to(self.device)
            mat_loss = F.mse_loss(pred_mat, mat_t)

        threat_loss = torch.tensor(0.0, device=self.device)
        if threat_batch is not None:
            threat_t = torch.from_numpy(threat_batch).to(self.device)
            threat_loss = F.binary_cross_entropy(pred_threat, threat_t)

        # Combined multi-task objective function
        total_loss = (policy_loss + value_loss +
                      (lambda_wdl * wdl_loss) +
                      (lambda_mat * mat_loss) +
                      (lambda_threat * threat_loss))
        total_loss.backward()
        self.optimizer.step()

        return total_loss.item(), policy_loss.item(), value_loss.item()

    def save(self, path):
        """Saves network weights to disk."""
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        """Loads network weights from disk with backward compatibility for legacy checkpoints."""
        state_dict = torch.load(path, map_location=self.device)
        if isinstance(state_dict, dict):
            if "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            elif "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
        model_dict = self.model.state_dict()
        filtered_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        self.has_wdl_head = any("wdl_fc" in k for k in filtered_dict)
        model_dict.update(filtered_dict)
        self.model.load_state_dict(model_dict)


if __name__ == "__main__":
    from chess_rl.engine import Board, move_to_uci
    board = Board()
    net = TorchPolicyValueNet(channels=64, num_blocks=4, device=DEVICE)
    print(f"Instantiated PyTorch ResNet on: {DEVICE}")

    priors, v = net.predict_board(board)
    print(f"Initial Position Value: {v:.4f}")
    print(f"Top 3 moves prior probs: {sorted(zip([move_to_uci(m) for m in board.legal_moves()], priors), key=lambda x: -x[1])[:3]}")

