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
    Dual-head AlphaZero ResNet predicting move policy priors and position value.
    """
    def __init__(self, in_channels=18, channels=64, num_blocks=4, policy_size=POLICY_SIZE):
        super().__init__()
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

    def forward(self, x):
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
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)

        return logits, value

class TorchPolicyValueNet:
    """
    High-level wrapper managing PyTorch model inference, GPU placement,
    and batched training steps with Adam optimizer.
    """
    def __init__(self, channels=64, num_blocks=4, lr=1e-3, device=DEVICE):
        self.device = device
        self.model = ChessResNet(in_channels=NUM_PLANES, channels=channels,
                                num_blocks=num_blocks, policy_size=POLICY_SIZE).to(self.device)
        # Adam optimizer with L2 weight decay for regularization
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)

    def predict_board(self, board):
        """
        Evaluates a single board position on GPU.
        
        Returns:
            priors (np.ndarray): Normalized probability distribution over legal moves.
            v (float): Position evaluation in [-1, +1] from mover's perspective.
        """
        self.model.eval()
        x = encode_state(board)
        x_t = torch.from_numpy(x).unsqueeze(0).to(self.device)
        idx = legal_move_indices(board)

        with torch.no_grad():
            logits, val = self.model(x_t)
            # Extract logits for legal moves and apply softmax
            logits_sub = logits[0, idx].cpu().numpy().astype(np.float64)
            e = np.exp(logits_sub - logits_sub.max())
            priors = e / e.sum()
            v = float(val[0].cpu().item())
        return priors, v

    def train_step(self, x_batch, mask_batch, pi_batch, z_batch, lr=None):
        """
        Executes one minibatch gradient descent update on GPU.
        
        Loss = CrossEntropy(pi_target, p_pred) + MSE(z_target, v_pred)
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
        logits, val = self.model(x_t)

        # Policy Loss: Masked Softmax Cross-Entropy over legal moves
        masked_logits = torch.where(mask_t, logits, torch.tensor(-1e9, device=self.device))
        log_probs = F.log_softmax(masked_logits, dim=-1)
        policy_loss = -(pi_t * log_probs).sum(dim=-1).mean()

        # Value Loss: Mean Squared Error against final game outcome
        value_loss = F.mse_loss(val, z_t)

        # Combined AlphaZero objective function
        total_loss = policy_loss + value_loss
        total_loss.backward()
        self.optimizer.step()

        return total_loss.item(), policy_loss.item(), value_loss.item()

    def save(self, path):
        """Saves network weights to disk."""
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        """Loads network weights from disk."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))


if __name__ == "__main__":
    from chess_rl.engine import Board, move_to_uci
    board = Board()
    net = TorchPolicyValueNet(channels=64, num_blocks=4, device=DEVICE)
    print(f"Instantiated PyTorch ResNet on: {DEVICE}")

    priors, v = net.predict_board(board)
    print(f"Initial Position Value: {v:.4f}")
    print(f"Top 3 moves prior probs: {sorted(zip([move_to_uci(m) for m in board.legal_moves()], priors), key=lambda x: -x[1])[:3]}")

