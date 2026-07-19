"""
Funções de perda v2 — variantes para melhorar detecção da classe minoritária (fogo).

- DiceLoss            : igual à v1
- FocalLoss           : penaliza mais os pixels difíceis (fogo ativo)
- FocalDiceLoss       : Focal + Dice  (principal candidata)
- WeightedBCEDiceLoss : BCE ponderada pelo desbalanceamento + Dice
- BCEDiceLoss         : idêntica à v1 (alpha configurável)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits).view(-1)
        targets = targets.view(-1)
        intersection = (probs * targets).sum()
        return 1.0 - (2.0 * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)


class FocalLoss(nn.Module):
    """
    Focal Loss — reduz o peso dos pixels fáceis (não-fogo abundante)
    e concentra o aprendizado nos pixels difíceis (fogo raro).
    FL(p) = -(1 - pt)^gamma * log(pt)
    """
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        probs  = torch.sigmoid(logits)
        # pt: probabilidade atribuída à classe correta
        pt     = probs * targets + (1.0 - probs) * (1.0 - targets)
        weight = (1.0 - pt) ** self.gamma
        bce    = F.binary_cross_entropy(probs, targets, reduction='none')
        return (weight * bce).mean()


class FocalDiceLoss(nn.Module):
    """Focal Loss + Dice Loss — recomendada para classes muito desbalanceadas."""
    def __init__(self, alpha: float = 0.5, gamma: float = 2.0, smooth: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.focal = FocalLoss(gamma=gamma)
        self.dice  = DiceLoss(smooth=smooth)

    def forward(self, logits, targets):
        return self.alpha * self.focal(logits, targets) + (1.0 - self.alpha) * self.dice(logits, targets)


class WeightedBCEDiceLoss(nn.Module):
    """
    BCE com peso para pixels de fogo (pos_weight) + Dice.
    pos_weight = razão negativo/positivo ≈ 9 para este dataset.
    """
    def __init__(self, alpha: float = 0.5, pos_weight: float = 9.0, smooth: float = 1.0):
        super().__init__()
        self.alpha      = alpha
        self.pos_weight = pos_weight
        self.dice       = DiceLoss(smooth=smooth)

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        # BCE manual ponderada — compatível com DirectML
        bce = -(self.pos_weight * targets * torch.log(probs + 1e-8)
                + (1.0 - targets) * torch.log(1.0 - probs + 1e-8))
        bce_loss  = bce.mean()
        dice_loss = self.dice(logits, targets)
        return self.alpha * bce_loss + (1.0 - self.alpha) * dice_loss


class BCEDiceLoss(nn.Module):
    """Idêntica à v1 — mantida para comparação baseline."""
    def __init__(self, alpha: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.dice  = DiceLoss(smooth=smooth)

    def forward(self, logits, targets):
        probs     = torch.sigmoid(logits)
        bce_loss  = F.binary_cross_entropy(probs, targets)
        dice_loss = self.dice(logits, targets)
        return self.alpha * bce_loss + (1.0 - self.alpha) * dice_loss


LOSSES = {
    'bce_dice'          : lambda alpha: BCEDiceLoss(alpha=alpha),
    'focal_dice'        : lambda alpha: FocalDiceLoss(alpha=alpha, gamma=2.0),
    'weighted_bce_dice' : lambda alpha: WeightedBCEDiceLoss(alpha=alpha, pos_weight=9.0),
}
