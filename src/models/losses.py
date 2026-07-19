"""
Funções de perda para segmentação semântica com classes desbalanceadas.

- DiceLoss      : maximiza sobreposição entre predição e máscara real
- BCEDiceLoss   : combinação BCE + Dice (padrão em segmentação médica/remota)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs   = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """
    Loss combinada: alpha * BCE + (1 - alpha) * Dice

    BCE trata cada pixel independentemente e converge rápido.
    Dice otimiza diretamente o F1-Score, essencial para classes desbalanceadas.

    Nota: implementação manual do BCE via sigmoid + binary_cross_entropy
    para evitar o operador log_sigmoid_forward não suportado pelo DirectML.
    """

    def __init__(self, alpha: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.dice  = DiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # BCE via sigmoid explícito — compatível com DirectML
        probs    = torch.sigmoid(logits)
        bce_loss = F.binary_cross_entropy(probs, targets)

        dice_loss = self.dice(logits, targets)
        return self.alpha * bce_loss + (1.0 - self.alpha) * dice_loss
