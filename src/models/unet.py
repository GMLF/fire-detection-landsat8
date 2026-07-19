"""
U-Net para segmentação semântica de imagens multiespectrais Landsat-8.

Arquitetura original: Ronneberger, Fischer e Brox (2015).
Adaptada para entrada multiespectral (10 bandas) e saída binária.

  Encoder : 4 níveis de downsampling (MaxPool2d)
  Decoder : 4 níveis de upsampling  (ConvTranspose2d) com skip connections
  Entrada : (B, 10, 256, 256)
  Saída   : (B,  1, 256, 256)  — logit por pixel
"""

import time
import logging
import torch
import torch.nn as nn

log = logging.getLogger(__name__)


# ── Blocos ────────────────────────────────────────────────────────────────────

class DoubleConv(nn.Module):
    """(Conv2d → BN → ReLU) × 2  — bloco base da U-Net."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """MaxPool2d → DoubleConv."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch),
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """ConvTranspose2d (upsample) → concat skip → DoubleConv."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# ── U-Net ─────────────────────────────────────────────────────────────────────

class UNet(nn.Module):
    """
    Parâmetros
    ----------
    in_channels  : número de bandas de entrada (10 para Landsat-8)
    base_filters : filtros no primeiro bloco (dobra a cada nível)
                   Valores testados no TCC: 16, 32, 64
    """

    def __init__(self, in_channels: int = 10, base_filters: int = 64):
        super().__init__()
        f = base_filters

        # ── Encoder ──────────────────────────────────────────────────────────
        self.inc  = DoubleConv(in_channels, f)      # 256×256 → f
        self.down1 = Down(f,      f * 2)            # 128×128 → 2f
        self.down2 = Down(f * 2,  f * 4)            # 64×64   → 4f
        self.down3 = Down(f * 4,  f * 8)            # 32×32   → 8f

        # ── Bottleneck ───────────────────────────────────────────────────────
        self.down4 = Down(f * 8,  f * 16)           # 16×16   → 16f

        # ── Decoder ──────────────────────────────────────────────────────────
        self.up1  = Up(f * 16, f * 8)               # 32×32   → 8f
        self.up2  = Up(f * 8,  f * 4)               # 64×64   → 4f
        self.up3  = Up(f * 4,  f * 2)               # 128×128 → 2f
        self.up4  = Up(f * 2,  f)                   # 256×256 → f

        # ── Saída ─────────────────────────────────────────────────────────────
        self.out_conv = nn.Conv2d(f, 1, kernel_size=1)  # logit por pixel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Bottleneck
        x5 = self.down4(x4)

        # Decoder com skip connections
        x  = self.up1(x5, x4)
        x  = self.up2(x,  x3)
        x  = self.up3(x,  x2)
        x  = self.up4(x,  x1)

        return self.out_conv(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Teste ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(message)s',
        datefmt='%H:%M:%S',
    )

    device = torch.device('cpu')
    log.info("=== Teste U-Net ===")
    log.info(f"Dispositivo: {device}")

    for base_f in [16, 32, 64]:
        model = UNet(in_channels=10, base_filters=base_f).to(device)
        params = model.count_parameters()
        log.info(f"\nU-Net (base_filters={base_f})")
        log.info(f"  Parâmetros treináveis: {params:,}")

        x = torch.randn(2, 10, 256, 256, device=device)

        # Warmup
        with torch.no_grad():
            _ = model(x)

        # Forward pass cronometrado
        t0 = time.time()
        N  = 5
        with torch.no_grad():
            for _ in range(N):
                out = model(x)
        elapsed = (time.time() - t0) / N

        log.info(f"  Input shape : {list(x.shape)}")
        log.info(f"  Output shape: {list(out.shape)}")
        log.info(f"  Output range: [{out.min():.3f}, {out.max():.3f}]")
        log.info(f"  Forward pass (média {N}x): {elapsed*1000:.1f} ms  |  {elapsed*1000/2:.1f} ms/amostra")
