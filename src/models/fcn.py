"""
FCN — Fully Convolutional Network para segmentação semântica.

Arquitetura:
  Encoder: 4 blocos conv (Conv → BN → ReLU → MaxPool)
  Decoder: 4 blocos de upsampling com skip connections (estilo FCN-8s)
  Entrada : (B, 10, 256, 256)  — 10 bandas multiespectrais Landsat-8
  Saída   : (B,  1, 256, 256)  — logit por pixel (aplicar sigmoid para probabilidade)
"""

import time
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ── Bloco convolucional ───────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Conv2d → BatchNorm → ReLU (× 2)"""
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


# ── FCN ───────────────────────────────────────────────────────────────────────

class FCN(nn.Module):
    """
    Parâmetros
    ----------
    in_channels  : número de bandas de entrada (10 para Landsat-8)
    base_filters : número de filtros no primeiro bloco (dobra a cada nível)
    """

    def __init__(self, in_channels: int = 10, base_filters: int = 64):
        super().__init__()
        f = base_filters

        # ── Encoder ──────────────────────────────────────────────────────────
        self.enc1 = ConvBlock(in_channels, f)       # → (B, f,    256, 256)
        self.enc2 = ConvBlock(f,     f * 2)         # → (B, 2f,   128, 128)
        self.enc3 = ConvBlock(f * 2, f * 4)         # → (B, 4f,    64,  64)
        self.enc4 = ConvBlock(f * 4, f * 8)         # → (B, 8f,    32,  32)
        self.pool = nn.MaxPool2d(2, 2)

        # ── Bottleneck ───────────────────────────────────────────────────────
        self.bottleneck = ConvBlock(f * 8, f * 16)  # → (B, 16f,   16,  16)

        # ── Decoder (upsampling + skip connection) ────────────────────────────
        self.up4    = nn.ConvTranspose2d(f * 16, f * 8, kernel_size=2, stride=2)
        self.dec4   = ConvBlock(f * 16, f * 8)     # concat enc4: 8f+8f → 8f

        self.up3    = nn.ConvTranspose2d(f * 8,  f * 4, kernel_size=2, stride=2)
        self.dec3   = ConvBlock(f * 8,  f * 4)     # concat enc3: 4f+4f → 4f

        self.up2    = nn.ConvTranspose2d(f * 4,  f * 2, kernel_size=2, stride=2)
        self.dec2   = ConvBlock(f * 4,  f * 2)     # concat enc2: 2f+2f → 2f

        self.up1    = nn.ConvTranspose2d(f * 2,  f,     kernel_size=2, stride=2)
        self.dec1   = ConvBlock(f * 2,  f)          # concat enc1: f+f   → f

        # ── Saída ─────────────────────────────────────────────────────────────
        self.out_conv = nn.Conv2d(f, 1, kernel_size=1)  # logit por pixel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder com skip connections
        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out_conv(d1)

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
    log.info("=== Teste FCN ===")
    log.info(f"Dispositivo: {device}")

    for base_f in [32, 64]:
        model = FCN(in_channels=10, base_filters=base_f).to(device)
        params = model.count_parameters()
        log.info(f"\nFCN (base_filters={base_f})")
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
