# -*- coding: utf-8 -*-
"""
Gera máscaras de fogo ativo a partir dos patches 256x256 do Landsat-8.
Aplica os algoritmos: Schroeder, Kumar-Roy e Murphy.

Adaptado do create_masks.py original para funcionar com patches
sem necessidade de BQA/MTL. Usa coeficientes padrão do Landsat-8
Collection 1 para conversão DN -> Reflectância.

Bandas nos patches (10 bandas, sem B8):
  Banda 1 = B1 (Coastal Aerosol)
  Banda 2 = B2 (Blue)
  Banda 3 = B3 (Green)
  Banda 4 = B4 (Red)
  Banda 5 = B5 (NIR)
  Banda 6 = B6 (SWIR1)
  Banda 7 = B7 (SWIR2)
  Banda 8 = B9 (Cirrus)
  Banda 9 = B10 (Thermal1)
  Banda 10 = B11 (Thermal2)

Os algoritmos usam bandas 1-7 (índices 1-7 no array).
"""

import os
import math
import glob

import numpy as np
import cv2
import rasterio
from tqdm import tqdm

# ===============================================================================
# CONSTANTS
# ===============================================================================

BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
PATCHES_DIR = os.path.join(BASE_DIR, 'dataset', 'images', 'patches')
OUT_DIR = os.path.join(BASE_DIR, 'dataset', 'masks_custom')
OUT_PATCHES = os.path.join(OUT_DIR, 'patches')
OUT_INTERSECTION = os.path.join(OUT_DIR, 'intersection')
OUT_VOTING = os.path.join(OUT_DIR, 'voting')

os.makedirs(OUT_PATCHES, exist_ok=True)
os.makedirs(OUT_INTERSECTION, exist_ok=True)
os.makedirs(OUT_VOTING, exist_ok=True)

# Coeficientes padrão Landsat-8 Collection 1: reflectância = DN * MULT + ADD
REFLECTANCE_MULT = 2.0e-5
REFLECTANCE_ADD = -0.1


# ===============================================================================
# REFLECTANCE CONVERSION
# ===============================================================================

def dn_to_reflectance(band_dn):
    """Converte DN para reflectância TOA (sem correção solar)."""
    return band_dn.astype(np.float64) * REFLECTANCE_MULT + REFLECTANCE_ADD


# ===============================================================================
# EQUATIONS (Schroeder)
# ===============================================================================

def Seq1(bands, r75, diff75):
    return np.logical_and(bands[7] > 0.5, np.logical_and(r75 > 2.5, diff75 > 0.3))

def Seq2(bands):
    return np.logical_and(bands[6] > 0.8, np.logical_and(bands[1] < 0.2, np.logical_or(bands[5] > 0.4, bands[7] < 0.1)))

def Seq3(r75, diff75):
    return np.logical_and(r75 > 1.8, diff75 > 0.17)

def Seq4and5(bands, r75, unamb_fires, potential_fires, water):
    ignored_pixels = np.logical_or(bands[7] <= 0, np.logical_or(unamb_fires, water))
    r75_ignored = r75.copy()
    r75_ignored[ignored_pixels] = np.nan
    band7_ignored = bands[7].copy()
    band7_ignored[ignored_pixels] = np.nan

    candidates = np.nonzero(potential_fires)
    for i in range(len(candidates[0])):
        y, x = candidates[0][i], candidates[1][i]
        t, b = max(0, y-30), min(potential_fires.shape[0], y+31)
        l, r = max(0, x-30), min(potential_fires.shape[1], x+31)
        eq4 = r75[y,x] > np.nanmean(r75_ignored[t:b,l:r]) + np.maximum(3*np.nanstd(r75_ignored[t:b,l:r]), 0.8)
        eq5 = bands[7][y,x] > np.nanmean(band7_ignored[t:b,l:r]) + np.maximum(3*np.nanstd(band7_ignored[t:b,l:r]), 0.08)
        if not eq4 or not eq5:
            potential_fires[y,x] = False
    return potential_fires

def Seq6(bands):
    p6 = np.where(bands[6] == 0, np.finfo(float).eps, bands[6])
    return bands[7] / p6 > 1.6

def Seq7_8_9(bands):
    result7 = np.logical_and(bands[4] > bands[5], np.logical_and(bands[5] > bands[6], np.logical_and(bands[6] > bands[7], bands[1] - bands[7] < 0.2)))
    return np.logical_and(result7, np.logical_or(bands[3] > bands[2], np.logical_and(bands[1] > bands[2], np.logical_and(bands[2] > bands[3], bands[3] > bands[4]))))


# ===============================================================================
# EQUATIONS (Kumar-Roy)
# ===============================================================================

def Geq12(bands):
    return bands[4] <= 0.53 * bands[7] - 0.214

def Geq13(bands, eq12_mask):
    neighborhood = cv2.dilate(eq12_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))).astype(eq12_mask.dtype)
    return np.logical_and(neighborhood, bands[4] <= 0.35 * bands[6] - 0.044)

def Geq14(bands):
    return bands[4] <= 0.53 * bands[7] - 0.125

def Geq15(bands):
    return bands[6] <= 1.08 * bands[7] - 0.048

def Geq16(bands):
    return np.logical_and(np.logical_and(bands[2] > bands[3], bands[3] > bands[4]), bands[4] > bands[5])

def Geq8and9(bands, valid, unamb_fires, potential_fires, water):
    ignored_pixels = np.logical_or(unamb_fires, np.logical_or(potential_fires, water))
    ignored_pixels = np.logical_or(ignored_pixels, np.logical_not(valid))
    kept_pixels = np.logical_not(ignored_pixels)

    r75 = bands[7] / bands[5]
    r75_ignored = r75.copy()
    r75_ignored[ignored_pixels] = np.nan
    band7_ignored = bands[7].copy()
    band7_ignored[ignored_pixels] = np.nan

    sizes = list(range(5, 63, 2))
    candidates = np.nonzero(potential_fires)

    for i in range(len(candidates[0])):
        y, x = candidates[0][i], candidates[1][i]
        tested = False
        for w in sizes:
            t, b = max(0, y-w//2), min(potential_fires.shape[0], y+w//2+1)
            l, r = max(0, x-w//2), min(potential_fires.shape[1], x+w//2+1)
            if np.count_nonzero(kept_pixels[t:b,l:r]) >= 0.25 * (b-t)*(r-l):
                tested = True
                eq8 = r75[y,x] > np.nanmean(r75_ignored[t:b,l:r]) + np.maximum(3*np.nanstd(r75_ignored[t:b,l:r]), 0.8)
                eq9 = bands[7][y,x] > np.nanmean(band7_ignored[t:b,l:r]) + np.maximum(3*np.nanstd(band7_ignored[t:b,l:r]), 0.08)
                if not eq8 or not eq9:
                    potential_fires[y,x] = False
                break
        if not tested:
            potential_fires[y,x] = False
    return potential_fires


# ===============================================================================
# EQUATIONS (Murphy)
# ===============================================================================

def Meq2(bands):
    p5 = np.where(bands[5] == 0, np.finfo(float).eps, bands[5])
    p6 = np.where(bands[6] == 0, np.finfo(float).eps, bands[6])
    return np.logical_and(bands[7] >= 0.15, np.logical_and(bands[7]/p6 >= 1.4, bands[7]/p5 >= 1.4))

def Meq3(bands, unamb, sat):
    neighborhood = cv2.dilate(unamb.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))).astype(unamb.dtype)
    p5 = np.where(bands[5] > 0, np.finfo(float).eps, bands[5])
    return np.logical_and(neighborhood, np.logical_or(np.logical_and(bands[6]/p5 >= 2.0, bands[6] >= 0.5), sat))


# ===============================================================================
# FIRE DETECTION FUNCTIONS
# ===============================================================================

def getFireMaskSchroeder(bands):
    # Evitar divisão por zero
    b5_safe = np.where(bands[5] == 0, np.finfo(float).eps, bands[5])
    r75 = bands[7] / b5_safe
    diff75 = bands[7] - bands[5]

    unamb_fires = Seq1(bands, r75, diff75)
    unamb_fires = np.logical_or(unamb_fires, Seq2(bands))
    potential_fires = Seq3(r75, diff75)
    potential_fires = np.logical_and(potential_fires, Seq6(bands))
    water = Seq7_8_9(bands)

    if np.any(potential_fires):
        potential_fires = Seq4and5(bands, r75, unamb_fires, potential_fires, water)

    final_mask = np.logical_and(np.logical_or(unamb_fires, potential_fires), np.logical_not(water))
    return final_mask.astype(np.uint8)


def getFireMaskGOLI(bands):
    valid = bands[7] > 0
    valid = cv2.erode(valid.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))).astype(np.uint8)

    unamb_fires = Geq12(bands)
    unamb_fires = np.logical_and(valid, unamb_fires)
    if np.any(unamb_fires):
        unamb_fires = np.logical_or(unamb_fires, Geq13(bands, unamb_fires))
        unamb_fires = np.logical_and(valid, unamb_fires)

    potential_fires = Geq14(bands)
    potential_fires = np.logical_or(potential_fires, Geq15(bands))
    potential_fires = np.logical_and(valid, potential_fires)
    water = Geq16(bands)

    if np.any(potential_fires):
        potential_fires = Geq8and9(bands, valid, unamb_fires, potential_fires, water)

    final_mask = np.logical_and(np.logical_or(unamb_fires, potential_fires), np.logical_not(water))
    return final_mask.astype(np.uint8)


def getFireMaskMurphy(bands):
    """Murphy sem BQA — saturação estimada por limiar alto na banda 7."""
    # Estimar saturação: pixels com B7 muito alto (próximo do máximo uint16)
    sat = (bands[7] > 0.8).astype(np.uint8)

    unamb_fires = Meq2(bands)
    if np.any(unamb_fires):
        potential_fires = Meq3(bands, unamb_fires, sat)
        final_mask = unamb_fires | potential_fires
    else:
        final_mask = unamb_fires
    return final_mask.astype(np.uint8)


# ===============================================================================
# SAVE MASK
# ===============================================================================

def save_mask(out_path, fire_mask, profile):
    """Salva máscara apenas se contiver fogo."""
    if np.amax(fire_mask) >= 1:
        profile.update({
            'driver': 'GTiff',
            'dtype': rasterio.uint8,
            'count': 1,
        })
        with rasterio.open(out_path, 'w', **profile) as dst:
            dst.write_band(1, fire_mask)
        return True
    return False


# ===============================================================================
# MAIN
# ===============================================================================

if __name__ == '__main__':
    patches = sorted(glob.glob(os.path.join(PATCHES_DIR, '*.tif')))
    print(f'Total de patches para processar: {len(patches)}')

    stats = {'Schroeder': 0, 'Kumar-Roy': 0, 'Murphy': 0, 'Intersection': 0, 'Voting': 0}

    for patch_path in tqdm(patches, desc='Gerando máscaras'):
        patch_name = os.path.basename(patch_path)
        base_name = patch_name.replace('.tif', '')

        # Verificar se já processado
        schroeder_path = os.path.join(OUT_PATCHES, base_name + '_Schroeder.tif')
        if os.path.exists(schroeder_path):
            continue

        # Ler patch (10 bandas)
        with rasterio.open(patch_path) as src:
            profile = src.profile.copy()
            # Mapear para índices 1-7 (bandas espectrais usadas pelos algoritmos)
            # Arquivo: B1=banda1, B2=banda2, ..., B7=banda7
            bands = [None] * 12
            for i in range(1, 8):
                bands[i] = dn_to_reflectance(src.read(i))

        # Gerar máscaras
        mask_schroeder = getFireMaskSchroeder(bands)
        mask_kumar = getFireMaskGOLI(bands)
        mask_murphy = getFireMaskMurphy(bands)

        # Salvar máscaras individuais
        if save_mask(schroeder_path, mask_schroeder, profile):
            stats['Schroeder'] += 1

        kr_path = os.path.join(OUT_PATCHES, base_name + '_Kumar-Roy.tif')
        if save_mask(kr_path, mask_kumar, profile):
            stats['Kumar-Roy'] += 1

        murphy_path = os.path.join(OUT_PATCHES, base_name + '_Murphy.tif')
        if save_mask(murphy_path, mask_murphy, profile):
            stats['Murphy'] += 1

        # Intersection (3 algoritmos concordam)
        intersection = mask_schroeder & mask_kumar & mask_murphy
        inter_path = os.path.join(OUT_INTERSECTION, base_name + '_Intersection.tif')
        if save_mask(inter_path, intersection, profile):
            stats['Intersection'] += 1

        # Voting (pelo menos 2 concordam)
        voting = ((mask_schroeder.astype(int) + mask_kumar.astype(int) + mask_murphy.astype(int)) >= 2).astype(np.uint8)
        voting_path = os.path.join(OUT_VOTING, base_name + '_Voting.tif')
        if save_mask(voting_path, voting, profile):
            stats['Voting'] += 1

    print('\n=== RESULTADO ===')
    print(f'Total de patches processados: {len(patches)}')
    for alg, count in stats.items():
        print(f'  {alg}: {count} patches com fogo')
