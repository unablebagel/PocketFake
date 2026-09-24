"""Decoded DCT lattice consistency, including JPEG ancestry inside PNG files."""
import numpy as np
from .patches import Patch

LUMA_TABLE = np.array([
    16,11,10,16,24,40,51,61,12,12,14,19,26,58,60,55,
    14,13,16,24,40,57,69,56,14,17,22,29,51,87,80,62,
    18,22,37,56,68,109,103,77,24,35,55,64,81,104,113,92,
    49,64,78,87,103,121,120,101,72,92,95,98,112,100,103,99
], dtype=float).reshape(8,8)


def lattice_features(rgb: np.ndarray, patches: list[Patch]):
    y = (rgb @ np.array([.299, .587, .114], dtype=np.float32)) * 255 - 128
    h, w = y.shape
    if min(h,w) < 16:
        raise ValueError('DCT analysis requires at least 16 pixels per dimension')
    blocks = y[:h//8*8, :w//8*8].reshape(h//8,8,w//8,8).transpose(0,2,1,3)
    n = np.arange(8)
    transform = np.cos(np.pi * (2*n[None,:]+1)*n[:,None]/16) / 2
    transform[0] /= np.sqrt(2)
    coeff = transform @ blocks @ transform.T
    # Low and middle frequencies retain enough nonzero coefficients for tracing.
    freq = (n[:,None] + n[None,:] >= 1) & (n[:,None] + n[None,:] <= 6)
    selected = coeff[...,freq]
    flattened = selected.reshape(-1, selected.shape[-1])
    sample = flattened[np.linspace(0, len(flattened)-1, min(8192, len(flattened)), dtype=int)]
    candidates = []
    for quality in range(55,99):
        q = np.floor((LUMA_TABLE*(200-2*quality)+50)/100).clip(1,255)[freq]
        normalized = sample/q
        active = np.abs(normalized) >= .75
        error = np.abs(normalized-np.round(normalized))
        candidates.append((float(np.sum(error*active)/max(1,active.sum())),quality,q))
    best_error, quality, q = min(candidates, key=lambda item:item[0])
    normalized = selected/q
    active = np.abs(normalized) >= .75
    errors = np.abs(normalized-np.round(normalized))*active
    best_error = float(errors.sum()/max(1,active.sum()))
    records=[]
    for patch in patches:
        x1,y1 = (patch.x+7)//8,(patch.y+7)//8
        x2,y2 = patch.x2//8,patch.y2//8
        support = int(active[y1:y2,x1:x2].sum())
        records.append({'dct_lattice_error':float(errors[y1:y2,x1:x2].sum()/max(1,support)),
                        'dct_lattice_support':support})
    return records, {'estimated_prior_quality':quality,'global_lattice_error':best_error,
                     'active_coefficient_count':int(active.sum()),
                     'lattice_detected':best_error < .16 and int(active.sum()) >= 1024,
                     'interpretation':'Decoded coefficient consistency, not proof of editing or JPEG history.'}
