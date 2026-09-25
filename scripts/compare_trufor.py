"""Score TruFor on the Apple Clean Up pairs with the same localisation metrics as the learned head.

TruFor (Guillaro et al., CVPR 2023, GRIP-UNINA) is run from its local install, which is not part of
this repository: its licence allows non-profit, informational use only, requires its notices to be
kept, and requires the original authors to be cited when results are published. Point --trufor-src
at its test_docker/src folder and --weights at trufor.pth.tar (copied out of the ``trufor`` Docker
image, where it lives at /weights/trufor.pth.tar).

How TruFor is run:
  - Native resolution, never resized, whole image in one pass like TruFor's reference inference.
    Tiling is not used by default: TruFor has image-global operations (attention, global pooling in
    its fusion modules, confidence pooling), so tiles change its answer (patch AUROC on B001 was 0.90,
    0.67 and 0.91 with 1024, 1536 and 2048 px tiles). To fit 24 MP in 16 GB, three exact rewrites are
    applied at run time (TruFor's files are not modified): Noiseprint++ is run in tiles with a halo
    wider than its receptive field, attention is computed in query chunks, the Mix-FFN in row bands
    with a one-row halo, and the decoder in row bands with its 1x1 fuse layer applied per branch
    before upsampling. Runs that exceed free VRAM are rejected. --tile N runs overlapping N px tiles instead
    (logits blended with a linear ramp, integrity score pooled over the stitched maps).
  - JPEG decoding: TruFor's output depends on the decoder (Pillow 12 and the reference image's
    Pillow 9.0.1 differ by up to 10 levels on a third of the pixels, which moves the integrity score).
    With --decode reference (default), pixels are decoded inside the ``trufor`` Docker image and then
    put in the same orientation as ``train_patch_head.load_pair``, so the ground-truth masks apply.
    --decode local uses this environment's Pillow.

Every case is effectively held out for TruFor: it was never trained on this data. The pixel map is
pooled to the 14 px patch grid, 3x3-smoothed and scored exactly like the learned head. The learned
head's numbers come from its leave-one-case-out record (head.eval.json) and from
scripts/render_held_out_cases.py (summary.json).

By default only the 33 edits and the 49 untouched photos are scored (82 images); --extras adds each
case's original and the non-Apple originals.

TruFor is used for inference only, as a comparison: nothing here trains on its outputs.

Usage: python scripts/compare_trufor.py [--render] [--extras] [--cases "case_C*"] [--decode local --no-untouched]
       python scripts/compare_trufor.py --test-set --no-untouched --render   (independent test set)
"""

from __future__ import annotations

import argparse
import copy
from fnmatch import fnmatch
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genedittrace.learned.analysis import DEFAULT_HEAD, _pool_to_patches, _rank, find_learned_regions
from genedittrace.learned.detector import PatchHead, score_map, smooth_patches
from genedittrace.learned.features import DinoPatchFeatures, patch_labels
from experiment_context_heads import localisation, render
from render_held_out_cases import CANDIDATE_RANK, evaluate
from train_patch_head import (APPLE, REPOSITORY, _load, auroc, camera_native, load_pair, other_originals,
                              untouched_photos)

OVERLAP = 256
DNCNN_TILE, DNCNN_HALO = 1024, 32  # Noiseprint++ is 17 3x3 convolutions: a 17 px receptive radius
ATTENTION_BUDGET = 2**27  # attention scores held at once (512 MB of float32)
MLP_BUDGET = 2**26  # Mix-FFN hidden activations held at once (256 MB of float32)
DECODER_ROWS = 64  # decoder output rows (at 1/4 resolution) computed at once
DOCKER_IMAGE = "trufor"
DECODE_SNIPPET = ("import sys, numpy as np; from PIL import Image; "
                  "np.save('/out/pixels.npy', np.asarray(Image.open('/in/' + sys.argv[1]).convert('RGB')))")


class HaloTiled(torch.nn.Module):
    """Runs a purely convolutional network tile by tile with a halo wider than its receptive field,
    which gives exactly the whole-image output."""

    def __init__(self, network: torch.nn.Module):
        super().__init__()
        self.network = network

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[2:]
        output = None
        for y in range(0, height, DNCNN_TILE):
            for x0 in range(0, width, DNCNN_TILE):
                top, left = max(0, y - DNCNN_HALO), max(0, x0 - DNCNN_HALO)
                bottom, right = min(height, y + DNCNN_TILE + DNCNN_HALO), min(width, x0 + DNCNN_TILE + DNCNN_HALO)
                block = self.network(x[:, :, top:bottom, left:right])
                if output is None:
                    output = x.new_empty((x.shape[0], block.shape[1], height, width))
                rows, columns = min(DNCNN_TILE, height - y), min(DNCNN_TILE, width - x0)
                output[:, :, y : y + rows, x0 : x0 + columns] = block[:, :, y - top : y - top + rows,
                                                                      x0 - left : x0 - left + columns]
        return output


def _chunked_attention(self, x, H, W):
    """SegFormer efficient attention (dual_segformer.Attention.forward), with the queries processed in
    chunks so the full score matrix is never held at once. Same result as the original."""
    B, N, C = x.shape
    heads = self.num_heads
    q = self.q(x).reshape(B, N, heads, C // heads).permute(0, 2, 1, 3)
    if self.sr_ratio > 1:
        x_ = self.norm(self.sr(x.permute(0, 2, 1).reshape(B, C, H, W)).reshape(B, C, -1).permute(0, 2, 1))
    else:
        x_ = x
    k, v = self.kv(x_).reshape(B, -1, 2, heads, C // heads).permute(2, 0, 3, 1, 4)
    chunk = max(1024, ATTENTION_BUDGET // (k.shape[2] * heads * B))
    out = torch.empty_like(q)
    for start in range(0, N, chunk):
        scores = (q[:, :, start : start + chunk] @ k.transpose(-2, -1)) * self.scale
        out[:, :, start : start + chunk] = scores.softmax(dim=-1) @ v
    return self.proj_drop(self.proj(out.transpose(1, 2).reshape(B, N, C)))


def _chunked_mlp(self, x, H, W):
    """SegFormer Mix-FFN (dual_segformer.Mlp.forward: fc1, 3x3 depthwise conv, GELU, fc2) in bands of
    rows with a one-row halo for the depthwise conv, so the 4x wider hidden layer is never held for
    the whole image. Same result as the original."""
    B, N, C = x.shape
    rows = max(1, MLP_BUDGET // (W * self.fc1.out_features * B))
    grid = x.view(B, H, W, C)
    out = x.new_empty((B, N, self.fc2.out_features))
    for top in range(0, H, rows):
        bottom = min(H, top + rows)
        first, last = max(0, top - 1), min(H, bottom + 1)
        hidden = self.dwconv(self.fc1(grid[:, first:last].reshape(B, -1, C)), last - first, W)
        hidden = hidden.view(B, last - first, W, -1)[:, top - first : bottom - first].reshape(B, -1, hidden.shape[-1])
        out[:, top * W : bottom * W] = self.fc2(self.act(hidden))
    return out


def _source_index(source: int, target: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Neighbour indices and weights of bilinear resizing ``source`` -> ``target`` samples, as
    F.interpolate(size=..., mode="bilinear", align_corners=False) computes them."""
    position = ((torch.arange(target, device=device, dtype=torch.float32) + 0.5) * (source / target) - 0.5).clamp(min=0)
    lower = position.floor().long().clamp(max=source - 1)
    upper = (lower + 1).clamp(max=source - 1)
    return lower, upper, position - lower


def _streamed_decoder(self, inputs, return_feats=False):
    """MLPDecoder.DecoderHead.forward, computed in bands of output rows.

    The original upsamples each branch's 512-channel projection to 1/4 resolution, concatenates them
    and applies a 1x1 fuse layer. Here each branch's slice of the fuse layer is applied at the branch's
    own resolution (a 1x1 convolution commutes with bilinear upsampling, whose weights sum to 1), then
    only the rows of the current band are upsampled and summed, so no full-size 512-channel map is
    held. Dropout is inactive in eval mode; the concatenated features are only returned for training,
    so None is returned."""
    c1, c2, c3, c4 = inputs
    n, (height, width) = c1.shape[0], c1.shape[2:]
    convolution, norm = self.linear_fuse[0], self.linear_fuse[1]
    embed = convolution.out_channels
    branches = []
    for index, (features, mlp) in enumerate(((c4, self.linear_c4), (c3, self.linear_c3),
                                             (c2, self.linear_c2), (c1, self.linear_c1))):
        rows, columns = features.shape[2:]
        branches.append((features, mlp, convolution.weight[:, index * embed : (index + 1) * embed],
                         _source_index(rows, height, c1.device) if rows != height else None,
                         _source_index(columns, width, c1.device) if columns != width else None))
    out = c1.new_empty((n, self.num_classes, height, width))
    for top in range(0, height, DECODER_ROWS):
        bottom = min(height, top + DECODER_ROWS)
        fused = convolution.bias.view(1, -1, 1, 1)
        for features, mlp, weight, row_index, column_index in branches:
            if row_index is None:
                first, last = top, bottom
            else:
                first, last = int(row_index[0][top]), int(row_index[1][bottom - 1]) + 1
            block = features[:, :, first:last]
            part = F.conv2d(mlp(block).permute(0, 2, 1).reshape(n, -1, last - first, block.shape[3]), weight)
            if column_index is not None:
                lower, upper, fraction = column_index
                part = part[..., lower] * (1 - fraction) + part[..., upper] * fraction
            if row_index is not None:
                lower, upper, fraction = (index[top:bottom] for index in row_index)
                fraction = fraction.view(1, 1, -1, 1)
                part = part[:, :, lower - first] * (1 - fraction) + part[:, :, upper - first] * fraction
            fused = fused + part
        out[:, :, top:bottom] = self.linear_pred(F.relu(norm(fused)))
    return (out, None) if return_feats else out


class TruFor:
    """TruFor's released model (detconfcmx: SegFormer-B2 over RGB + Noiseprint++).

    With tile=0 (default) the whole image is processed in one pass, as TruFor's reference inference
    does; exact memory reductions make 24 MP fit in 16 GB. With tile>0 the image is cut into
    overlapping tiles instead, which changes the result because TruFor has image-global operations
    (attention, global pooling in its fusion modules, and confidence pooling)."""

    def __init__(self, source: Path, weights: Path, tile: int = 0, device: str = "auto"):
        sys.path.insert(0, str(source))
        warnings.filterwarnings("ignore", category=FutureWarning)
        from config import _C
        from models.cmx.builder_np_conf import myEncoderDecoder
        from models.cmx.decoders.MLPDecoder import DecoderHead
        from models.cmx.encoders.dual_segformer import Attention, Mlp
        from models.cmx.layer_utils import weighted_statistics_pooling

        config = _C.clone()
        config.defrost()
        config.merge_from_file(str(source / "trufor.yaml"))
        config.freeze()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.tile = tile
        self.model = myEncoderDecoder(cfg=config)
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False)["state_dict"])
        if not tile:
            Attention.forward = _chunked_attention
            Mlp.forward = _chunked_mlp
            DecoderHead.forward = _streamed_decoder
            self.model.dncnn = HaloTiled(self.model.dncnn)
        self.model = self.model.to(self.device).eval()
        # For tiled runs the integrity score is pooled over the stitched maps, on the CPU.
        self.detection = copy.deepcopy(self.model.detection).cpu()
        self.pool = weighted_statistics_pooling

    @staticmethod
    def _starts(length: int, tile: int) -> list[int]:
        if length <= tile:
            return [0]
        return sorted(set(list(range(0, length - tile, tile - OVERLAP)) + [length - tile]))

    @staticmethod
    def _ramp(length: int) -> np.ndarray:
        position = np.arange(length, dtype=np.float32) + 0.5
        return np.clip(np.minimum(position, length - position) / OVERLAP, 1e-3, 1.0)

    def __call__(self, rgb: np.ndarray) -> dict:
        """Localisation map, confidence map (both per pixel) and integrity score of one image."""
        # TruFor's loader scales by 1/256, not 1/255.
        image = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()[None] / 256.0
        with torch.inference_mode():
            if not self.tile:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    free = torch.cuda.mem_get_info()[0]
                prediction, confidence, detection, _ = self.model(image.to(self.device))
                logits = torch.cat([prediction[0], confidence[0]]).float().cpu().numpy()
                score, tiles = torch.sigmoid(detection).item(), 1
                del prediction, confidence, detection
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                    # Beyond physical VRAM, ROCm on Windows spills to shared memory and has returned
                    # stale results instead of failing, so such a run is rejected.
                    if torch.cuda.max_memory_allocated() > 0.97 * free:
                        raise RuntimeError(f"TruFor needed {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, "
                                           f"more than the {free / 2**30:.1f} GB free on the GPU")
            else:
                logits, score, tiles = self._tiled(image)
        return {"map": 1.0 / (1.0 + np.exp(-(logits[1] - logits[0]))),
                "conf": 1.0 / (1.0 + np.exp(-logits[2])), "score": score, "tiles": tiles}

    def _tiled(self, image: torch.Tensor) -> tuple[np.ndarray, float, int]:
        height, width = image.shape[2:]
        tile_h, tile_w = min(self.tile, height), min(self.tile, width)
        logits = np.zeros((3, height, width), dtype=np.float32)  # localisation 0/1, confidence
        weight = np.zeros((height, width), dtype=np.float32)
        window = np.outer(self._ramp(tile_h), self._ramp(tile_w))
        tiles = [(y, x) for y in self._starts(height, tile_h) for x in self._starts(width, tile_w)]
        for y, x in tiles:
            prediction, confidence, _, _ = self.model(image[:, :, y : y + tile_h, x : x + tile_w].to(self.device))
            values = torch.cat([prediction[0], confidence[0]]).float().cpu().numpy()
            logits[:, y : y + tile_h, x : x + tile_w] += values * window
            weight[y : y + tile_h, x : x + tile_w] += window
        logits /= weight
        stitched = torch.from_numpy(logits)[None]
        confidence = stitched[:, 2:3]
        pooled = torch.cat((self.pool(confidence).view(1, -1),
                            self.pool(stitched[:, 1:2] - stitched[:, 0:1], F.logsigmoid(confidence)).view(1, -1)), -1)
        return logits, torch.sigmoid(self.detection(pooled)).item(), len(tiles)


def reference_decode(path: Path) -> np.ndarray:
    """Decode ``path`` with the Pillow inside TruFor's reference Docker image (stored pixel order)."""
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(
            ["docker", "run", "--rm", "--entrypoint", "python",
             "--mount", f"type=bind,source={path.parent.resolve()},target=/in,readonly",
             "--mount", f"type=bind,source={folder},target=/out",
             DOCKER_IMAGE, "-c", DECODE_SNIPPET, path.name],
            check=True, capture_output=True)
        return np.load(Path(folder) / "pixels.npy")


def orient_like(pixels: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The rotation/flip of ``pixels`` that matches ``target`` (the same photo, possibly decoded by a
    different library and already oriented by load_pair)."""
    candidates = []
    for flipped in (pixels, pixels[:, ::-1]):
        for turns in range(4):
            candidate = np.rot90(flipped, turns)
            if candidate.shape == target.shape:
                difference = np.abs(candidate[::16, ::16].astype(np.int16) - target[::16, ::16]).mean()
                candidates.append((float(difference), candidate))
    if not candidates:
        raise ValueError(f"no orientation of {pixels.shape} matches {target.shape}")
    difference, best = min(candidates, key=lambda item: item[0])
    if difference > 4:
        raise ValueError(f"decoded pixels do not match the loaded image (mean difference {difference:.1f})")
    return np.ascontiguousarray(best)


class Runner:
    """TruFor results per image, cached as patch grids so reruns only score new images."""

    def __init__(self, trufor: TruFor, decode: str, cache: Path):
        self.trufor, self.decode = trufor, decode
        self.cache = cache / (decode + (f"_tile{trufor.tile}" if trufor.tile else "_whole"))
        self.cache.mkdir(parents=True, exist_ok=True)

    def __call__(self, key: str, path: Path, loaded: np.ndarray) -> dict:
        cached = self.cache / f"{key}.npz"
        if cached.is_file():
            data = np.load(cached)
            return {"map": data["map"], "conf": data["conf"], "score": float(data["score"]),
                    "tiles": int(data["tiles"]), "seconds": float(data["seconds"])}
        rgb = orient_like(reference_decode(path), loaded) if self.decode == "reference" else loaded
        started = time.time()
        result = self.trufor(rgb)
        rows, columns = DinoPatchFeatures.grid_shape(*rgb.shape[:2])
        grids = {"map": _pool_to_patches(result["map"], rows, columns).astype(np.float32),
                 "conf": _pool_to_patches(result["conf"], rows, columns).astype(np.float32)}
        seconds = round(time.time() - started, 1)
        np.savez_compressed(cached, **grids, score=result["score"], tiles=result["tiles"], seconds=seconds)
        return {**grids, "score": result["score"], "tiles": result["tiles"], "seconds": seconds}


def source_group(case: Path) -> str:
    make = Image.open(next(iter(sorted(case.glob("original.*"))))).getexif().get(271)
    return "iphone" if make == "Apple" else ("samsung_pixel" if make else "re_shared")


def case_metrics(result: dict, mask: np.ndarray, threshold: float) -> dict:
    """Localisation metrics of one TruFor map, computed like the learned head's held-out record."""
    smoothed = smooth_patches(result["map"])
    rows, columns = smoothed.shape
    labels = patch_labels(mask.astype(np.float32), positive=0.5, negative=0.05)[:rows, :columns]
    metrics = localisation(smoothed, labels)
    weighted = smooth_patches(result["map"] * result["conf"])
    valid = labels >= 0
    metrics["patch_auroc_map_x_conf"] = round(auroc(weighted[valid], labels[valid]), 4)
    candidates = find_learned_regions(_rank(smoothed), CANDIDATE_RANK)
    regions = evaluate(smoothed, mask, find_learned_regions(smoothed, threshold), candidates)
    metrics.update({key: regions[key] for key in ("top_candidate_hits", "top3_candidates_hit",
                                                  "calibrated_regions", "calibrated_hits", "edit_fraction")})
    metrics["integrity_score"] = round(result["score"], 4)
    return metrics


def _mean(values) -> float | None:
    values = [float(value) for value in values]
    return round(float(np.mean(values)), 4) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trufor-src", type=Path, default=Path(r"D:\SIT\Digital-Forensics\TruFor\test_docker\src"))
    parser.add_argument("--weights", type=Path, default=REPOSITORY / "models" / "trufor" / "trufor.pth.tar")
    parser.add_argument("--decode", choices=("reference", "local"), default="reference")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="where TruFor runs; cpu leaves the GPU free (slower)")
    parser.add_argument("--tile", type=int, default=0, help="0 (default): whole image in one pass; N: overlapping N px tiles")
    parser.add_argument("--cases", default=None, help="glob of case folders (default case_*, or test_* with --test-set)")
    parser.add_argument("--test-set", action="store_true",
                        help="score the independent test set (dataset/apple/test) against the shipped head's one-time "
                             "record (output/test_set/summary.json) instead of the training cases' held-out record")
    parser.add_argument("--pairs", type=Path, help="another folder of original/edited pairs (e.g. dataset/samsung), "
                        "compared against a learned-head record given with --test-record")
    parser.add_argument("--pattern", default="case_*", help="glob of pair folders under --pairs")
    parser.add_argument("--test-record", type=Path, default=REPOSITORY / "output" / "test_set" / "summary.json")
    parser.add_argument("--no-untouched", action="store_true", help="skip the untouched photos")
    parser.add_argument("--extras", action="store_true",
                        help="also score each case's original (edit-vs-own-original image AUROC) and the non-Apple "
                             "originals (the learned head's independent region threshold); off by default")
    parser.add_argument("--ours-eval", type=Path, default=REPOSITORY / "genedittrace" / "learned" / "weights" / "head.eval.json")
    parser.add_argument("--ours-summary", type=Path, default=REPOSITORY / "output" / "held_out_cases" / "summary.json")
    parser.add_argument("--loo-heads", type=Path, default=REPOSITORY / "output" / "loo_heads")
    parser.add_argument("--region-threshold", type=float, default=0.5,
                        help="TruFor map level that counts as a highlighted region (0.5 is TruFor's decision level)")
    parser.add_argument("--render", action="store_true", help="render TruFor beside the learned head for iPhone-source cases")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "output" / "trufor")
    args = parser.parse_args()

    runner = Runner(TruFor(args.trufor_src, args.weights, args.tile, args.device), args.decode, args.output / "maps")
    inference = (f"{args.tile} px tiles, {OVERLAP} px overlap, logits blended with a linear ramp; integrity score "
                 "from TruFor's detection head on the stitched maps" if args.tile else
                 "whole image in one pass (exact memory-bounded rewrites: halo-tiled Noiseprint++, query-chunked "
                 "attention, row-banded Mix-FFN and decoder)")
    print(f"TruFor on {runner.trufor.device}; {inference}; decode: {args.decode}", flush=True)
    if args.pairs:
        root, pattern = args.pairs, args.pattern
    else:
        root, pattern = (APPLE / "test", "test_*") if args.test_set else (APPLE, "case_*")
    # Map-cache keys must not collide with the Apple cases, which share folder names.
    prefix = f"{args.pairs.name}_" if args.pairs else ""
    cases = [case for case in sorted(root.glob(pattern)) if fnmatch(case.name, args.cases or pattern)
             and list(case.glob("original.*")) and list(case.glob("edited.*"))]
    if args.test_set or args.pairs:
        # The learned head's side is its one-time test-set record (scripts/score_test_set.py).
        record = json.loads(args.test_record.read_text(encoding="utf-8"))["per_case"]
        ours_auroc = {name: value["patch_auroc"] for name, value in record.items()}
        ours_summary = {name: {"top2pct_patches_inside_edit": value["top2pct_inside_edit"],
                               "peak_patch_inside_edit": value["peak_inside_edit"],
                               "top_candidate_hits": value["top_candidate_hits"]} for name, value in record.items()}
    else:
        ours_auroc = {key.split("/")[0]: value["patch_auroc"] for key, value in
                      json.loads(args.ours_eval.read_text(encoding="utf-8"))["per_case"].items() if key.endswith("/native")}
        ours_summary = json.loads(args.ours_summary.read_text(encoding="utf-8")) if args.ours_summary.is_file() else {}

    per_case: dict[str, dict] = {}
    for case in cases:
        edited, original, mask = load_pair(case)
        edited_path = next(iter(sorted(case.glob("edited.*"))))
        original_path = next(iter(sorted(case.glob("original.*"))))
        result = runner(f"{prefix}{case.name}_edited", edited_path, edited)
        metrics = case_metrics(result, mask, args.region_threshold)
        if args.extras:
            metrics["integrity_score_original"] = round(runner(f"{prefix}{case.name}_original", original_path, original)["score"], 4)
        ours = ours_summary.get(case.name, {})
        per_case[case.name] = {
            "group": args.pairs.name if args.pairs else source_group(case), "trufor": metrics,
            "ours": {"patch_auroc": ours_auroc.get(case.name),
                     "top2pct_inside_edit": ours.get("top2pct_patches_inside_edit"),
                     "peak_inside_edit": ours.get("peak_patch_inside_edit"),
                     "top_candidate_hits": ours.get("top_candidate_hits")},
            "tiles": result["tiles"], "seconds": result["seconds"],
        }
        print(f"  {case.name} ({per_case[case.name]['group']}): TruFor AUROC {metrics['patch_auroc']:.3f} "
              f"(ours {ours_auroc.get(case.name)}), peak on edit {metrics['peak_inside_edit']}, "
              f"top candidate on edit {metrics['top_candidate_hits']}, score {metrics['integrity_score']:.3f} "
              f"[{result['tiles']} tiles, {result['seconds']}s]", flush=True)

    groups = {}
    present = {value["group"] for value in per_case.values()}
    for name in [group for group in ("iphone", "samsung_pixel", "re_shared") if group in present] + sorted(
            present - {"iphone", "samsung_pixel", "re_shared"}):
        members = [value for value in per_case.values() if value["group"] == name]
        if not members:
            continue
        groups[name] = {"cases": len(members)}
        for model in ("trufor", "ours"):
            rows = [value[model] for value in members]
            groups[name][model] = {
                "mean_patch_auroc": _mean(row["patch_auroc"] for row in rows if row["patch_auroc"] is not None),
                "median_patch_auroc": round(float(np.median([row["patch_auroc"] for row in rows
                                                             if row["patch_auroc"] is not None])), 4),
                "mean_top2pct_inside_edit": _mean(row["top2pct_inside_edit"] for row in rows
                                                  if row["top2pct_inside_edit"] is not None),
                "peak_inside_edit": f"{sum(bool(row['peak_inside_edit']) for row in rows)}/{len(rows)}",
                "top_candidate_on_edit": f"{sum(bool(row['top_candidate_hits']) for row in rows)}/{len(rows)}",
            }
        groups[name]["trufor"]["mean_patch_auroc_map_x_conf"] = _mean(
            value["trufor"]["patch_auroc_map_x_conf"] for value in members)

    report = {
        "method": {"model": "TruFor (detconfcmx, released weights)", "device": str(runner.trufor.device),
                   "resolution": "native, never resized", "inference": inference, "decode": args.decode,
                   "patch_grid": "14 px mean pooling, 3x3 smoothing, labels positive>=0.5 negative<=0.05",
                   "region_threshold": args.region_threshold},
        "groups": groups, "per_case": per_case,
    }

    if not args.no_untouched:
        print("Untouched photos", flush=True)
        untouched = {}
        for path in untouched_photos():
            result = runner(f"untouched_{path.stem}", path, _load(path))
            untouched[path.name] = {"native": camera_native(path), "score": round(result["score"], 4),
                                    "smoothed": smooth_patches(result["map"])}
        native = {name: value for name, value in untouched.items() if value["native"]}
        edited_scores = [value["trufor"]["integrity_score"] for value in per_case.values() if value["group"] != "re_shared"]

        def separation(negatives: list[float]) -> float:
            return round(auroc(np.r_[edited_scores, negatives], np.r_[np.ones(len(edited_scores)), np.zeros(len(negatives))]), 4)

        def has_region(value: dict, threshold: float) -> bool:
            return bool(find_learned_regions(value["smoothed"], threshold))

        report["untouched"] = {
            "native_photos": len(native),
            "with_region_at_trufor_0.5": f"{sum(has_region(v, args.region_threshold) for v in native.values())}/{len(native)}",
            "integrity_score_above_0.5": f"{sum(v['score'] > 0.5 for v in native.values())}/{len(native)}",
            "integrity_score_quartiles": [round(float(q), 4) for q in np.quantile([v["score"] for v in native.values()], [0.25, 0.5, 0.75])],
            "native_edits_integrity_score_above_0.5": f"{sum(s > 0.5 for s in edited_scores)}/{len(edited_scores)}",
            "image_auroc_native_edit_vs_untouched_iphone": separation([v["score"] for v in native.values()]),
            "scores": {name: {"native": value["native"], "score": value["score"],
                              "region_at_0.5": has_region(value, args.region_threshold)}
                       for name, value in untouched.items()},
        }
        if args.extras:
            print("Non-Apple originals", flush=True)
            others = {}
            for path in other_originals():
                result = runner(f"{path.parts[-3]}_{path.parts[-2]}_original", path, _load(path))
                others[f"{path.parts[-3]}/{path.parts[-2]}"] = {"score": round(result["score"], 4),
                                                                "smoothed": smooth_patches(result["map"])}
            # Same independent level as the learned head: exceeded by 0.1% of smoothed patches of the
            # non-Apple originals.
            independent = float(np.quantile(np.concatenate([o["smoothed"].ravel() for o in others.values()]), 0.999))
            report["untouched"].update({
                "independent_threshold": round(independent, 4),
                "with_region_at_independent_threshold": f"{sum(has_region(v, independent) for v in native.values())}/{len(native)}",
                "image_auroc_native_edit_vs_own_original": separation(
                    [value["trufor"]["integrity_score_original"] for value in per_case.values() if value["group"] != "re_shared"]),
                "non_apple_originals_score_above_0.5": f"{sum(v['score'] > 0.5 for v in others.values())}/{len(others)}",
            })
            for name, value in untouched.items():
                report["untouched"]["scores"][name]["region_at_independent"] = has_region(value, independent)

    if args.render:
        sheets = args.output / ("sheets_test" if args.test_set else "sheets")
        sheets.mkdir(parents=True, exist_ok=True)
        extractor = DinoPatchFeatures()
        for case in cases:
            if per_case[case.name]["group"] != "iphone":
                continue
            edited, _, mask = load_pair(case)
            head = DEFAULT_HEAD if args.test_set else args.loo_heads / f"{case.name}.npz"
            ours = smooth_patches(score_map(extractor, PatchHead.load(head), edited))
            trufor = smooth_patches(runner(f"{prefix}{case.name}_edited", next(iter(sorted(case.glob("edited.*")))), edited)["map"])
            rows, columns = trufor.shape
            labels = patch_labels(mask.astype(np.float32), positive=0.5, negative=0.05)[:rows, :columns]
            maps = {("learned head (shipped)" if args.test_set else "learned head (held out)"): ours[:rows, :columns],
                    "TruFor": trufor}
            render(case.name, edited, mask, maps, {name: localisation(value, labels) for name, value in maps.items()},
                   sheets / f"{case.name}.jpg")
            print(f"  rendered {case.name}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    suffix = ((f"_{args.pairs.name}" if args.pairs else "_test" if args.test_set else "") + ("" if args.decode == "reference" else f"_{args.decode}")
              + (f"_tile{args.tile}" if args.tile else ""))
    (args.output / f"compare{suffix}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["groups"], indent=2))
    if "untouched" in report:
        print(json.dumps({key: value for key, value in report["untouched"].items() if key != "scores"}, indent=2))
    print(f"Wrote {args.output / f'compare{suffix}.json'}")


if __name__ == "__main__":
    main()
