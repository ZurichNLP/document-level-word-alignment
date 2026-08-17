from typing import List

import torch
import torch.nn.functional as F

from rsd.recognizers.feature_based import FeatureExtractionRecognizer
from rsd.recognizers.utils import DifferenceSample, cos_sim


def _argmax_align(coarse):
    src_to_tgt = coarse.argmax(dim=1)
    tgt_to_src = coarse.argmax(dim=0)
    return [(i, src_to_tgt[i].item())
            for i in range(coarse.shape[0])
            if tgt_to_src[src_to_tgt[i]] == i]


def _pyramid_mask_lenient2(sim: torch.Tensor, width: int, coarse_fn) -> torch.Tensor:
    """Coarse-to-fine masking with recovery+buffer: rescued cells (intersections of
    empty rows and empty columns) also receive a ±width buffer."""
    m, n = sim.shape
    block_h = max(m // 2, 1)
    block_w = max(n // 2, 1)
    while block_h >= 1 and block_w >= 1:
        n_blocks_h = (m + block_h - 1) // block_h
        n_blocks_w = (n + block_w - 1) // block_w
        coarse = F.avg_pool2d(
            sim[None, None].float(),
            kernel_size=(block_h, block_w),
            stride=(block_h, block_w),
            ceil_mode=True,
            count_include_pad=False,
        ).squeeze(0, 1)
        alignment = coarse_fn(coarse)
        if block_h == 1 and block_w == 1:
            return sim
        coarse_mask = torch.zeros(n_blocks_h, n_blocks_w, device=sim.device)
        for ci, cj in alignment:
            coarse_mask[max(ci-width,0):min(ci+width+1,n_blocks_h),
                        max(cj-width,0):min(cj+width+1,n_blocks_w)] = 1.0
        # Recovery with buffer
        empty_rows = coarse_mask.sum(dim=1) == 0
        empty_cols = coarse_mask.sum(dim=0) == 0
        for ci, cj in (empty_rows[:, None] & empty_cols[None, :]).nonzero(as_tuple=False).tolist():
            coarse_mask[max(ci-width,0):min(ci+width+1,n_blocks_h),
                        max(cj-width,0):min(cj+width+1,n_blocks_w)] = 1.0
        mask = F.interpolate(
            coarse_mask[None, None],
            size=(n_blocks_h * block_h, n_blocks_w * block_w),
            mode='nearest',
        ).squeeze(0, 1)[:m, :n]
        sim = sim * mask
        block_h = max(block_h // 2, 1)
        block_w = max(block_w // 2, 1)
    return sim


class DiffAlignCTFAlign(FeatureExtractionRecognizer):
    """Argmax-based CTFAlign with recovery+buffer (pyramid_hard_lenient2)."""

    def __init__(self, *args, width: int = 10, **kwargs):
        super().__init__(*args, **kwargs)
        self.width = width

    def __str__(self):
        model_name = getattr(getattr(self.pipeline, "model", None), "name_or_path", None)
        if model_name is None:
            model_name = str(self.model_name_or_path)
        return f"DiffAlignCTFAlign(model={model_name}, layer={self.layer}, width={self.width})"

    @torch.no_grad()
    def _predict_all(self, a: List[str], b: List[str], **kwargs) -> List[DifferenceSample]:
        outputs_a = self.encode_batch(a, **kwargs)
        outputs_b = self.encode_batch(b, **kwargs)
        subwords_by_words_a = [self._get_subwords_by_word(s) for s in a]
        subwords_by_words_b = [self._get_subwords_by_word(s) for s in b]
        samples = []
        for i in range(len(a)):
            sim = cos_sim(outputs_a[i], outputs_b[i]).clamp(min=0)
            masked = _pyramid_mask_lenient2(sim, self.width, _argmax_align)
            max_a = masked.max(dim=1).values
            max_b = masked.max(dim=0).values
            labels_a = self._subword_labels_to_word_labels(1 - max_a, subwords_by_words_a[i])
            labels_b = self._subword_labels_to_word_labels(1 - max_b, subwords_by_words_b[i])
            samples.append(DifferenceSample(
                tokens_a=tuple(a[i].split()),
                tokens_b=tuple(b[i].split()),
                labels_a=tuple(labels_a),
                labels_b=tuple(labels_b),
            ))
        return samples


class DiffAlignCTFAlignItermax(FeatureExtractionRecognizer):
    """Itermax-based CTFAlign with recovery+buffer (pyramid_hard_lenient2)."""

    def __init__(self, *args, width: int = 10, **kwargs):
        super().__init__(*args, **kwargs)
        self.width = width

    def __str__(self):
        model_name = getattr(getattr(self.pipeline, "model", None), "name_or_path", None)
        if model_name is None:
            model_name = str(self.model_name_or_path)
        return f"DiffAlignCTFAlignItermax(model={model_name}, layer={self.layer}, width={self.width})"

    @torch.no_grad()
    def _predict_all(self, a: List[str], b: List[str], **kwargs) -> List[DifferenceSample]:
        from rsd.recognizers.diff_align_pyramid_itermax import _iter_max

        def itermax_fn(coarse):
            return _iter_max(coarse.cpu().numpy())

        outputs_a = self.encode_batch(a, **kwargs)
        outputs_b = self.encode_batch(b, **kwargs)
        subwords_by_words_a = [self._get_subwords_by_word(s) for s in a]
        subwords_by_words_b = [self._get_subwords_by_word(s) for s in b]
        samples = []
        for i in range(len(a)):
            sim = cos_sim(outputs_a[i], outputs_b[i]).clamp(min=0)
            masked = _pyramid_mask_lenient2(sim, self.width, itermax_fn)
            max_a = masked.max(dim=1).values
            max_b = masked.max(dim=0).values
            labels_a = self._subword_labels_to_word_labels(1 - max_a, subwords_by_words_a[i])
            labels_b = self._subword_labels_to_word_labels(1 - max_b, subwords_by_words_b[i])
            samples.append(DifferenceSample(
                tokens_a=tuple(a[i].split()),
                tokens_b=tuple(b[i].split()),
                labels_a=tuple(labels_a),
                labels_b=tuple(labels_b),
            ))
        return samples
