# utils/decoding.py
"""
Decoding utilities for lipreading repo.

Exports:
 - GreedyCTCDecoder(labels_map: Dict[str,int], blank: int = 0)
    callable: decoder(logits) -> List[str] where logits can be torch.Tensor (B,T,V) or numpy (B,T,V)
 - greedy_decode_batch(logits_np, inv_labels_map, blank=0) -> List[str]
 - simple_beam_search(log_probs, inv_labels_map, beam_width=5, blank=0) -> List[str]
 - compute_wer(ref, hyp), compute_cer(ref, hyp) (uses editdistance if installed, else pure-Python fallback)
 - collapse_repeats_and_remove_blanks(indices, blank=0)
"""
from typing import List, Dict, Optional, Sequence
import numpy as np

# optional C extension for fast edit distance
try:
    import editdistance  # type: ignore
except Exception:
    editdistance = None

# Try to import torch but keep file usable if torch isn't available at import-time
try:
    import torch
    _TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore
    _TORCH_AVAILABLE = False


def collapse_repeats_and_remove_blanks(indices: Sequence[int], blank: int = 0) -> List[int]:
    """Collapse repeated indices and remove blanks. Works on list/tuple/numpy sequence."""
    out: List[int] = []
    prev = None
    for idx in indices:
        if idx == prev:
            prev = idx
            continue
        prev = idx
        if idx != blank:
            out.append(int(idx))
    return out


def greedy_decode_batch(logits: np.ndarray, inv_labels_map: Dict[int, str], blank: int = 0) -> List[str]:
    """
    Numpy-based greedy decoder.
    logits: numpy array of shape (B, T, C) (can be raw logits or probs)
    inv_labels_map: mapping index -> token (string)
    Returns list[str] of decoded sentences.
    """
    if not isinstance(logits, np.ndarray):
        logits = np.asarray(logits)
    if logits.ndim != 3:
        raise ValueError("logits must be shape (B, T, C)")
    B, T, C = logits.shape
    preds = np.argmax(logits, axis=2)  # (B, T)
    decoded: List[str] = []
    for b in range(B):
        idxs = preds[b].tolist()
        toks = collapse_repeats_and_remove_blanks(idxs, blank=blank)
        chars = [inv_labels_map.get(i, "") for i in toks]
        decoded.append("".join(chars))
    return decoded


class GreedyCTCDecoder:
    """
    Small wrapper class compatible with older code that expects a callable decoder.
    Initialize with labels_map (label->index) or inv_map (index->label).
    - If you pass labels_map (dict label->index), the class constructs an inv_map automatically.
    - blank: index used for CTC blank (default 0).
    Usage:
        decoder = GreedyCTCDecoder(labels_map)
        preds = decoder(logits_tensor)  # logits_tensor: (B,T,V) torch.Tensor or numpy
    """
    def __init__(self, labels_map: Optional[Dict[str, int]] = None, inv_map: Optional[Dict[int, str]] = None, blank: int = 0):
        if inv_map is not None:
            self.inv_map = {int(k): v for k, v in inv_map.items()}
        elif labels_map is not None:
            # labels_map: label -> index
            self.inv_map = {int(v): k for k, v in labels_map.items()}
        else:
            raise ValueError("Provide either labels_map (label->index) or inv_map (index->label).")
        self.blank = int(blank)

    def __call__(self, logits) -> List[str]:
        """
        logits: torch.Tensor (B,T,V) or numpy array (B,T,V). Values can be raw logits or probs.
        Returns List[str] decoded sentences.
        """
        # If torch tensor available and input is tensor, use torch argmax for speed
        if _TORCH_AVAILABLE and isinstance(logits, torch.Tensor):
            preds = torch.argmax(logits, dim=2)  # (B, T)
            preds_cpu = preds.detach().cpu().numpy()
        else:
            preds_cpu = np.argmax(np.asarray(logits), axis=2)
        decoded: List[str] = []
        for seq in preds_cpu:
            toks = collapse_repeats_and_remove_blanks(list(seq), blank=self.blank)
            chars = [self.inv_map.get(int(i), "") for i in toks]
            decoded.append("".join(chars))
        return decoded


# Simple beam search WITHOUT an external language model (for debugging)
def simple_beam_search(log_probs: np.ndarray, inv_labels_map: Dict[int, str], beam_width: int = 5, blank: int = 0) -> List[str]:
    """
    Very simplistic beam search that keeps top-K hypotheses by sum log-prob (no LM).
    log_probs: (B, T, C) numpy log-softmax (or log-probabilities)
    Returns list[str]
    """
    if not isinstance(log_probs, np.ndarray):
        log_probs = np.asarray(log_probs)
    B, T, C = log_probs.shape
    results: List[str] = []
    for b in range(B):
        beams: List[tuple[List[int], float]] = [([], 0.0)]  # (sequence, score)
        for t in range(T):
            new_beams: Dict[tuple, float] = {}
            lp = log_probs[b, t]  # (C,)
            topk = np.argsort(lp)[-beam_width:]
            for seq, sc in beams:
                for idx in topk:
                    new_seq = seq + [int(idx)]
                    new_score = sc + float(lp[int(idx)])
                    key = tuple(new_seq)
                    if key not in new_beams or new_beams[key] < new_score:
                        new_beams[key] = new_score
            # keep top beam_width
            beams = sorted(new_beams.items(), key=lambda x: x[1], reverse=True)[:beam_width]
            beams = [(list(k), v) for k, v in beams]
        best_seq = beams[0][0]
        toks = collapse_repeats_and_remove_blanks(best_seq, blank=blank)
        decoded = "".join(inv_labels_map.get(i, "") for i in toks)
        results.append(decoded)
    return results


# -----------------------
# WER/CER utilities
# -----------------------
def _levenshtein(a: Sequence, b: Sequence) -> int:
    """Classic DP Levenshtein distance for sequences (works for lists of tokens or characters)."""
    n = len(a)
    m = len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    # use two-row DP to save memory
    prev = list(range(m + 1))
    cur = [0] * (m + 1)
    for i in range(1, n + 1):
        cur[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1,         # deletion
                         cur[j - 1] + 1,      # insertion
                         prev[j - 1] + cost)  # substitution
        prev, cur = cur, prev
    return prev[m]


def compute_cer(ref: str, hyp: str) -> float:
    """
    Character error rate: Levenshtein distance on char sequences / len(ref_chars).
    Returns value in [0, 1]. If ref is empty, denominator is max(1, len(ref)) to avoid div-by-zero.
    """
    if ref is None:
        ref = ""
    if hyp is None:
        hyp = ""
    if editdistance is not None:
        dist = editdistance.eval(list(ref), list(hyp))
    else:
        dist = _levenshtein(list(ref), list(hyp))
    denom = max(1, len(ref))
    return float(dist) / float(denom)


def compute_wer(ref: str, hyp: str) -> float:
    """
    Word error rate: Levenshtein distance on word tokens / len(ref_words)
    """
    if ref is None:
        ref = ""
    if hyp is None:
        hyp = ""
    r_words = ref.split()
    h_words = hyp.split()
    if editdistance is not None:
        dist = editdistance.eval(r_words, h_words)
    else:
        dist = _levenshtein(r_words, h_words)
    denom = max(1, len(r_words))
    return float(dist) / float(denom)
