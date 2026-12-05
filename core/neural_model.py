"""
neural_model.py — Lightweight character-level GRU neural sequence model for SwitchLang.

Loads pre-trained GRU weights (.npz) and computes log-probability scores using
pure NumPy for ultra-fast, zero-dependency inference (~15 microseconds per step).
"""

import json
import logging
import os
import numpy as np

logger = logging.getLogger(__name__)

# Weight of the unigram fallback in P = (1 - λ)·P_gru + λ·P_unigram; bounds the cost of any
# single character the way add-1 smoothing does for the quadgram. Not tuned yet.
UNIGRAM_FLOOR = 0.05


def _sigmoid(x):
    """Numerically stable sigmoid."""
    x_clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def _log_softmax(x):
    """Numerically stable log_softmax for a 1D vector."""
    m = np.max(x)
    lse = m + np.log(np.sum(np.exp(x - m)))
    return x - lse


class CharNeuralModel:
    """Character-level neural language model backed by a stacked GRU in pure NumPy."""

    def __init__(self, model_path, floor=UNIGRAM_FLOOR):
        """Load CharGRU weights and metadata.
        
        Args:
            model_path: Path to the .npz file (e.g. data/en_char_gru.npz) or base name.
        """
        if not model_path.endswith('.npz'):
            base, _ = os.path.splitext(model_path)
            model_path = f"{base}.npz"

        self.path = model_path
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Neural model file not found: {model_path}")

        meta_path = model_path[:-4] + '.meta.json'
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Neural model metadata not found: {meta_path}")

        with open(meta_path, 'r', encoding='utf-8') as f:
            self.meta = json.load(f)

        self.lang = self.meta.get('lang', 'en')
        self.vocab_size = self.meta['vocab_size']
        self.emb_dim = self.meta['emb_dim']
        self.hidden_dim = self.meta['hidden_dim']
        self.num_layers = self.meta.get('num_layers', 1)
        self.char_to_idx = self.meta['char_to_idx']
        self.unk_idx = self.meta.get('unk_idx', 1)
        self.pad_idx = self.meta.get('pad_idx', 0)
        # Models trained before the unigram table was saved score without a floor.
        unigram = self.meta.get('unigram')
        self._floor = None if unigram is None or not floor else floor * np.asarray(unigram)
        self._keep = 1.0 - floor

        # Load NumPy weights
        weights = np.load(model_path)
        self.emb = weights['emb']                      # (V, E)
        self.weight_fc = weights['weight_fc']
        self.bias_fc = weights['bias_fc']
        self.layers = []
        for layer in range(self.num_layers):
            suffix = '' if layer == 0 else f'_l{layer}'
            self.layers.append(tuple(weights[name + suffix] for name in
                                     ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh')))

        # Keep the legacy one-layer state shape for existing callers.
        shape = (self.hidden_dim,) if self.num_layers == 1 else (self.num_layers, self.hidden_dim)
        self._initial_h = np.zeros(shape, dtype=np.float32)

    def _next_log_probs(self, logits):
        """Log P(next char), mixed with the unigram fallback when the model carries one."""
        log_probs = _log_softmax(logits)
        if self._floor is None:
            return log_probs
        return np.log(self._keep * np.exp(log_probs) + self._floor)

    def init_state(self):
        """Return a fresh initial hidden state vector."""
        return self._initial_h.copy()

    def step(self, char, h_prev):
        """Return next-character log probabilities and one hidden state per layer."""
        token_id = self.char_to_idx.get(char, self.unk_idx)
        x = self.emb[token_id]
        previous = h_prev.reshape(self.num_layers, self.hidden_dim)
        states = []
        for h, (w_ih, w_hh, b_ih, b_hh) in zip(previous, self.layers):
            ir, iz, inn = np.split(w_ih @ x + b_ih, 3)
            hr, hz, hn = np.split(w_hh @ h + b_hh, 3)
            r, z = _sigmoid(ir + hr), _sigmoid(iz + hz)
            n = np.tanh(inn + r * hn)
            x = (1.0 - z) * n + z * h
            states.append(x)
        h_next = states[0] if self.num_layers == 1 else np.stack(states)
        return self._next_log_probs(self.weight_fc @ x + self.bias_fc), h_next

    def score(self, text):
        """Compute the log-probability score of a string.
        
        Matches QuadgramModel.score(text) interface for seamless drop-in compatibility.
        
        Args:
            text: The text string to score (typically padded with spaces like ' word ').
            
        Returns:
            float log-probability (higher = more likely in this language).
        """
        if len(text) < 2:
            return 0.0

        text = text.lower()
        h = self.init_state()
        total_log_prob = 0.0
        for char, next_char in zip(text, text[1:]):
            log_probs, h = self.step(char, h)
            total_log_prob += float(log_probs[self.char_to_idx.get(next_char, self.unk_idx)])

        return total_log_prob


class EnsembleNeuralModel:
    """Mean of several CharNeuralModels' next-character probabilities (e.g. one per seed).

    Drop-in for CharNeuralModel: same init_state/step/score/char_to_idx/unk_idx, but the
    hidden state is a list holding one state per member.
    """

    def __init__(self, models):
        if not models:
            raise ValueError("EnsembleNeuralModel needs at least one model")
        if any(m.char_to_idx != models[0].char_to_idx for m in models[1:]):
            raise ValueError("Ensemble members must share the same char_to_idx vocabulary")
        self.models = list(models)
        first = self.models[0]
        self.lang, self.char_to_idx = first.lang, first.char_to_idx
        self.unk_idx, self.pad_idx = first.unk_idx, first.pad_idx

    def init_state(self):
        return [m.init_state() for m in self.models]

    def step(self, char, h_prev):
        """Return (log of the members' mean probability, list of new member states)."""
        outs = [m.step(char, h) for m, h in zip(self.models, h_prev)]
        stacked = np.stack([lp for lp, _ in outs])
        top = stacked.max(axis=0)
        log_probs = top + np.log(np.exp(stacked - top).sum(axis=0)) - np.log(len(outs))
        return log_probs, [h for _, h in outs]

    def score(self, text):
        """Same convention as CharNeuralModel.score, built on step()."""
        if len(text) < 2:
            return 0.0
        text = text.lower()
        h, total = self.init_state(), 0.0
        for ch, nxt in zip(text, text[1:]):
            log_probs, h = self.step(ch, h)
            total += float(log_probs[self.char_to_idx.get(nxt, self.unk_idx)])
        return total


def load_neural_models(data_dir):
    """Load English and Hebrew CharNeuralModel instances from data directory.
    
    Args:
        data_dir: Path to the data/ directory.
        
    Returns:
        Dict of {'en': CharNeuralModel, 'he': CharNeuralModel}
    """
    en_path = os.path.join(data_dir, 'en_char_gru.npz')
    he_path = os.path.join(data_dir, 'he_char_gru.npz')

    if not os.path.exists(en_path):
        raise FileNotFoundError(f"English neural model not found: {en_path}")
    if not os.path.exists(he_path):
        raise FileNotFoundError(f"Hebrew neural model not found: {he_path}")

    return {
        'en': CharNeuralModel(en_path),
        'he': CharNeuralModel(he_path)
    }
