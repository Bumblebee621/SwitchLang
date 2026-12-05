"""
train_char_gru.py — Train lightweight character-level GRU sequence models for SwitchLang.

Trains a configurable-depth Char-GRU language model for English and Hebrew, then exports:
1. Compact NumPy weights (.npz) for zero-dependency runtime (~50 KB).
2. Model metadata (.meta.json) with character vocabulary.
3. ONNX model (.onnx) for optional ONNX Runtime acceleration.
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s]: %(message)s')
logger = logging.getLogger(__name__)

if torch.version.hip:
    # ROCm on RDNA2 (e.g. RX 6700 XT, gfx1031): not officially supported; reuse gfx1030
    # kernels, else the first GPU call segfaults. Read lazily by HIP, so this works
    # as long as nothing has touched the GPU yet.
    os.environ.setdefault('HSA_OVERRIDE_GFX_VERSION', '10.3.0')
    # MIOpen's fused GRU backward fails there (miopenStatusUnknownError); native kernels work.
    torch.backends.cudnn.enabled = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.build_quadgrams import ALLOWED_EN, ALLOWED_HE

# Character vocabularies: the same keyboard-typeable sets the quadgram counts. Sorted so
# char_to_idx is stable across runs (set order of str varies with hash randomization).
EN_CHARS = sorted(ALLOWED_EN)
HE_CHARS = sorted(ALLOWED_HE)

# Training hyperparameters of the shipped model: the single definition every trainer,
# k-fold run and tuner baseline reads. Change it here (after a tuning run) and nowhere else.
GRU_HPARAMS = {
    'emb_dim': 32,
    'hidden_dim': 96,
    'num_layers': 1,
    'dropout': 0.05,
    'lr': 0.004,
    'weight_decay': 1e-4,
    'batch_size': 512,
    'epochs': 4,
    'cosine': False,   # cosine-decay lr to 0 over all training steps; off = constant lr
}


class CharGRU(nn.Module):
    """Compact stacked character GRU language model with dropout regularization."""

    def __init__(self, vocab_size, emb_dim, hidden_dim, dropout, num_layers=1):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim

        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, h=None):
        """Forward pass.
        
        Args:
            x: Tensor of shape (batch, seq_len)
            h: Optional initial hidden state (num_layers, batch, hidden_dim)
            
        Returns:
            logits: Tensor of shape (batch, seq_len, vocab_size)
            h_n: Final hidden state
        """
        embeds = self.drop(self.emb(x))
        out, h_n = self.gru(embeds, h)
        out = self.drop(out)
        logits = self.fc(out)
        return logits, h_n


class WordDataset(Dataset):
    """Dataset of padded character sequences for language modeling."""

    def __init__(self, words, char_to_idx, max_len=14):
        self.samples = []
        unk_idx = char_to_idx.get('<unk>', 1)
        
        for w in words:
            # Padded with spaces: ' word '
            seq = ' ' + w.strip() + ' '
            if len(seq) > max_len:
                seq = seq[:max_len]
            token_ids = [char_to_idx.get(ch, unk_idx) for ch in seq]
            self.samples.append(token_ids)

        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def pad_collate(batch):
    """Collate function that pads sequences to uniform length."""
    max_len = max(len(s) for s in batch)
    padded = np.zeros((len(batch), max_len), dtype=np.int64)
    for i, s in enumerate(batch):
        padded[i, :len(s)] = s

    x = torch.tensor(padded[:, :-1], dtype=torch.long)
    y = torch.tensor(padded[:, 1:], dtype=torch.long)
    return x, y


def load_words_from_corpus(corpus_path, max_words=500_000, allowed_chars=None):
    """Extract filtered words from corpus file."""
    logger.info("Reading corpus from %s ...", corpus_path)
    words = []
    allowed_set = set(allowed_chars) if allowed_chars else None

    with open(corpus_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip().lower()
            if not line:
                continue
            for w in line.split():
                if len(w) > 12:  # same cap as build_quadgrams
                    continue
                if any('\u0591' <= ch <= '\u05C7' for ch in w):
                    continue
                if allowed_set and any(ch not in allowed_set for ch in w):
                    continue
                words.append(w)
                if len(words) >= max_words:
                    break
            if len(words) >= max_words:
                break

    logger.info("Loaded %d words from %s", len(words), corpus_path)
    return words


def train_model(words, lang='en', val_words=None, device=None, seed=0, **hparams):
    """Train the CharGRU model and return (model, vocab_info).

    *hparams* override GRU_HPARAMS key by key; anything else is a typo and raises.
    """
    unknown = hparams.keys() - GRU_HPARAMS.keys()
    if unknown:
        raise TypeError(f"unknown hyperparameters: {sorted(unknown)}")
    hp = {**GRU_HPARAMS, **hparams}
    emb_dim, hidden_dim, dropout = hp['emb_dim'], hp['hidden_dim'], hp['dropout']
    lr, weight_decay, batch_size, epochs = hp['lr'], hp['weight_decay'], hp['batch_size'], hp['epochs']
    torch.manual_seed(seed)
    raw_chars = EN_CHARS if lang == 'en' else HE_CHARS
    
    # Vocabulary: 0 = <pad>, 1 = <unk>, followed by characters
    char_list = ['<pad>', '<unk>'] + raw_chars
    char_to_idx = {ch: i for i, ch in enumerate(char_list)}
    idx_to_char = {i: ch for i, ch in enumerate(char_list)}
    vocab_size = len(char_list)

    logger.info("Training %s CharGRU (vocab_size=%d, emb=%d, hidden=%d, drop=%.2f, lr=%.4f) on %d words ...",
                lang, vocab_size, emb_dim, hidden_dim, dropout, lr, len(words))

    dataset = WordDataset(words, char_to_idx)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=pad_collate)

    val_loader = None
    if val_words:
        val_dataset = WordDataset(val_words, char_to_idx)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=pad_collate)

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CharGRU(vocab_size, emb_dim, hidden_dim, dropout=dropout, num_layers=hp['num_layers']).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loader))
                 if hp['cosine'] else None)

    model.train()
    start_time = time.time()
    best_val_loss = float('inf')
    best_state = None
    final_train_loss = 0.0

    for epoch in range(epochs):
        total_loss = 0.0
        total_batches = 0
        model.train()
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits, _ = model(x_batch)
            loss = criterion(logits.view(-1, vocab_size), y_batch.view(-1))
            loss.backward()
            optimizer.step()
            if scheduler:
                scheduler.step()

            total_loss += loss.item()
            total_batches += 1

        final_train_loss = total_loss / max(total_batches, 1)

        val_loss = None
        if val_loader:
            model.eval()
            v_loss = 0.0
            v_batches = 0
            with torch.no_grad():
                for x_b, y_b in val_loader:
                    x_b = x_b.to(device)
                    y_b = y_b.to(device)
                    logits, _ = model(x_b)
                    l = criterion(logits.view(-1, vocab_size), y_b.view(-1))
                    v_loss += l.item()
                    v_batches += 1
            val_loss = v_loss / max(v_batches, 1)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        elapsed = time.time() - start_time
        val_str = f" | Val: {val_loss:.4f}" if val_loss is not None else ""
        logger.info("[%s Epoch %d/%d] Loss: %.4f%s (Elapsed: %.1fs)",
                    lang, epoch + 1, epochs, final_train_loss, val_str, elapsed)

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    # Add-1 frequency of every next-character target (word chars and the closing space), the
    # fallback distribution CharNeuralModel mixes in so no character's probability reaches zero.
    unigram = np.ones(vocab_size)
    unigram[0] = 0.0
    for w in words:
        for ch in w.strip() + ' ':
            unigram[char_to_idx.get(ch, 1)] += 1
    unigram /= unigram.sum()

    vocab_info = {
        'lang': lang,
        'vocab_size': vocab_size,
        **hp,
        'char_to_idx': char_to_idx,
        'idx_to_char': idx_to_char,
        'pad_idx': 0,
        'unk_idx': 1,
        'unigram': unigram.tolist(),
        'train_loss': final_train_loss,
        # None when nothing was held out: the training loss is not a validation score.
        'val_loss': best_val_loss if val_loader else None,
    }
    return model.cpu(), vocab_info


def export_numpy_weights(model, vocab_info, output_base):
    """Export model weights to .npz and metadata to .meta.json."""
    state = model.state_dict()

    npz_path = f"{output_base}.npz"
    meta_path = f"{output_base}.meta.json"

    weights = {
        'emb': state['emb.weight'].numpy(),
        'weight_fc': state['fc.weight'].numpy(),
        'bias_fc': state['fc.bias'].numpy(),
    }

    for layer in range(model.gru.num_layers):
        suffix = '' if layer == 0 else f'_l{layer}'
        for name in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh'):
            weights[name + suffix] = state[f'gru.{name}_l{layer}'].numpy()

    np.savez_compressed(npz_path, **weights)
    file_size_kb = os.path.getsize(npz_path) / 1024
    logger.info("Saved NumPy weights: %s (%.1f KB)", npz_path, file_size_kb)

    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(vocab_info, f, ensure_ascii=False, indent=2)
    logger.info("Saved metadata: %s", meta_path)


def export_onnx(model, vocab_info, output_base):
    """Export PyTorch model to ONNX."""
    onnx_path = f"{output_base}.onnx"
    dummy_input = torch.tensor([[1, 2, 3]], dtype=torch.long)
    dummy_h = torch.zeros(model.gru.num_layers, 1, vocab_info['hidden_dim'])

    try:
        torch.onnx.export(
            model,
            (dummy_input, dummy_h),
            onnx_path,
            input_names=['input_chars', 'hidden_in'],
            output_names=['logits', 'hidden_out'],
            dynamic_axes={
                'input_chars': {0: 'batch', 1: 'seq_len'},
                'hidden_in': {1: 'batch'},
                'logits': {0: 'batch', 1: 'seq_len'},
                'hidden_out': {1: 'batch'}
            },
            opset_version=14
        )
        file_size_kb = os.path.getsize(onnx_path) / 1024
        logger.info("Saved ONNX model: %s (%.1f KB)", onnx_path, file_size_kb)
    except Exception as e:
        logger.warning("Could not export ONNX model: %s", e)


def main():
    parser = argparse.ArgumentParser(description="Train lightweight Char-GRU models for SwitchLang")
    parser.add_argument('--data-dir', default='data', help="Data directory containing corpora")
    parser.add_argument('--max-words', type=int, default=500_000, help="Word sample size per language")
    for key, value in GRU_HPARAMS.items():
        kind = {'action': argparse.BooleanOptionalAction} if isinstance(value, bool) else {'type': type(value)}
        parser.add_argument('--' + key.replace('_', '-'), default=value, help=f"default: {value} (GRU_HPARAMS)", **kind)
    parser.add_argument('--lang', choices=['en', 'he', 'both'], default='both', help="Language to train")
    parser.add_argument('--val-frac', type=float, default=0.05,
                        help="Fraction of words held out (from the end of the corpus) for validation; 0 disables (default: 0.05)")
    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    languages = ['en', 'he'] if args.lang == 'both' else [args.lang]

    for lang in languages:
        corpus_name = f"{lang}_corpus.txt"
        corpus_path = os.path.join(data_dir, corpus_name)
        if not os.path.exists(corpus_path):
            logger.error("Corpus not found: %s", corpus_path)
            continue

        raw_chars = EN_CHARS if lang == 'en' else HE_CHARS
        words = load_words_from_corpus(corpus_path, max_words=args.max_words, allowed_chars=raw_chars)
        # Hold out the corpus tail rather than a shuffled sample, so words from one line don't straddle the split.
        n_val = int(len(words) * args.val_frac)
        train_words, val_words = (words[:-n_val], words[-n_val:]) if n_val else (words, None)
        model, vocab_info = train_model(
            train_words,
            lang=lang,
            val_words=val_words,
            **{key: getattr(args, key) for key in GRU_HPARAMS},
        )

        output_base = os.path.join(data_dir, f"{lang}_char_gru")
        export_numpy_weights(model, vocab_info, output_base)
        export_onnx(model, vocab_info, output_base)


if __name__ == '__main__':
    main()
