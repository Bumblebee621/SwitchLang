"""Exported recurrent layers must match training, including incremental scoring."""
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from core.neural_model import CharNeuralModel
from evaluation.benchmark import EvaluationHarness
from scripts.train_char_gru import train_model, export_numpy_weights


@pytest.mark.parametrize('num_layers', [1, 3])
def test_export_matches_pytorch_at_every_prefix(num_layers):
    model, info = train_model(['hello', 'world'] * 4, emb_dim=8, hidden_dim=8,
                             epochs=1, num_layers=num_layers, device='cpu')
    with tempfile.TemporaryDirectory() as directory:
        base = str(Path(directory) / 'model')
        export_numpy_weights(model, info, base)
        runtime = CharNeuralModel(base + '.npz', floor=0)
        text = ' hello? '
        ids = torch.tensor([[info['char_to_idx'].get(c, 1) for c in text[:-1]]])
        with torch.no_grad():
            logits, expected_h = model(ids)
        expected = torch.log_softmax(logits, dim=-1)[0].numpy()
        h = runtime.init_state()
        for i, ch in enumerate(text[:-1]):
            actual, h = runtime.step(ch, h)
            np.testing.assert_allclose(actual, expected[i], atol=1e-6)
        np.testing.assert_allclose(np.asarray(h).reshape(num_layers, 8),
                                   expected_h[:, 0].numpy(), atol=1e-6)
        state = EvaluationHarness._neural_start(runtime, '')
        for i, ch in enumerate('Hello'):
            state = EvaluationHarness._neural_advance(runtime, state, ch)
            assert state[0] == runtime.score(' ' + 'Hello'[:i + 1])


def test_case_and_whitespace_duplicates_share_one_fold():
    from evaluation.kfold_cv import unique_lines
    lines = unique_lines(['Hello  WORLD', 'hello world', ' other ', 'OTHER', 'third'])
    assert lines == ['hello world', 'other', 'third']
    for fold in range(3):
        train = {line for i, line in enumerate(lines) if i % 3 != fold}
        test = {line for i, line in enumerate(lines) if i % 3 == fold}
        assert train.isdisjoint(test)


def test_each_fold_trains_both_models_only_on_training_lines(monkeypatch):
    from evaluation import kfold_cv as cv
    from evaluation.benchmark import FPReport, FNReport
    trained_quads, trained_neural, evaluated = [], [], []
    monkeypatch.setattr(cv, 'build_quadgrams_from_lines',
                        lambda lines, *a, **kw: trained_quads.append(list(lines)))
    monkeypatch.setattr(cv, 'save_model_data_to_trie', lambda *a: None)

    def train(words, **kwargs):
        assert kwargs['num_layers'] == 3
        assert 'val_words' not in kwargs  # Held-out fold cannot select the checkpoint.
        trained_neural.append(words)
        return None, None

    def evaluate(kind, lines, lang, *a, **kwargs):
        assert kwargs['en_model_path'] and kwargs['he_model_path']
        evaluated.append(list(lines))
        return FPReport(lang) if kind == 'fp' else FNReport(lang)

    monkeypatch.setattr(cv, 'train_model', train)
    monkeypatch.setattr(cv, 'export_numpy_weights', lambda *a: None)
    monkeypatch.setattr(cv, 'run_test', evaluate)
    cv.run_kfold_evaluation('en', ['FIRST', 'first', 'second', 'third'], k=3,
                            symmetric=True, other_lines=['אחד', 'שניים', 'שלוש'],
                            num_layers=3, mode='standard')
    assert trained_quads == [['second', 'third'], ['שניים', 'שלוש'],
                             ['first', 'third'], ['אחד', 'שלוש'],
                             ['first', 'second'], ['אחד', 'שניים']]
    assert trained_neural == trained_quads
    assert evaluated == [['first']] * 4 + [['second']] * 4 + [['third']] * 4


def test_pool_shuffle_is_seeded_and_precedes_budget_trimming(monkeypatch):
    import random
    from evaluation import kfold_cv as cv
    original = ['first word', 'second word', 'third word', 'fourth word', 'fifth word']
    monkeypatch.setattr(cv, 'load_corpus_lines', lambda *a, **kw: original.copy())
    expected = original.copy()
    random.Random(42).shuffle(expected)
    assert cv.load_pool('en', 'unused', 3, 100, 2, shuffle_seed=42) == expected[:2]
    assert cv.load_pool('en', 'unused', 3, 100, 0, shuffle_seed=42) == expected
    assert original == ['first word', 'second word', 'third word', 'fourth word', 'fifth word']
