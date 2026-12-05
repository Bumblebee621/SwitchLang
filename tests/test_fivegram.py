"""Fivegram scoring and benchmark increments must use four preceding characters."""
import json
import math

import marisa_trie
import pytest

from core.quadgram import QuadgramModel
from evaluation.benchmark import EvaluationHarness


def model(tmp_path, order):
    path = tmp_path / 'model.marisa'
    counts = {' a': 30, ' ab': 20, ' abc': 10, ' abcd': 7, 'abcd': 13,
              'abcde': 5, 'bcde': 11, 'bcde ': 3}
    marisa_trie.RecordTrie('<I', [(k, (v,)) for k, v in counts.items()]).save(str(path))
    path.with_suffix('.meta.json').write_text(json.dumps({'order': order, 'vocab_size': 4,
                                                         'total_bigrams': 100}))
    return QuadgramModel(str(path))


def test_fivegram_uses_full_four_character_context(tmp_path):
    m = model(tmp_path, 5)
    assert m.score(' abcde ') == pytest.approx(
        math.log(31 / 116) + math.log(11 / 24) + math.log(8 / 14)
        + math.log(6 / 17) + math.log(4 / 15))
    assert EvaluationHarness._score_incremental_char(m, 'abcd', 'e') == pytest.approx(math.log(6 / 17))


@pytest.mark.parametrize('order', [4, 5])
def test_incremental_scoring_matches_full_score(tmp_path, order):
    m = model(tmp_path, order)
    text = ' abcde '
    total = m.score(text[:4])
    for i in range(4, len(text)):
        total += EvaluationHarness._score_incremental_char(m, text[max(0, i - 4):i], text[i])
        assert total == pytest.approx(m.score(text[:i + 1]), abs=1e-12)


def test_quadgram_scores_keep_existing_formula(tmp_path):
    m = model(tmp_path, 4)
    text = ' abcde '
    expected = math.log(31 / 116)
    for i in range(len(text) - 3):
        expected += math.log((m.count(text[i:i+4]) + 1) / (m.count(text[i:i+3]) + 4))
    assert m.score(text) == expected


def test_builder_keeps_rare_context_denominators_and_filters_words(tmp_path):
    from evaluation.compare_fivegram import build_fivegram
    path = build_fivegram(['abcd'] * 3 + ['abce', 'abčd', 'abcdefghijklmn'], 'en', tmp_path / 'five')
    m = QuadgramModel(path)
    assert m.order == 5
    assert m.count(' abcd') == 3
    assert m.count(' abce') == 0  # Rare fivegram pruned.
    assert m.count('abce') == 1  # Context retained even when rare.
    assert m.count(' abc') == 4
    assert m.count('abčd') == 0
    assert m.count('abcd') == 3  # Over-length word did not contribute.
