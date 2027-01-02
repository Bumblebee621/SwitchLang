"""Tests for core.quadgram MARISA-trie language model loading and scoring."""

import json
import math

import marisa_trie
import pytest

from core.quadgram import QuadgramModel, load_models


def _write_model(
    directory,
    stem,
    counts,
    *,
    vocab_size=10,
    total_bigrams=None,
    bigram_first_totals=None,
):
    """Build a real .marisa RecordTrie and matching .meta.json in *directory*."""
    items = [(ngram, (count,)) for ngram, count in counts.items()]
    trie = marisa_trie.RecordTrie('<I', items)
    marisa_path = directory / f'{stem}.marisa'
    trie.save(str(marisa_path))

    if total_bigrams is None:
        total_bigrams = sum(c for ng, c in counts.items() if len(ng) == 2)
    if bigram_first_totals is None:
        bigram_first_totals = {}
        for ng, c in counts.items():
            if len(ng) == 2:
                bigram_first_totals[ng[0]] = bigram_first_totals.get(ng[0], 0) + c

    meta = {
        'vocab_size': vocab_size,
        'total_bigrams': total_bigrams,
        'bigram_first_totals': bigram_first_totals,
    }
    meta_path = directory / f'{stem}.meta.json'
    meta_path.write_text(json.dumps(meta), encoding='utf-8')
    return marisa_path


def test_load_model_with_marisa_suffix(tmp_path):
    marisa_path = _write_model(tmp_path, 'en_quadgrams', {'th': 5}, vocab_size=12, total_bigrams=20)

    model = QuadgramModel(str(marisa_path))

    assert model.path == str(marisa_path)
    assert model.vocab_size == 12
    assert model.total_bigrams == 20
    assert model.count('th') == 5


@pytest.mark.parametrize('passed_name', ['en_quadgrams', 'en_quadgrams.json'])
def test_load_model_without_marisa_suffix_resolves_to_marisa(tmp_path, passed_name):
    marisa_path = _write_model(tmp_path, 'en_quadgrams', {'he': 7})

    model = QuadgramModel(str(tmp_path / passed_name))

    assert model.path == str(marisa_path)
    assert model.count('he') == 7


def test_load_model_missing_marisa_raises_file_not_found(tmp_path):
    missing_path = tmp_path / 'missing_quadgrams.marisa'

    with pytest.raises(FileNotFoundError, match='Model file not found'):
        QuadgramModel(str(missing_path))


def test_load_model_missing_meta_json_raises_file_not_found(tmp_path):
    marisa_path = _write_model(tmp_path, 'en_quadgrams', {'th': 5})
    (tmp_path / 'en_quadgrams.meta.json').unlink()

    with pytest.raises(FileNotFoundError, match='Metadata file not found'):
        QuadgramModel(str(marisa_path))


def test_count_returns_stored_frequency_and_zero_for_oov(tmp_path):
    marisa_path = _write_model(tmp_path, 'en_quadgrams', {'the': 42, 'hell': 9})
    model = QuadgramModel(str(marisa_path))

    assert model.count('the') == 42
    assert model.count('hell') == 9
    assert model.count('zzzz') == 0


@pytest.mark.parametrize('text', ['', 'a', 'ש'])
def test_score_short_text_under_two_chars_returns_zero(tmp_path, text):
    marisa_path = _write_model(tmp_path, 'en_quadgrams', {'ab': 5})
    model = QuadgramModel(str(marisa_path))

    assert model.score(text) == 0.0


def test_score_two_char_bigram_fallback_and_oov(tmp_path):
    marisa_path = _write_model(
        tmp_path,
        'en_quadgrams',
        {'th': 4, 'to': 2},
        vocab_size=10,
        bigram_first_totals={'t': 6},
    )
    model = QuadgramModel(str(marisa_path))

    known_score = model.score('th')
    oov_first_char_score = model.score('zz')

    assert known_score == pytest.approx(math.log((4 + 1) / (6 + 10)))
    assert oov_first_char_score == pytest.approx(math.log((0 + 1) / (0 + 10)))


def test_score_three_char_trigram_fallback_and_oov(tmp_path):
    marisa_path = _write_model(
        tmp_path,
        'en_quadgrams',
        {'th': 8, 'the': 3},
        vocab_size=10,
    )
    model = QuadgramModel(str(marisa_path))

    known_score = model.score('the')
    oov_score = model.score('xyz')

    assert known_score == pytest.approx(math.log((3 + 1) / (8 + 10)))
    assert oov_score == pytest.approx(math.log((0 + 1) / (0 + 10)))


def test_score_four_plus_chars_uses_first_bigram_and_sliding_quadgrams(tmp_path):
    marisa_path = _write_model(
        tmp_path,
        'en_quadgrams',
        {
            'he': 5,
            'hel': 4,
            'hell': 3,
            'ell': 2,
            'ello': 1,
        },
        vocab_size=10,
        total_bigrams=20,
    )
    model = QuadgramModel(str(marisa_path))

    expected = (
        math.log((5 + 1) / (20 + 10 ** 2))
        + math.log((3 + 1) / (4 + 10))
        + math.log((1 + 1) / (2 + 10))
    )
    assert model.score('hello') == pytest.approx(expected)


def test_score_four_plus_chars_oov_smoothing(tmp_path):
    marisa_path = _write_model(
        tmp_path,
        'en_quadgrams',
        {'ab': 5},
        vocab_size=10,
        total_bigrams=5,
    )
    model = QuadgramModel(str(marisa_path))

    expected = math.log(1 / (5 + 10 ** 2)) + math.log(1 / 10) + math.log(1 / 10)
    assert model.score('zzzzz') == pytest.approx(expected)


@pytest.mark.parametrize('sample', ['TH', 'THE', 'HELLO'])
def test_score_lowercases_input(tmp_path, sample):
    marisa_path = _write_model(
        tmp_path,
        'en_quadgrams',
        {'th': 4, 'the': 3, 'he': 5, 'hel': 4, 'hell': 3, 'ell': 2, 'ello': 1},
        vocab_size=10,
    )
    model = QuadgramModel(str(marisa_path))

    assert model.score(sample) == pytest.approx(model.score(sample.lower()))


def test_load_models_skips_so_when_disabled(tmp_path):
    _write_model(tmp_path, 'en_quadgrams', {'th': 5})
    _write_model(tmp_path, 'he_quadgrams', {'של': 5})
    _write_model(tmp_path, 'so_quadgrams', {'de': 5})

    models = load_models(str(tmp_path), load_so=False)

    assert set(models.keys()) == {'en', 'he'}
    assert models.get('so') is None


def test_load_models_loads_so_when_present(tmp_path):
    _write_model(tmp_path, 'en_quadgrams', {'th': 5})
    _write_model(tmp_path, 'he_quadgrams', {'של': 5})
    _write_model(tmp_path, 'so_quadgrams', {'def': 9})

    models = load_models(str(tmp_path), load_so=True)

    assert set(models.keys()) == {'en', 'he', 'so'}
    assert models['so'].count('def') == 9


def test_load_models_falls_back_when_so_missing(tmp_path):
    _write_model(tmp_path, 'en_quadgrams', {'th': 5})
    _write_model(tmp_path, 'he_quadgrams', {'של': 5})

    models = load_models(str(tmp_path), load_so=True)

    assert set(models.keys()) == {'en', 'he'}
    assert models.get('so') is None
