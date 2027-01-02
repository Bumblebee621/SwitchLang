"""Tests for EN↔HE character mapping, VK conversion, and benchmark parity."""

import json
import string

import marisa_trie
import pytest

from core.keymap import (
    CHAR_TO_VK_EN,
    CHAR_TO_VK_HE,
    EN_TO_HE,
    EN_TO_HE_FULL,
    HE_TO_EN_FULL,
    VK_TO_CHARS,
    VK_TO_CHARS_SHIFT,
    get_both_chars,
    shadow,
    vk_to_char,
)
from core.quadgram import QuadgramModel
from evaluation.benchmark import _HOOK_CHARS, TYPEABLE, EvaluationHarness, hook_words


def _write_small_model(tmp_path, counts, vocab_size=26):
    trie = marisa_trie.RecordTrie('<I', [(ng, (c,)) for ng, c in counts.items()])
    marisa_path = tmp_path / 'parity_quadgrams.marisa'
    trie.save(str(marisa_path))
    total_bigrams = sum(c for ng, c in counts.items() if len(ng) == 2)
    bigram_first_totals = {}
    for ng, c in counts.items():
        if len(ng) == 2:
            bigram_first_totals[ng[0]] = bigram_first_totals.get(ng[0], 0) + c
    meta = {
        'vocab_size': vocab_size,
        'total_bigrams': total_bigrams,
        'bigram_first_totals': bigram_first_totals,
    }
    (tmp_path / 'parity_quadgrams.meta.json').write_text(json.dumps(meta), encoding='utf-8')
    return QuadgramModel(str(marisa_path))


def test_he_to_en_shadow_maps_to_lowercase():
    assert shadow('שלום', 'he_to_en') == 'akuo'
    assert shadow(shadow('hello', 'en_to_he'), 'he_to_en') == 'hello'


def test_he_to_en_roundtrip_all_lowercase_letters():
    assert shadow(shadow(string.ascii_lowercase, 'en_to_he'), 'he_to_en') == string.ascii_lowercase


def test_en_to_he_still_maps_uppercase_letters():
    assert shadow('AKUO', 'en_to_he') == 'שלום'
    assert EN_TO_HE_FULL['A'] == 'ש'
    assert HE_TO_EN_FULL['ש'] == 'a'


def test_punctuation_mappings_preserved():
    assert shadow("תץ.ף,", 'he_to_en') == ",./;'"
    assert shadow("/'", 'he_to_en') == 'qw'
    assert shadow('<>?:"', 'he_to_en') == '<>?:"'
    for en_ch, he_ch in EN_TO_HE.items():
        assert HE_TO_EN_FULL[he_ch] == en_ch


@pytest.mark.parametrize(
    ('shifted', 'caps_lock', 'expected_en', 'expected_he'),
    [
        (False, False, 'a', 'ש'),
        (True, False, 'A', 'ש'),
        (False, True, 'A', 'ש'),
        (True, True, 'a', 'ש'),
    ],
)
def test_get_both_chars_capslock_xor_shift_on_alpha(shifted, caps_lock, expected_en, expected_he):
    assert get_both_chars(0x41, shifted, caps_lock) == (expected_en, expected_he)
    assert vk_to_char(0x41, shifted, layout='en', caps_lock=caps_lock) == expected_en
    assert vk_to_char(0x41, shifted, layout='he', caps_lock=caps_lock) == expected_he


@pytest.mark.parametrize(
    ('vk_code', 'unshifted_pair', 'shifted_pair'),
    [
        (0xBA, (';', 'ף'), (':', ':')),
        (0xBC, (',', 'ת'), ('<', '<')),
        (0xBE, ('.', 'ץ'), ('>', '>')),
        (0xBF, ('/', '.'), ('?', '?')),
        (0xDE, ("'", ','), ('"', '"')),
    ],
)
def test_get_both_chars_capslock_does_not_shift_punctuation(vk_code, unshifted_pair, shifted_pair):
    assert get_both_chars(vk_code, shifted=False, caps_lock=False) == unshifted_pair
    assert get_both_chars(vk_code, shifted=False, caps_lock=True) == unshifted_pair
    assert get_both_chars(vk_code, shifted=True, caps_lock=False) == shifted_pair
    assert get_both_chars(vk_code, shifted=True, caps_lock=True) == shifted_pair


@pytest.mark.parametrize(
    ('vk_code', 'expected'),
    [
        (0x20, (' ', ' ')),
        (0x0D, ('\n', '\n')),
        (0x09, ('\t', '\t')),
    ],
)
@pytest.mark.parametrize(('shifted', 'caps_lock'), [(False, False), (True, True)])
def test_get_both_chars_whitespace_control_vks(vk_code, expected, shifted, caps_lock):
    assert get_both_chars(vk_code, shifted=shifted, caps_lock=caps_lock) == expected
    assert vk_to_char(vk_code, shifted=shifted, layout='en', caps_lock=caps_lock) == expected[0]
    assert vk_to_char(vk_code, shifted=shifted, layout='he', caps_lock=caps_lock) == expected[1]


@pytest.mark.parametrize('vk_code', [0x00, 0x30, 0x31, 0xFF])
def test_get_both_chars_and_vk_to_char_unmapped_vks(vk_code):
    assert get_both_chars(vk_code, shifted=False, caps_lock=False) == (None, None)
    assert vk_to_char(vk_code, shifted=False, layout='en', caps_lock=False) is None
    assert vk_to_char(vk_code, shifted=False, layout='he', caps_lock=False) is None


@pytest.mark.parametrize(
    ('vk_code', 'expected'),
    [
        (0x31, ('!', '!')),
        (0x39, ('(', ')')),
        (0x30, (')', '(')),
    ],
)
def test_get_both_chars_shifted_punctuation_delimiters(vk_code, expected):
    assert get_both_chars(vk_code, shifted=True, caps_lock=False) == expected
    assert get_both_chars(vk_code, shifted=True, caps_lock=True) == expected
    assert get_both_chars(vk_code, shifted=False, caps_lock=False) == (None, None)


def test_char_to_vk_includes_punctuation_delimiters():
    assert CHAR_TO_VK_EN['!'] == (0x31, True)
    assert CHAR_TO_VK_HE['!'] == (0x31, True)
    assert CHAR_TO_VK_EN['('] == (0x39, True)
    assert CHAR_TO_VK_EN[')'] == (0x30, True)
    assert CHAR_TO_VK_HE[')'] == (0x39, True)
    assert CHAR_TO_VK_HE['('] == (0x30, True)


@pytest.mark.parametrize(('ch', 'entry'), sorted(CHAR_TO_VK_EN.items()))
def test_char_to_vk_en_roundtrips_with_vk_tables(ch, entry):
    vk, needs_shift = entry

    assert vk_to_char(vk, needs_shift, layout='en', caps_lock=False) == ch


@pytest.mark.parametrize(('ch', 'entry'), sorted(CHAR_TO_VK_HE.items()))
def test_char_to_vk_he_roundtrips_with_vk_tables(ch, entry):
    vk, needs_shift = entry

    assert vk_to_char(vk, needs_shift, layout='he', caps_lock=False) == ch


def test_benchmark_hook_chars_match_keymap_vk_tables():
    expected_en = {pair[0] for table in (VK_TO_CHARS, VK_TO_CHARS_SHIFT) for pair in table.values()}
    expected_he = {pair[1] for table in (VK_TO_CHARS, VK_TO_CHARS_SHIFT) for pair in table.values()}

    assert _HOOK_CHARS['en'] == expected_en
    assert _HOOK_CHARS['he'] == expected_he


def test_benchmark_typeable_contains_all_hook_chars():
    assert _HOOK_CHARS['en'] <= TYPEABLE['en']
    assert _HOOK_CHARS['he'] <= TYPEABLE['he']


@pytest.mark.parametrize(
    ('line', 'lang', 'expected'),
    [
        ('hello 123 world! foo2bar', 'en', ['hello', 'world', 'foo', 'bar']),
        ('שלום 456 עולם@ @#$', 'he', ['שלום', 'עולם']),
        ('a,b;c/d', 'en', ['a,b;c/d']),
    ],
)
def test_benchmark_hook_words_matches_vk_bufferable_chars(line, lang, expected):
    assert hook_words(line, lang) == expected


@pytest.mark.parametrize(
    ('prefix', 'new_char'),
    [
        (' hel', 'l'),
        ('hell', 'o'),
        ('ello', ' '),
        (' xyz', 'w'),
    ],
)
def test_benchmark_incremental_char_matches_quadgram_score_delta(tmp_path, prefix, new_char):
    model = _write_small_model(
        tmp_path,
        {
            ' h': 10, ' he': 8, ' hel': 6,
            'he': 8, 'hel': 6, 'hell': 5,
            'el': 6, 'ell': 5, 'ello': 4,
            'll': 5, 'llo': 4, 'llo ': 3,
        },
        vocab_size=26,
    )

    inc = EvaluationHarness._score_incremental_char(model, prefix[-3:], new_char)
    expected_delta = model.score(prefix + new_char) - model.score(prefix)

    assert inc == pytest.approx(expected_delta)
