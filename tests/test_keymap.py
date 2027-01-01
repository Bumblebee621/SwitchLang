"""Tests for EN↔HE character mapping and shadow translation."""

import string

from core.keymap import EN_TO_HE, EN_TO_HE_FULL, HE_TO_EN_FULL, shadow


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
