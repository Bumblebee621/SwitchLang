"""
keymap.py — EN↔HE physical keyboard mapping tables.

Maps each printable character on a US QWERTY layout to its Hebrew Standard
(SI-1452) counterpart and vice versa, based on the same physical key press.
"""

# US QWERTY → Hebrew Standard mapping (same physical key)
# Lowercase letters
EN_TO_HE = {
    'q': '/',  'w': '\'', 'e': 'ק',  'r': 'ר',  't': 'א',
    'y': 'ט',  'u': 'ו',  'i': 'ן',  'o': 'ם',  'p': 'פ',
    'a': 'ש',  's': 'ד',  'd': 'ג',  'f': 'כ',  'g': 'ע',
    'h': 'י',  'j': 'ח',  'k': 'ל',  'l': 'ך',
    'z': 'ז',  'x': 'ס',  'c': 'ב',  'v': 'ה',  'b': 'נ',
    'n': 'מ',  'm': 'צ',
    ',': 'ת',  '.': 'ץ',  '/': '.',
    ';': 'ף',  '\'': ',',
}

# Shifted keys: Hebrew has no uppercase, and Israeli Q/W punctuation does not change under Shift.
EN_TO_HE_SHIFT = {
    'Q': '/',  'W': '\'', 'E': 'ק',  'R': 'ר',  'T': 'א',
    'Y': 'ט',  'U': 'ו',  'I': 'ן',  'O': 'ם',  'P': 'פ',
    'A': 'ש',  'S': 'ד',  'D': 'ג',  'F': 'כ',  'G': 'ע',
    'H': 'י',  'J': 'ח',  'K': 'ל',  'L': 'ך',
    'Z': 'ז',  'X': 'ס',  'C': 'ב',  'V': 'ה',  'B': 'נ',
    'N': 'מ',  'M': 'צ',
    '<': '<',  '>': '>',  '?': '?',
    ':': ':',  '"': '"',
}

# Build full EN↔HE maps (merged unshifted and shifted; reverse prefers unshifted/lowercase)
EN_TO_HE_FULL = EN_TO_HE | EN_TO_HE_SHIFT
HE_TO_EN_FULL = {v: k for k, v in (EN_TO_HE_SHIFT | EN_TO_HE).items()}

# Virtual key code to character mapping for scan-code based lookup
# Maps VK codes to (en_char, he_char) for unshifted state
VK_TO_CHARS = {
    0x41: ('a', 'ש'), 0x42: ('b', 'נ'), 0x43: ('c', 'ב'),
    0x44: ('d', 'ג'), 0x45: ('e', 'ק'), 0x46: ('f', 'כ'),
    0x47: ('g', 'ע'), 0x48: ('h', 'י'), 0x49: ('i', 'ן'),
    0x4A: ('j', 'ח'), 0x4B: ('k', 'ל'), 0x4C: ('l', 'ך'),
    0x4D: ('m', 'צ'), 0x4E: ('n', 'מ'), 0x4F: ('o', 'ם'),
    0x50: ('p', 'פ'), 0x51: ('q', '/'), 0x52: ('r', 'ר'),
    0x53: ('s', 'ד'), 0x54: ('t', 'א'), 0x55: ('u', 'ו'),
    0x56: ('v', 'ה'), 0x57: ('w', '\''), 0x58: ('x', 'ס'),
    0x59: ('y', 'ט'), 0x5A: ('z', 'ז'),
    0xBA: (';', 'ף'), 0xBB: ('=', '='), 0xBC: (',', 'ת'),
    0xBD: ('-', '-'), 0xBE: ('.', 'ץ'), 0xBF: ('/', '.'),
    0xC0: ('`', '`'), 0xDB: ('[', '['), 0xDC: ('\\', '\\'),
    0xDD: (']', ']'), 0xDE: ('\'', ','),
}

# Shifted VK mapping
VK_TO_CHARS_SHIFT = {
    0x41: ('A', 'ש'), 0x42: ('B', 'נ'), 0x43: ('C', 'ב'),
    0x44: ('D', 'ג'), 0x45: ('E', 'ק'), 0x46: ('F', 'כ'),
    0x47: ('G', 'ע'), 0x48: ('H', 'י'), 0x49: ('I', 'ן'),
    0x4A: ('J', 'ח'), 0x4B: ('K', 'ל'), 0x4C: ('L', 'ך'),
    0x4D: ('M', 'צ'), 0x4E: ('N', 'מ'), 0x4F: ('O', 'ם'),
    0x50: ('P', 'פ'), 0x51: ('Q', '/'), 0x52: ('R', 'ר'),
    0x53: ('S', 'ד'), 0x54: ('T', 'א'), 0x55: ('U', 'ו'),
    0x56: ('V', 'ה'), 0x57: ('W', '\''), 0x58: ('X', 'ס'),
    0x59: ('Y', 'ט'), 0x5A: ('Z', 'ז'),
    0xBA: (':', ':'), 0xBB: ('+', '+'), 0xBC: ('<', '<'),
    0xBD: ('_', '_'), 0xBE: ('>', '>'), 0xBF: ('?', '?'),
    0xC0: ('~', '~'), 0xDB: ('{', '{'), 0xDC: ('|', '|'),
    0xDD: ('}', '}'), 0xDE: ('"', '"'),
}

# Shifted number-row punctuation treated as word delimiters rather than word characters.
# Hebrew SI-1452 mirrors '(' and ')' on Shift+9 / Shift+0 relative to US English.
SHIFTED_DELIMITER_VKS = {
    0x31: ('!', '!'),
    0x39: ('(', ')'),
    0x30: (')', '('),
}

# Reverse mappings: character → (vk_code, needs_shift)
# Used by the switcher to send real VK key events instead of KEYEVENTF_UNICODE.
def _build_char_to_vk():
    """Build reverse char→(vk, shifted) tables for both layouts."""
    en_map = {' ': (0x20, False), '\n': (0x0D, False), '\t': (0x09, False)}
    he_map = {' ': (0x20, False), '\n': (0x0D, False), '\t': (0x09, False)}
    for vk, (en, he) in SHIFTED_DELIMITER_VKS.items():
        en_map[en] = (vk, True)
        he_map[he] = (vk, True)
    for vk, (en, he) in VK_TO_CHARS.items():
        en_map[en] = (vk, False)
        he_map[he] = (vk, False)
    for vk, (en, he) in VK_TO_CHARS_SHIFT.items():
        if en not in en_map:
            en_map[en] = (vk, True)
        if he not in he_map:
            he_map[he] = (vk, True)
    return en_map, he_map

CHAR_TO_VK_EN, CHAR_TO_VK_HE = _build_char_to_vk()

XKB_LAYOUT_LANG = {'us': 'en', 'gb': 'en', 'il': 'he'}  # XKB layout code → SwitchLang language


def shadow(text, direction='en_to_he'):
    """Convert text from one layout to the other, character by character.

    Args:
        text: The string to convert.
        direction: 'en_to_he' or 'he_to_en'.

    Returns:
        Converted string. Characters without a mapping are kept as-is.
    """
    mapping = EN_TO_HE_FULL if direction == 'en_to_he' else HE_TO_EN_FULL
    return ''.join(mapping.get(ch, ch) for ch in text)


def _get_effective_shift(vk_code, shifted, caps_lock):
    """Calculate the effective shift state (accounting for Caps Lock XOR alpha)."""
    is_alpha = 0x41 <= vk_code <= 0x5A
    return shifted ^ caps_lock if is_alpha else shifted


def vk_to_char(vk_code, shifted, layout='en', caps_lock=False):
    """Map a virtual key code to a character.

    Args:
        vk_code: Windows virtual key code (e.g. 0x41 for 'A').
        shifted: Whether Shift is held.
        layout: 'en' or 'he' — which character to return.
        caps_lock: Whether Caps Lock is on.

    Returns:
        The character string, or None if unmapped.
    """
    en, he = get_both_chars(vk_code, shifted, caps_lock)
    return en if layout == 'en' else he


def get_both_chars(vk_code, shifted, caps_lock=False):
    """Get both EN and HE characters for a virtual key code.

    Args:
        vk_code: Windows virtual key code.
        shifted: Whether Shift is held.
        caps_lock: Whether Caps Lock is on.

    Returns:
        Tuple (en_char, he_char) or (None, None) if unmapped.
    """
    if vk_code == 0x20: return (' ', ' ')
    if vk_code == 0x0D: return ('\n', '\n')
    if vk_code == 0x09: return ('\t', '\t')
    if shifted and vk_code in SHIFTED_DELIMITER_VKS:
        return SHIFTED_DELIMITER_VKS[vk_code]

    effective_shift = _get_effective_shift(vk_code, shifted, caps_lock)

    table = VK_TO_CHARS_SHIFT if effective_shift else VK_TO_CHARS
    pair = table.get(vk_code)
    if pair is None:
        return (None, None)
        
    return pair
