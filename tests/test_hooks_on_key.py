"""
test_hooks_on_key.py — HookManager's OS-neutral key entry point.
"""

import unittest
from unittest import mock

from core.hooks import (
    HookManager, VK_A, VK_BACK, VK_CAPITAL, VK_LCONTROL, VK_LMENU, VK_LSHIFT,
    VK_LWIN, VK_RCONTROL, VK_RMENU, VK_RSHIFT, VK_RWIN, VK_SPACE, VK_TAB,
    _WordEntry,
)
from core.sensitivity import SensitivityManager


class TestOnKey(unittest.TestCase):

    def setUp(self):
        patcher = mock.patch('core.osapi.is_caps_lock_on', return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        # Words here stay under 3 letters, so the engine is never consulted.
        self.hm = HookManager(engine=None, sensitivity=SensitivityManager(), blacklist=None, config={})

    def test_letters_fill_buffer_with_shift_tracking(self):
        self.hm._on_key(VK_LSHIFT, True)
        self.hm._on_key(VK_A, True)
        self.hm._on_key(VK_LSHIFT, False)
        self.hm._on_key(VK_A, True)
        self.assertEqual(self.hm.buffer_active, 'Aa')

    def test_ctrl_a_clears_buffer(self):
        self.hm._on_key(VK_A, True)
        self.hm._on_key(VK_LCONTROL, True)
        self.hm._on_key(VK_A, True)
        self.assertEqual(self.hm.buffer_active, '')

    def test_navigation_resets_typing_context_with_modifiers(self):
        for vk in (0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28):
            for modifiers in ((), (VK_LSHIFT,), (VK_LCONTROL,),
                              (VK_LCONTROL, VK_LSHIFT), (VK_LWIN,)):
                with self.subTest(vk=vk, modifiers=modifiers):
                    hm = HookManager(None, SensitivityManager(), None, {})
                    hm._on_key(VK_A, True)
                    hm.history_deque.append(_WordEntry('old', 'old', ' ', False, True, 4.0))
                    hm.sensitivity.on_word_complete()
                    hm._consecutive_midword_hits = 1
                    for modifier in modifiers:
                        hm._on_key(modifier, True)

                    self.assertFalse(hm._on_key(vk, True))

                    self.assertEqual(hm.buffer_active, '')
                    self.assertEqual(hm.buffer_shadow, '')
                    self.assertFalse(hm.history_deque)
                    self.assertEqual(hm._evidence(), 0.0)
                    self.assertEqual(hm.sensitivity.delta, hm.sensitivity.baseline_delta)
                    self.assertEqual(hm._consecutive_midword_hits, 0)
                    self.assertEqual(hm._letter_shift_history, [])

    def test_navigation_release_preserves_new_typing_context(self):
        self.hm._on_key(0x24, True)  # Home
        self.hm._on_key(VK_A, True)

        self.assertFalse(self.hm._on_key(0x24, False))

        self.assertEqual(self.hm.buffer_active, 'a')
        self.assertEqual(self.hm.buffer_shadow, 'ש')

    def test_navigation_invalidates_correction_and_passes_new_keys(self):
        self.hm._on_key(VK_A, True)
        self.hm.is_correcting = True
        self.hm._correction_generation = self.hm._context_generation

        self.assertFalse(self.hm._on_key(0x24, True))  # Home

        self.assertNotEqual(self.hm._context_generation, self.hm._correction_generation)
        self.assertFalse(self.hm._on_key(VK_A, True))
        self.assertFalse(self.hm.pending_queue)
        self.assertEqual(self.hm.buffer_active, '')

    def test_super_shortcut_is_not_buffered(self):
        self.hm._on_key(VK_A, True)
        self.hm._on_key(VK_LWIN, True)
        self.hm._on_key(VK_A, True)
        self.assertEqual(self.hm.buffer_active, '')

    def test_key_up_never_blocks(self):
        self.assertFalse(self.hm._on_key(VK_A, False))

    def test_ctrl_editing_shortcuts_clear_buffer(self):
        for vk in (VK_BACK, 0x56, 0x58, 0x5A, 0x43):  # Backspace, V, X, Z, C
            with self.subTest(vk=vk):
                hm = HookManager(None, SensitivityManager(), None, {})
                hm._on_key(VK_A, True)
                hm._on_key(0x42, True)
                hm._on_key(VK_LCONTROL, True)
                self.assertFalse(hm._on_key(vk, True))
                hm._on_key(VK_LCONTROL, False)
                self.assertEqual(hm.buffer_active, '')
                hm._on_key(0x44, True)
                self.assertEqual(hm.buffer_active, 'd')

    def test_alt_shortcuts_are_not_buffered_and_clear_buffer(self):
        self.hm._on_key(VK_A, True)
        self.hm._on_key(VK_LMENU, True)
        self.assertFalse(self.hm._on_key(0x46, True))  # Alt+F
        self.assertFalse(self.hm._on_key(0x44, True))  # Alt+D
        self.hm._on_key(VK_LMENU, False)
        self.assertEqual(self.hm.buffer_active, '')
        self.assertEqual(self.hm.buffer_shadow, '')

    def test_shortcuts_tab_and_capslock_cancel_inflight_correction(self):
        cases = [
            ('ctrl+c', (VK_LCONTROL,), 0x43),
            ('ctrl+a', (VK_LCONTROL,), VK_A),
            ('ctrl+v', (VK_LCONTROL,), 0x56),
            ('alt+tab', (VK_LMENU,), VK_TAB),
            ('alt+f', (VK_LMENU,), 0x46),
            ('tab', (), VK_TAB),
            ('caps_lock', (), VK_CAPITAL),
        ]
        for label, modifiers, vk in cases:
            with self.subTest(case=label):
                hm = HookManager(None, SensitivityManager(), None, {})
                hm.is_correcting = True
                hm._correction_generation = hm._context_generation
                for mod in modifiers:
                    hm._on_key(mod, True)

                self.assertFalse(hm._on_key(vk, True))

                self.assertNotEqual(hm._context_generation, hm._correction_generation)
                self.assertFalse(hm.pending_queue)

    def test_modifier_pair_stays_held_until_both_sides_released(self):
        pairs = [
            (VK_LSHIFT, VK_RSHIFT, '_shift_pressed'),
            (VK_LCONTROL, VK_RCONTROL, '_ctrl_pressed'),
            (VK_LMENU, VK_RMENU, '_alt_pressed'),
            (VK_LWIN, VK_RWIN, '_win_pressed'),
        ]
        for left_vk, right_vk, attr in pairs:
            with self.subTest(attr=attr):
                hm = HookManager(None, SensitivityManager(), None, {})
                hm._on_key(left_vk, True)
                hm._on_key(right_vk, True)
                hm._on_key(left_vk, False)
                self.assertTrue(getattr(hm, attr))
                hm._on_key(right_vk, False)
                self.assertFalse(getattr(hm, attr))

    def test_shift_pair_release_keeps_uppercase_active(self):
        self.hm._on_key(VK_LSHIFT, True)
        self.hm._on_key(VK_RSHIFT, True)
        self.hm._on_key(VK_LSHIFT, False)
        self.hm._on_key(VK_A, True)
        self.hm._on_key(VK_RSHIFT, False)
        self.assertEqual(self.hm.buffer_active, 'A')

    def test_midword_switch_resets_all_shift_history(self):
        engine = mock.Mock()
        engine.evaluate.return_value = (True, 10.0, False, False)
        hm = HookManager(engine, SensitivityManager(), mock.Mock(), {})
        hm._cached_layout = 'en'
        with mock.patch.object(hm, '_do_switch'):
            hm._on_key(VK_LSHIFT, True)
            hm._on_key(0x41, True)
            hm._on_key(0x4B, True)
            hm._on_key(0x55, True)
            hm._on_key(VK_LSHIFT, False)
        hm.is_correcting = False
        hm._cached_layout = 'he'
        self.assertFalse(hm._is_all_shift_word())

        # Trailing shifted letter after mid-word switch still must not look all-shift.
        hm._integrate_pending_key(0x4D, True, False, 'he')
        self.assertFalse(hm._is_all_shift_word())

        engine.evaluate.reset_mock()
        hm._on_key(VK_SPACE, True)
        self.assertTrue(engine.evaluate.called)

    def test_integrate_pending_key_tracks_and_pops_letter_shift_history(self):
        self.hm._integrate_pending_key(0x41, True, False, 'he')
        self.hm._integrate_pending_key(0x42, True, False, 'he')
        self.assertTrue(self.hm._is_all_shift_word())
        self.hm._integrate_pending_key(0x43, False, False, 'he')
        self.assertFalse(self.hm._is_all_shift_word())
        self.hm._integrate_pending_key(VK_BACK, False, False, 'he')
        self.assertTrue(self.hm._is_all_shift_word())


if __name__ == '__main__':
    unittest.main()
