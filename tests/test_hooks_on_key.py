"""
test_hooks_on_key.py — Pure in-process TypingPipeline tests + HookManager key-routing tests.
"""

import unittest
from unittest import mock

from core.engine import (
    CorrectionPlan,
    TypingPipeline,
    VK_A,
    VK_BACK,
    VK_CAPITAL,
    VK_LCONTROL,
    VK_LMENU,
    VK_LSHIFT,
    VK_LWIN,
    VK_RCONTROL,
    VK_RETURN,
    VK_RMENU,
    VK_RSHIFT,
    VK_RWIN,
    VK_SPACE,
    VK_TAB,
)
from core.hooks import HookManager


class TestTypingPipeline(unittest.TestCase):
    """Pure in-process tests — zero OS mocks, zero threads, zero timers."""

    def setUp(self):
        self.pipeline = TypingPipeline(engine=None)

    def test_letters_fill_buffer_with_shift_tracking(self):
        self.pipeline.on_key(VK_LSHIFT, True)
        self.pipeline.on_key(VK_A, True)
        self.pipeline.on_key(VK_LSHIFT, False)
        self.pipeline.on_key(VK_A, True)
        self.assertEqual(self.pipeline.buffer_active, 'Aa')

    def test_ctrl_a_clears_buffer(self):
        self.pipeline.on_key(VK_A, True)
        self.pipeline.on_key(VK_LCONTROL, True)
        decision = self.pipeline.on_key(VK_A, True)
        self.assertTrue(decision.invalidated)
        self.assertEqual(self.pipeline.buffer_active, '')

    def test_navigation_resets_typing_context_with_modifiers(self):
        engine = mock.Mock()
        for vk in (0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28):
            for modifiers in ((), (VK_LSHIFT,), (VK_LCONTROL,),
                              (VK_LCONTROL, VK_LSHIFT), (VK_LWIN,)):
                with self.subTest(vk=vk, modifiers=modifiers):
                    engine.evaluate.return_value = (False, 4.0, False, True)
                    pipeline = TypingPipeline(engine=engine)
                    pipeline.on_key(VK_A, True)
                    pipeline.on_key(0x42, True)
                    pipeline.on_key(VK_SPACE, True)  # populates history, evidence, delta
                    # Build a shifted 3-char word with 1 non-decisive mid-word hit.
                    engine.evaluate.return_value = (True, 6.5, False, False)
                    pipeline.on_key(VK_LSHIFT, True)
                    pipeline.on_key(VK_A, True)
                    pipeline.on_key(0x42, True)
                    pipeline.on_key(0x43, True)
                    pipeline.on_key(VK_LSHIFT, False)
                    for modifier in modifiers:
                        pipeline.on_key(modifier, True)

                    decision = pipeline.on_key(vk, True)

                    self.assertFalse(decision.block)
                    self.assertTrue(decision.invalidated)
                    self.assertEqual(pipeline.buffer_active, '')
                    self.assertEqual(pipeline.buffer_shadow, '')
                    self.assertFalse(pipeline.has_pending_text)
                    self.assertEqual(pipeline.evidence, 0.0)
                    self.assertEqual(pipeline.delta, pipeline.baseline_delta)
                    self.assertEqual(pipeline._consecutive_midword_hits, 0)
                    self.assertEqual(pipeline._letter_shift_history, [])

    def test_navigation_release_preserves_new_typing_context(self):
        self.pipeline.on_key(0x24, True)  # Home
        self.pipeline.on_key(VK_A, True)

        decision = self.pipeline.on_key(0x24, False)

        self.assertFalse(decision.block)
        self.assertFalse(decision.invalidated)
        self.assertEqual(self.pipeline.buffer_active, 'a')
        self.assertEqual(self.pipeline.buffer_shadow, 'ש')

    def test_super_shortcut_is_not_buffered(self):
        self.pipeline.on_key(VK_A, True)
        self.pipeline.on_key(VK_LWIN, True)
        self.pipeline.on_key(VK_A, True)
        self.assertEqual(self.pipeline.buffer_active, '')

    def test_key_up_never_blocks(self):
        self.assertFalse(self.pipeline.on_key(VK_A, False).block)

    def test_ctrl_editing_shortcuts_clear_buffer(self):
        for vk in (VK_BACK, 0x56, 0x58, 0x5A, 0x43):  # Backspace, V, X, Z, C
            with self.subTest(vk=vk):
                pipeline = TypingPipeline(engine=None)
                pipeline.on_key(VK_A, True)
                pipeline.on_key(0x42, True)
                pipeline.on_key(VK_LCONTROL, True)
                self.assertFalse(pipeline.on_key(vk, True).block)
                pipeline.on_key(VK_LCONTROL, False)
                self.assertEqual(pipeline.buffer_active, '')
                pipeline.on_key(0x44, True)
                self.assertEqual(pipeline.buffer_active, 'd')

    def test_alt_shortcuts_are_not_buffered_and_clear_buffer(self):
        self.pipeline.on_key(VK_A, True)
        self.pipeline.on_key(VK_LMENU, True)
        self.assertFalse(self.pipeline.on_key(0x46, True).block)  # Alt+F
        self.assertFalse(self.pipeline.on_key(0x44, True).block)  # Alt+D
        self.pipeline.on_key(VK_LMENU, False)
        self.assertEqual(self.pipeline.buffer_active, '')
        self.assertEqual(self.pipeline.buffer_shadow, '')

    def test_modifier_pair_stays_held_until_both_sides_released(self):
        pairs = [
            (VK_LSHIFT, VK_RSHIFT, 'shift_pressed'),
            (VK_LCONTROL, VK_RCONTROL, 'ctrl_pressed'),
            (VK_LMENU, VK_RMENU, 'alt_pressed'),
            (VK_LWIN, VK_RWIN, 'win_pressed'),
        ]
        for left_vk, right_vk, attr in pairs:
            with self.subTest(attr=attr):
                pipeline = TypingPipeline(engine=None)
                pipeline.on_key(left_vk, True)
                pipeline.on_key(right_vk, True)
                pipeline.on_key(left_vk, False)
                self.assertTrue(getattr(pipeline, attr))
                pipeline.on_key(right_vk, False)
                self.assertFalse(getattr(pipeline, attr))

    def test_shift_pair_release_keeps_uppercase_active(self):
        self.pipeline.on_key(VK_LSHIFT, True)
        self.pipeline.on_key(VK_RSHIFT, True)
        self.pipeline.on_key(VK_LSHIFT, False)
        self.pipeline.on_key(VK_A, True)
        self.pipeline.on_key(VK_RSHIFT, False)
        self.assertEqual(self.pipeline.buffer_active, 'A')

    def test_midword_switch_builds_plan_and_resets_all_shift_history(self):
        engine = mock.Mock()
        engine.evaluate.return_value = (True, 10.0, False, False)
        pipeline = TypingPipeline(engine=engine)
        pipeline.on_key(VK_LSHIFT, True, layout='en')
        pipeline.on_key(0x41, True, layout='en')
        pipeline.on_key(0x4B, True, layout='en')
        decision = pipeline.on_key(0x55, True, layout='en')
        pipeline.on_key(VK_LSHIFT, False, layout='en')

        self.assertTrue(decision.block)
        self.assertEqual(
            decision.plan,
            CorrectionPlan(erase_len=2, inject_text='שלו', target_layout='he'),
        )
        self.assertEqual(pipeline.buffer_active, 'שלו')

        # Trailing shifted letter after mid-word switch must not look all-shift.
        pipeline.integrate_replayed_key(0x4D, True, False, 'he')
        engine.evaluate.reset_mock()
        pipeline.on_key(VK_SPACE, True, layout='he')
        self.assertTrue(engine.evaluate.called)

    def test_integrate_replayed_key_tracks_and_pops_letter_shift_history(self):
        engine = mock.Mock()
        engine.evaluate.return_value = (False, 0.0, False, False)
        pipeline = TypingPipeline(engine=engine)

        pipeline.integrate_replayed_key(0x41, True, False, 'he')
        pipeline.integrate_replayed_key(0x42, True, False, 'he')
        # Adding an unshifted letter makes it mixed-shift; backspacing restores all-shift.
        pipeline.integrate_replayed_key(0x43, False, False, 'he')
        pipeline.integrate_replayed_key(VK_BACK, False, False, 'he')

        # All-shift Hebrew word is skipped on Space (engine not consulted).
        pipeline.on_key(VK_SPACE, True, layout='he')
        engine.evaluate.assert_not_called()

    def test_integrate_replayed_key_handles_hebrew_capslock_consistently(self):
        self.pipeline.integrate_replayed_key(VK_A, shift=False, caps_lock=True, layout='he')
        self.assertEqual(self.pipeline.buffer_active, 'A')
        self.assertEqual(self.pipeline.buffer_shadow, 'ש')

    def test_cross_boundary_backspace_preserves_shift_history(self):
        engine = mock.Mock()
        engine.evaluate.return_value = (False, 0.0, False, False)
        pipeline = TypingPipeline(engine=engine)

        # Type an unshifted Hebrew word + Space, then backspace into it and add a shifted letter.
        pipeline.on_key(0x41, True, layout='he')
        pipeline.on_key(0x42, True, layout='he')
        pipeline.on_key(VK_SPACE, True, layout='he')
        pipeline.on_key(VK_BACK, True, layout='he')
        pipeline.on_key(VK_LSHIFT, True, layout='he')
        pipeline.on_key(0x43, True, layout='he')
        pipeline.on_key(VK_LSHIFT, False, layout='he')

        # Mixed-shift word must still be evaluated on Space (not treated as all-shift).
        engine.evaluate.reset_mock()
        pipeline.on_key(VK_SPACE, True, layout='he')
        self.assertTrue(engine.evaluate.called)

    def test_retroactive_correction_plan_combines_ambiguous_history(self):
        engine = mock.Mock()
        engine.evaluate.side_effect = [
            (False, 2.0, False, True),   # first word ambiguous on Space
            (True, 8.0, False, False),   # second word triggers switch on Enter
        ]
        pipeline = TypingPipeline(engine=engine)
        for vk in (0x41, 0x42):  # 'ab' -> 'שנ'
            pipeline.on_key(vk, True, layout='en')
        pipeline.on_key(VK_SPACE, True, layout='en')
        for vk in (0x43, 0x44):  # 'cd' -> 'בג'
            pipeline.on_key(vk, True, layout='en')
        pipeline.on_key(VK_LSHIFT, True, layout='en')
        decision = pipeline.on_key(VK_RETURN, True, layout='en')

        self.assertTrue(decision.block)
        self.assertEqual(
            decision.plan,
            CorrectionPlan(
                erase_len=5,  # 'ab' (2) + ' ' (1) + 'cd' (2)
                inject_text='שנ בג',
                target_layout='he',
                send_enter=True,
                enter_shift=True,
                is_retroactive=True,
            ),
        )

    def test_idle_timeout_uses_injected_clock(self):
        pipeline = TypingPipeline(now=100.0)
        self.assertFalse(pipeline.check_idle_timeout(15.0, now=110.0))
        self.assertTrue(pipeline.check_idle_timeout(15.0, now=116.0))
        pipeline.on_key(VK_A, True, now=116.0)
        self.assertFalse(pipeline.check_idle_timeout(15.0, now=120.0))

    def test_fast_switch_margin_switches_on_first_decisive_midword_hit(self):
        engine = mock.Mock()
        # Non-decisive hit (6.5 <= 6.0 + 3.5) waits for K=2 consecutive hits.
        engine.evaluate.return_value = (True, 6.5, False, False)
        p_slow = TypingPipeline(engine=engine, baseline_delta=6.0)
        p_slow.on_key(0x41, True, layout='en')
        p_slow.on_key(0x4B, True, layout='en')
        self.assertIsNone(p_slow.on_key(0x55, True, layout='en').plan)
        self.assertIsNotNone(p_slow.on_key(0x4F, True, layout='en').plan)

        # Decisive hit (10.0 > 6.0 + 3.5) switches immediately on char 3 (K=1).
        engine.evaluate.return_value = (True, 10.0, False, False)
        p_fast = TypingPipeline(engine=engine, baseline_delta=6.0)
        p_fast.on_key(0x41, True, layout='en')
        p_fast.on_key(0x4B, True, layout='en')
        decision = p_fast.on_key(0x55, True, layout='en')
        self.assertTrue(decision.block)
        self.assertIsNotNone(decision.plan)

    def test_hebrew_capslock_produces_fix_caps_plan(self):
        engine = mock.Mock()
        engine.evaluate.return_value = (True, 10.0, False, False)
        pipeline = TypingPipeline(engine=engine)
        pipeline.on_key(0x41, True, layout='he', caps_lock=True)
        pipeline.on_key(0x4B, True, layout='he', caps_lock=True)
        decision = pipeline.on_key(VK_SPACE, True, layout='he', caps_lock=True)
        self.assertEqual(
            decision.plan,
            CorrectionPlan(erase_len=2, inject_text='של ', target_layout='he', fix_caps=True),
        )

    def test_smart_mode_selects_technical_only_inside_ide(self):
        engine = mock.Mock()
        engine.evaluate.return_value = (False, 0.0, False, False)
        pipeline = TypingPipeline(engine=engine, model_mode='smart')
        pipeline.on_key(0x41, True, layout='en', is_ide=True)
        pipeline.on_key(0x42, True, layout='en', is_ide=True)
        pipeline.on_key(VK_SPACE, True, layout='en', is_ide=True)
        self.assertEqual(engine.evaluate.call_args.kwargs['mode'], 'technical')

        pipeline.on_key(0x41, True, layout='en', is_ide=False)
        pipeline.on_key(0x42, True, layout='en', is_ide=False)
        pipeline.on_key(VK_SPACE, True, layout='en', is_ide=False)
        self.assertEqual(engine.evaluate.call_args.kwargs['mode'], 'standard')

        pipeline.apply_config(baseline_delta=8.0, alpha=0.2, model_mode='technical')
        self.assertEqual(pipeline.baseline_delta, 8.0)
        self.assertEqual(pipeline.model_mode, 'technical')


class TestHookManagerOnKey(unittest.TestCase):
    """Runtime HookManager key-invalidation checks during in-flight corrections."""

    def setUp(self):
        self.fake_os = mock.Mock(check_context_on_key=False)
        self.fake_os.is_caps_lock_on.return_value = False
        self.hm = HookManager(TypingPipeline(engine=None), blacklist=None, config={},
                              os_backend=self.fake_os)

    def test_navigation_invalidates_correction_and_passes_new_keys(self):
        self.hm._on_key(VK_A, True)
        self.hm.is_correcting = True
        self.hm._correction_generation = self.hm._context_generation

        self.assertFalse(self.hm._on_key(0x24, True))  # Home

        self.assertNotEqual(self.hm._context_generation, self.hm._correction_generation)
        self.assertFalse(self.hm._on_key(VK_A, True))
        self.assertFalse(self.hm.pending_queue)
        self.assertEqual(self.hm.pipeline.buffer_active, '')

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
                hm = HookManager(TypingPipeline(engine=None), None, {}, os_backend=self.fake_os)
                hm.is_correcting = True
                hm._correction_generation = hm._context_generation
                for mod in modifiers:
                    hm._on_key(mod, True)

                self.assertFalse(hm._on_key(vk, True))

                self.assertNotEqual(hm._context_generation, hm._correction_generation)
                self.assertFalse(hm.pending_queue)


if __name__ == '__main__':
    unittest.main()
