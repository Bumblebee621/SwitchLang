"""
test_hooks_on_key.py — Pure in-process TypingPipeline tests + HookManager key-routing tests.
"""

import unittest
from unittest import mock

import pytest

from core import hooks
from core.engine import (
    CorrectionPlan,
    TypingPipeline,
    VK_A,
    VK_BACK,
    VK_CAPITAL,
    VK_CONTROL,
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
from core.osapi import InputContext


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


@pytest.mark.parametrize('vk', [0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28])
@pytest.mark.parametrize(
    'modifiers',
    [(), (VK_LSHIFT,), (VK_LCONTROL,), (VK_LCONTROL, VK_LSHIFT), (VK_LWIN,)],
)
def test_navigation_resets_typing_context_with_modifiers(vk, modifiers):
    engine = mock.Mock()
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

    assert not decision.block
    assert decision.invalidated
    assert pipeline.buffer_active == ''
    assert pipeline.buffer_shadow == ''
    assert not pipeline.has_pending_text
    assert pipeline.evidence == 0.0
    assert pipeline.delta == pipeline.baseline_delta
    assert pipeline._consecutive_midword_hits == 0
    assert pipeline._letter_shift_history == []


def _make_manager(config=None, engine=None, blacklisted=None):
    fake_os = mock.Mock()
    fake_os.check_context_on_key = False
    fake_os.is_caps_lock_on.return_value = False
    fake_os.get_input_context.return_value = InputContext(1, 10, 'en')
    fake_os.get_current_layout.return_value = 'en'
    fake_os.get_foreground_exe.return_value = 'notepad.exe'
    fake_os.is_password_field_active.return_value = False
    fake_os.get_per_window_layout_enabled.return_value = False
    blacklist = mock.Mock()
    blacklist.blacklisted = set(blacklisted or ())
    blacklist.is_ide_editor.return_value = False
    hm = HookManager(TypingPipeline(engine=engine), blacklist, config or {}, os_backend=fake_os)
    hm._running = True
    hm._input_context = InputContext(1, 10, 'en')
    hm._cached_layout = 'en'
    return hm


def test_suspend_hotkey_lifecycle_activate_cancel_and_auto_expire():
    clock = [100.0]
    callback = mock.Mock()
    hm = _make_manager(config={
        'suspend_keybind_vks': [VK_CONTROL, VK_A],
        'suspend_duration_sec': 30,
    })
    hm.set_on_suspend_callback(callback)
    hm._on_key(VK_A, True)
    gen_before = hm._context_generation

    with mock.patch.object(hooks.time, 'monotonic', side_effect=lambda: clock[0]):
        hm._on_key(VK_LCONTROL, True)
        assert hm._on_key(VK_A, True) is False
        assert hm.is_suspended is True
        assert hm._context_generation > gen_before
        assert hm.pipeline.buffer_active == ''
        callback.assert_called_once_with(True)

        # Pressing again cancels suspension early.
        assert hm._on_key(VK_A, True) is False
        assert hm.is_suspended is False
        assert callback.call_args_list == [mock.call(True), mock.call(False)]

        # Re-suspend and advance clock past duration to auto-expire.
        assert hm._on_key(VK_A, True) is False
        assert hm.is_suspended is True
        clock[0] = 131.0
        assert hm.is_suspended is False


@pytest.mark.parametrize('initial_layout,expected_target', [('en', 'he'), ('he', 'en')])
def test_suspend_hotkey_switches_layout_when_configured(initial_layout, expected_target):
    hm = _make_manager(config={
        'suspend_keybind_vks': [VK_CONTROL, VK_A],
        'suspend_duration_sec': 30,
        'suspend_switch_layout': True,
    })
    hm._cached_layout = initial_layout
    hm._on_key(VK_LCONTROL, True)

    try:
        assert hm._on_key(VK_A, True) is False
        assert hm._cached_layout == expected_target
        for worker in hm._layout_threads:
            worker.join(timeout=2)
        hm.os_backend.toggle_layout.assert_called_once_with(expected_target)
    finally:
        hm.stop()


def test_suspend_hotkey_disabled_when_keybind_empty():
    hm = _make_manager(config={'suspend_keybind_vks': []})
    hm._on_key(VK_LCONTROL, True)
    hm._on_key(VK_A, True)
    assert hm.is_suspended is False


def test_key_passthrough_when_disabled():
    engine = mock.Mock()
    hm = _make_manager(config={'enabled': False}, engine=engine)
    assert hm._on_key(VK_A, True) is False
    assert hm._on_key(0x42, True) is False
    assert hm._on_key(VK_SPACE, True) is False
    assert hm.pipeline.buffer_active == ''
    engine.evaluate.assert_not_called()


def test_key_passthrough_when_suspended():
    engine = mock.Mock()
    hm = _make_manager(config={
        'suspend_keybind_vks': [VK_CONTROL, VK_A],
        'suspend_duration_sec': 60,
    }, engine=engine)
    with mock.patch.object(hooks.time, 'monotonic', return_value=10.0):
        hm._on_key(VK_LCONTROL, True)
        hm._on_key(VK_A, True)
        hm._on_key(VK_LCONTROL, False)
        assert hm.is_suspended is True
        assert hm._on_key(VK_A, True) is False
        assert hm._on_key(0x42, True) is False
        assert hm._on_key(VK_SPACE, True) is False
    assert hm.pipeline.buffer_active == ''
    engine.evaluate.assert_not_called()


def test_key_passthrough_when_blacklisted():
    engine = mock.Mock()
    hm = _make_manager(engine=engine)
    hm._cached_blacklisted = True
    assert hm._on_key(VK_A, True) is False
    assert hm._on_key(0x42, True) is False
    assert hm._on_key(VK_SPACE, True) is False
    assert hm.pipeline.buffer_active == ''
    engine.evaluate.assert_not_called()


def test_apply_config_propagates_live_settings():
    hm = _make_manager(config={'enabled': True, 'debug_mode': False})
    hm.apply_config({
        'enabled': False,
        'debug_mode': True,
        'idle_timeout_seconds': 42.5,
        'baseline_delta': 9.0,
        'sensitivity_alpha': 0.25,
        'model_mode': 'smart',
        'suspend_keybind_vks': [VK_CONTROL, VK_A],
        'suspend_duration_sec': 120,
        'suspend_switch_layout': True,
    })

    assert hm.enabled is False
    assert hm.debug_mode is True
    assert hm.idle_timeout == 42.5
    assert hm.pipeline.baseline_delta == 9.0
    assert hm.pipeline._threshold.alpha == 0.25
    assert hm.model_mode == 'smart'
    assert hm._suspend_keybind == frozenset({VK_CONTROL, VK_A})
    assert hm._suspend_duration == 120
    assert hm._suspend_switch_layout is True


def test_correction_status_reflects_input_context_availability():
    hm = _make_manager()
    assert hm.correction_status == ''
    hm._input_context = None
    assert 'active layout unavailable' in hm.correction_status


def test_start_double_start_guard_and_mouse_click_wiring():
    hm = _make_manager()
    hm._running = False
    try:
        hm.start()
        hm.start()
        assert hm.os_backend.start_hooks.call_count == 1
        on_key, on_click = hm.os_backend.start_hooks.call_args.args
        assert on_key == hm._on_key

        hm.pipeline.on_key(VK_A, True, layout='en')
        gen_before = hm._context_generation
        on_click()
        assert hm._context_generation > gen_before
        assert hm.pipeline.buffer_active == ''
    finally:
        hm.stop()


def test_start_rolls_back_with_stop_when_start_hooks_raises():
    hm = _make_manager()
    hm._running = False
    hm.os_backend.start_hooks.side_effect = RuntimeError('hook install failed')

    with pytest.raises(RuntimeError, match='hook install failed'):
        hm.start()

    assert hm._running is False
    hm.os_backend.stop_hooks.assert_called_once()


def test_start_raises_if_previous_worker_still_alive():
    hm = _make_manager()
    hm._running = False
    alive_worker = mock.Mock()
    alive_worker.is_alive.return_value = True
    hm._fg_thread = alive_worker

    with pytest.raises(RuntimeError, match='still shutting down'):
        hm.start()
    hm.os_backend.start_hooks.assert_not_called()


def test_do_switch_fails_open_when_key_injection_throws():
    hm = _make_manager()
    hm._correction_generation = hm._context_generation
    hm._correction_target = 'he'
    hm.is_correcting = True
    hm.pending_queue.extend([(VK_A, False, False), (0x42, False, False)])
    plan = CorrectionPlan(erase_len=2, inject_text='של', target_layout='he')
    hm.os_backend.send_string_as_keys.side_effect = RuntimeError('uinput write failed')
    gen_before = hm._context_generation

    with mock.patch.object(hooks.time, 'sleep'):
        hm._do_switch(plan)

    assert hm.is_correcting is False
    assert hm._correction_generation is None
    assert hm._correction_target is None
    assert not hm.pending_queue
    assert hm._context_generation > gen_before
    assert hm.pipeline.buffer_active == ''
    assert hm._on_key(VK_A, True) is False


def test_do_switch_drains_multi_key_pending_queue_in_fifo_order():
    hm = _make_manager()
    state = {'layout': 'en'}
    hm.os_backend.get_input_context.side_effect = lambda: InputContext(1, 10, state['layout'])
    hm.os_backend.get_current_layout.side_effect = lambda: state['layout']
    hm.os_backend.toggle_layout.side_effect = lambda target: state.__setitem__('layout', target)
    hm._correction_generation = hm._context_generation
    hm._correction_target = 'he'
    hm.is_correcting = True
    # 0x41 -> 'ש', 0x42 -> 'נ', 0x43 -> 'ב' in Hebrew layout (shifted keeps Hebrew)
    hm.pending_queue.extend([
        (VK_A, False, False),
        (0x42, True, False),
        (0x43, False, False),
    ])
    plan = CorrectionPlan(erase_len=2, inject_text='של', target_layout='he')

    with mock.patch.object(hooks.time, 'sleep'):
        hm._do_switch(plan)

    replayed = [
        call.args for call in hm.os_backend.send_string_as_keys.call_args_list
        if call.args[1] == 'he' and len(call.args[0]) == 1
    ]
    assert replayed == [('ש', 'he'), ('נ', 'he'), ('ב', 'he')]
    assert hm.pipeline.buffer_active == 'שנב'
    assert hm.is_correcting is False
    assert not hm.pending_queue


def test_do_switch_unmapped_vk_replay_falls_back_to_send_vk_key():
    hm = _make_manager()
    state = {'layout': 'en'}
    hm.os_backend.get_input_context.side_effect = lambda: InputContext(1, 10, state['layout'])
    hm.os_backend.get_current_layout.side_effect = lambda: state['layout']
    hm.os_backend.toggle_layout.side_effect = lambda target: state.__setitem__('layout', target)
    hm._correction_generation = hm._context_generation
    hm._correction_target = 'he'
    hm.is_correcting = True
    unmapped_vk = 0x70  # F1
    hm.pending_queue.append((unmapped_vk, True, False))
    plan = CorrectionPlan(erase_len=2, inject_text='של', target_layout='he')

    with mock.patch.object(hooks.time, 'sleep'):
        hm._do_switch(plan)

    hm.os_backend.send_vk_key.assert_called_once_with(unmapped_vk, shift=True)
    # Only the dummy char and main inject_text should use send_string_as_keys.
    assert hm.os_backend.send_string_as_keys.call_count == 2
    assert hm.is_correcting is False


def _run_single_poll(hm):
    def stop_after_one(_timeout):
        hm._running = False
        return True

    with mock.patch.object(hm._stop_event, 'wait', side_effect=stop_after_one):
        hm._poll_foreground_window()


def test_poll_foreground_window_caches_blacklisted_exe_and_skips_password_check():
    hm = _make_manager(blacklisted={'keepassxc'})
    hm.os_backend.get_foreground_exe.return_value = 'keepassxc'

    _run_single_poll(hm)

    assert hm._cached_blacklisted is True
    hm.os_backend.is_password_field_active.assert_not_called()


def test_poll_foreground_window_password_field_fallback_and_exception_safety():
    hm = _make_manager()
    hm.os_backend.get_foreground_exe.return_value = 'firefox'
    hm.os_backend.is_password_field_active.return_value = True

    _run_single_poll(hm)
    assert hm._cached_blacklisted is True

    hm._running = True
    hm.os_backend.is_password_field_active.side_effect = RuntimeError('uia failed')
    _run_single_poll(hm)
    assert hm._cached_blacklisted is False


def test_poll_foreground_window_caches_ide_editor():
    hm = _make_manager()
    hm.os_backend.get_foreground_exe.return_value = 'code'
    hm.blacklist.is_ide_editor.return_value = True

    _run_single_poll(hm)

    hm.blacklist.is_ide_editor.assert_called_once_with('code')
    assert hm._cached_is_ide_editor is True


@pytest.mark.parametrize('enabled,expect_reset', [(True, True), (False, False)])
def test_poll_foreground_window_idle_timeout_handling(enabled, expect_reset):
    hm = _make_manager(config={'enabled': enabled, 'idle_timeout_seconds': 5.0})
    hm.pipeline.on_key(VK_A, True, layout='en', now=10.0)
    gen_before = hm._context_generation

    with mock.patch.object(hooks.time, 'monotonic', return_value=20.0):
        _run_single_poll(hm)

    if expect_reset:
        assert hm._context_generation > gen_before
        assert hm.pipeline.buffer_active == ''
        assert hm.pipeline.check_idle_timeout(5.0, now=20.0) is False
    else:
        assert hm._context_generation == gen_before
        assert hm.pipeline.buffer_active == 'a'


def test_fix_caps_waits_for_os_capslock_off_before_injecting_text():
    hm = _make_manager()
    hm._running = True
    hm.os_backend.get_input_context.return_value = InputContext(1, 10, 'he')
    hm._input_context = InputContext(1, 10, 'he')
    hm._correction_generation = hm._context_generation
    hm.os_backend.get_current_layout.return_value = 'he'

    # Simulate compositor LED lag: Caps Lock stays True for 3 checks after toggle, then turns False.
    caps_checks_remaining = [3]
    caps_state_during_inject = []

    def is_caps_on():
        if caps_checks_remaining[0] > 0:
            caps_checks_remaining[0] -= 1
            return True
        return False

    def record_inject(text, layout):
        if text == 'איך':
            caps_state_during_inject.append(caps_checks_remaining[0] > 0)

    hm.os_backend.is_caps_lock_on.side_effect = is_caps_on
    hm.os_backend.send_string_as_keys.side_effect = record_inject

    plan = CorrectionPlan(erase_len=2, inject_text='איך', target_layout='he', fix_caps=True)
    with mock.patch.object(hooks.time, 'sleep'):
        hm._execute_plan(plan)

    hm.os_backend.toggle_caps_lock.assert_called_once()
    assert caps_state_during_inject == [False]


def test_do_switch_fix_caps_replays_queued_keys_using_post_fix_capslock_state():
    hm = _make_manager()
    hm._running = True
    hm.os_backend.get_input_context.return_value = InputContext(1, 10, 'he')
    hm._input_context = InputContext(1, 10, 'he')
    hm.is_correcting = True
    hm._correction_generation = hm._context_generation
    hm._correction_target = 'he'
    hm.os_backend.get_current_layout.return_value = 'he'

    caps_on = [True]
    hm.os_backend.is_caps_lock_on.side_effect = lambda: caps_on[0]
    hm.os_backend.toggle_caps_lock.side_effect = lambda: caps_on.__setitem__(0, False)

    # Simulate a mid-word fix_caps switch where 'איך' is now the swapped active buffer
    # and the user typed VK_A while Caps Lock was still ON (stale q_caps=True).
    hm.pipeline._buffer_active = 'איך'
    hm.pipeline._buffer_shadow = 'THL'
    hm.pending_queue.append((VK_A, False, True))

    plan = CorrectionPlan(erase_len=2, inject_text='איך', target_layout='he', fix_caps=True)
    with mock.patch.object(hooks.time, 'sleep'):
        hm._do_switch(plan)

    assert hm.is_correcting is False
    assert hm.pipeline.buffer_active == 'איךש'
    assert hm.pipeline.buffer_shadow == 'THLa'


def test_do_switch_clears_buffers_if_fix_caps_leaves_capslock_on():
    hm = _make_manager()
    hm._running = True
    hm.os_backend.get_input_context.return_value = InputContext(1, 10, 'he')
    hm._input_context = InputContext(1, 10, 'he')
    hm.is_correcting = True
    hm._correction_generation = hm._context_generation
    hm._correction_target = 'he'
    hm.os_backend.get_current_layout.return_value = 'he'
    hm.os_backend.is_caps_lock_on.return_value = True  # OS never turned Caps Lock off

    hm.pipeline._buffer_active = 'איך'
    hm.pipeline._buffer_shadow = 'THL'

    plan = CorrectionPlan(erase_len=2, inject_text='איך', target_layout='he', fix_caps=True)
    with mock.patch.object(hooks.time, 'sleep'):
        hm._do_switch(plan)

    assert hm.is_correcting is False
    assert hm.pipeline.buffer_active == ''


def test_execute_plan_releases_held_shift_before_erasing_and_injecting():
    hm = _make_manager()
    hm._running = True
    hm._correction_generation = hm._context_generation
    hm.os_backend.get_current_layout.side_effect = ['en', 'en', 'he']

    call_order = []
    hm.os_backend.release_shift.side_effect = lambda: call_order.append('release_shift')
    hm.os_backend.send_string_as_keys.side_effect = lambda text, layout: call_order.append(('send_string', text))
    hm.os_backend.send_backspaces.side_effect = lambda n: call_order.append(('bs', n))
    hm.os_backend.toggle_layout.side_effect = lambda t: call_order.append(('toggle', t))

    plan = CorrectionPlan(erase_len=4, inject_text='שלום!', target_layout='he')
    with mock.patch.object(hooks.time, 'sleep'):
        hm._execute_plan(plan)

    assert call_order[0] == 'release_shift'
    assert ('toggle', 'he') in call_order
    assert ('send_string', 'שלום!') in call_order


def test_fix_caps_poll_does_not_requery_desktop_context_every_tick():
    hm = _make_manager()
    hm._running = True
    hm.os_backend.get_input_context.return_value = InputContext(1, 10, 'he')
    hm._input_context = InputContext(1, 10, 'he')
    hm._correction_generation = hm._context_generation
    hm.os_backend.get_current_layout.return_value = 'he'

    remaining = [10]

    def is_caps_on():
        if remaining[0] > 0:
            remaining[0] -= 1
            return True
        return False

    hm.os_backend.is_caps_lock_on.side_effect = is_caps_on
    plan = CorrectionPlan(erase_len=2, inject_text='איך', target_layout='he', fix_caps=True)
    with mock.patch.object(hooks.time, 'sleep'):
        hm._execute_plan(plan)

    # Without the fix, 10 poll iterations trigger 10+ extra get_input_context() IPC/gsettings calls.
    assert hm.os_backend.get_input_context.call_count <= 8


def test_fix_caps_skips_toggle_when_capslock_is_already_off():
    hm = _make_manager()
    hm._running = True
    hm.os_backend.get_input_context.return_value = InputContext(1, 10, 'he')
    hm._input_context = InputContext(1, 10, 'he')
    hm._correction_generation = hm._context_generation
    hm.os_backend.get_current_layout.return_value = 'he'
    hm.os_backend.is_caps_lock_on.return_value = False

    plan = CorrectionPlan(erase_len=2, inject_text='איך', target_layout='he', fix_caps=True)
    with mock.patch.object(hooks.time, 'sleep'):
        hm._execute_plan(plan)

    hm.os_backend.toggle_caps_lock.assert_not_called()


def test_en_capslock_to_he_skips_toggle_caps_when_layout_switch_fails():
    hm = _make_manager()
    hm._running = True
    hm.os_backend.get_input_context.return_value = InputContext(1, 10, 'en')
    hm._input_context = InputContext(1, 10, 'en')
    hm._correction_generation = hm._context_generation
    hm.os_backend.get_current_layout.return_value = 'en'  # layout never switches to 'he'
    hm.os_backend.is_caps_lock_on.return_value = True
    hm.os_backend.toggle_layout.side_effect = RuntimeError('switch failed')

    plan = CorrectionPlan(erase_len=4, inject_text='שלום ', target_layout='he', fix_caps=True)
    with mock.patch.object(hooks.time, 'sleep'):
        actual = hm._execute_plan(plan)

    assert actual == 'en'
    hm.os_backend.toggle_caps_lock.assert_not_called()


if __name__ == '__main__':
    unittest.main()
