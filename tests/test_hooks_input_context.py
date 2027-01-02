"""End-to-end HookManager input-context, cancellation, and correction-execution tests."""
from contextlib import ExitStack
import threading
from unittest import mock

import pytest

from core import hooks
from core.engine import (
    CorrectionPlan,
    TypingPipeline,
    VK_A,
    VK_LCONTROL,
    VK_LMENU,
    VK_LSHIFT,
    VK_RETURN,
    VK_SPACE,
    VK_TAB,
)
from core.hooks import HookManager
from core.osapi import InputContext


@pytest.fixture
def manager():
    fake_os = mock.Mock()
    fake_os.check_context_on_key = True
    fake_os.is_caps_lock_on.return_value = False
    hm = HookManager(TypingPipeline(engine=None), mock.Mock(), {}, os_backend=fake_os)
    hm._running = True
    yield hm


def _prepare_correction(manager, target='he'):
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'en')
    manager._refresh_input_context()
    manager._correction_generation = manager._context_generation
    manager._correction_target = target
    manager.is_correcting = True


@pytest.mark.parametrize('new', [InputContext(2, 20, 'he'), InputContext(2, 20, 'en'),
                                  InputContext(1, 11, 'en')])
def test_first_key_in_new_window_drops_old_word(manager, new):
    engine = mock.Mock()
    engine.evaluate.return_value = (False, 5.0, False, True)
    manager.pipeline.engine = engine
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'en')
    manager._refresh_input_context()
    manager._on_key(VK_A, True)
    manager._on_key(0x42, True)
    manager._on_key(VK_SPACE, True)
    manager._on_key(VK_A, True)
    assert manager.pipeline.has_pending_text

    manager.os_backend.get_input_context.return_value = new
    manager._on_key(VK_A, True)
    assert manager.pipeline.buffer_active == ('ש' if new.layout == 'he' else 'a')
    assert manager.pipeline.evidence == 0.0


def test_generation_detects_return_to_same_window(manager):
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'en')
    manager._refresh_input_context()
    generation = manager._context_generation
    manager.os_backend.get_input_context.return_value = InputContext(2, 20, 'he')
    manager._refresh_input_context()
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'en')
    manager._refresh_input_context()
    assert manager._context_generation > generation


@pytest.mark.parametrize('context', [None, InputContext(2, 20, 'unknown')])
def test_unknown_context_passes_typing_without_analysis(manager, context):
    manager.pipeline.on_key(VK_A, True, layout='en')
    manager.os_backend.get_input_context.return_value = context
    assert manager._on_key(VK_A, True) is False
    assert manager.pipeline.buffer_active == ''


def test_focus_move_during_correction_passes_new_keys(manager):
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'en')
    manager._refresh_input_context()
    manager.is_correcting = True
    manager._correction_target = 'he'
    manager.os_backend.get_input_context.return_value = InputContext(2, 20, 'he')
    assert manager._on_key(VK_A, True) is False
    assert not manager.pending_queue


def test_own_confirmed_layout_change_does_not_invalidate_correction(manager):
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'en')
    manager._refresh_input_context()
    generation = manager._context_generation
    manager.is_correcting = True
    manager._correction_target = 'he'
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'he')
    manager._refresh_input_context()
    assert manager._cached_layout == 'he'
    assert manager._context_generation == generation


def test_cancelled_correction_does_not_replay_old_keys_into_new_window(manager):
    _prepare_correction(manager)
    manager.pending_queue.append((VK_A, False, False))
    plan = CorrectionPlan(erase_len=4, inject_text='שלום', target_layout='he')
    manager.os_backend.get_input_context.return_value = InputContext(2, 20, 'he')
    manager._do_switch(plan)
    manager.os_backend.send_backspaces.assert_not_called()
    manager.os_backend.send_string_as_keys.assert_not_called()
    manager.os_backend.send_vk_key.assert_not_called()
    assert not manager.is_correcting
    assert not manager.pending_queue
    assert manager.pipeline.buffer_active == ''


def test_failed_layout_switch_retypes_original_and_replays_pending_under_actual_layout(manager, caplog):
    _prepare_correction(manager)
    manager.pending_queue.append((VK_A, False, False))
    plan = CorrectionPlan(erase_len=4, inject_text='שלום', target_layout='he', send_enter=True)
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'en')
    manager.os_backend.get_current_layout.return_value = 'en'
    manager.os_backend.toggle_layout.side_effect = RuntimeError('ipc')
    with mock.patch.object(hooks.time, 'sleep'):
        manager._do_switch(plan)
    assert manager._cached_layout == 'en'
    assert 'Layout switch failed; retyping the original keys' in caplog.text
    manager.os_backend.send_string_as_keys.assert_called_with('שלום', 'he')
    manager.os_backend.send_vk_key.assert_called_once_with(VK_A, shift=False)
    assert manager.pipeline.buffer_active == ''


def test_success_integrates_queued_typing_after_confirmed_switch(manager):
    _prepare_correction(manager)
    manager.pending_queue.append((VK_A, False, False))
    plan = CorrectionPlan(erase_len=4, inject_text='שלום', target_layout='he')
    state = {'layout': 'en'}
    manager.os_backend.get_input_context.side_effect = lambda: InputContext(1, 10, state['layout'])
    manager.os_backend.get_current_layout.side_effect = lambda: state['layout']
    manager.os_backend.toggle_layout.side_effect = lambda target: state.__setitem__('layout', target)
    with mock.patch.object(hooks.time, 'sleep'):
        manager._do_switch(plan)
    assert manager.os_backend.send_string_as_keys.call_args_list[-1] == mock.call('ש', 'he')
    assert manager.pipeline.buffer_active == 'ש'
    assert manager._cached_layout == 'he'
    assert not manager.is_correcting


def test_slow_background_query_does_not_block_physical_typing(manager):
    entered, release, key_done = threading.Event(), threading.Event(), threading.Event()

    def slow_query():
        entered.set()
        release.wait(2)
        return None

    manager.os_backend.get_input_context.side_effect = slow_query
    manager.os_backend.check_context_on_key = False
    poller = threading.Thread(target=manager._refresh_input_context)
    key = None
    try:
        poller.start()
        assert entered.wait(1)
        key = threading.Thread(target=lambda: (manager._on_key(VK_A, True), key_done.set()))
        key.start()
        forwarded = key_done.wait(0.2)
    finally:
        release.set()
        poller.join(timeout=2)
        if key is not None:
            key.join(timeout=2)
    assert forwarded


def test_cancel_key_cannot_overtake_inflight_replayed_key(manager):
    """A cancel key arriving mid-replay must wait for the popped key rather than overtaking it."""
    _prepare_correction(manager)
    manager.pending_queue.append((VK_A, False, False))
    plan = CorrectionPlan(erase_len=4, inject_text='שלום', target_layout='he')
    state = {'layout': 'en'}
    entered, release, key_done = threading.Event(), threading.Event(), threading.Event()
    order = []

    def send_keys(text, layout):
        if text == 'ש' and layout == 'he' and state['layout'] == 'he':
            entered.set()
            release.wait(2)
            order.append('replayed_key')

    manager.os_backend.check_context_on_key = False
    manager.os_backend.get_input_context.side_effect = lambda: InputContext(1, 10, state['layout'])
    manager.os_backend.get_current_layout.side_effect = lambda: state['layout']
    manager.os_backend.toggle_layout.side_effect = lambda target: state.__setitem__('layout', target)
    manager.os_backend.send_string_as_keys.side_effect = send_keys

    with mock.patch.object(hooks.time, 'sleep'):
        worker = threading.Thread(target=manager._do_switch, args=(plan,))
        cancel = None
        try:
            worker.start()
            assert entered.wait(1)
            cancel = threading.Thread(
                target=lambda: (manager._on_key(0x24, True), order.append('cancel_key'), key_done.set())
            )
            cancel.start()
            # Cancel key must NOT complete ahead of the already-popped key.
            assert not key_done.wait(0.05)
        finally:
            release.set()
            worker.join(timeout=2)
            if cancel is not None:
                cancel.join(timeout=2)
    assert order == ['replayed_key', 'cancel_key']


def test_failed_correction_thread_start_fails_open(manager):
    """If starting the switch thread fails, HookManager must not leave keys stuck blocked."""
    engine = mock.Mock()
    engine.evaluate.return_value = (True, 10.0, False, False)
    manager.pipeline.engine = engine
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'en')
    manager._refresh_input_context()

    manager._on_key(0x41, True)
    manager._on_key(0x4B, True)
    with mock.patch.object(hooks.threading.Thread, 'start', side_effect=RuntimeError('no threads')):
        with pytest.raises(RuntimeError, match='no threads'):
            manager._on_key(VK_SPACE, True)

    assert not manager.is_correcting
    assert manager._correction_generation is None
    assert manager._correction_target is None
    assert not manager.pending_queue
    # Subsequent typing fails open rather than being blocked into pending_queue.
    assert manager._on_key(VK_A, True) is False


def test_hook_manager_model_mode_delegates_to_pipeline():
    pipeline = TypingPipeline(engine=None, model_mode='technical')
    hm = HookManager(pipeline, mock.Mock(), {}, os_backend=mock.Mock())
    assert hm.model_mode == 'technical'


def test_older_background_sample_cannot_replace_newer_context(manager):
    entered, release = threading.Event(), threading.Event()

    def old_sample():
        entered.set()
        release.wait(2)
        return InputContext(1, 10, 'en')

    manager.os_backend.get_input_context.side_effect = old_sample
    poller = threading.Thread(target=manager._refresh_input_context)
    try:
        poller.start()
        assert entered.wait(1)
        manager.os_backend.get_input_context.side_effect = None
        manager.os_backend.get_input_context.return_value = InputContext(2, 20, 'he')
        manager._refresh_input_context()
    finally:
        release.set()
        poller.join(timeout=2)
    assert manager._input_context == InputContext(2, 20, 'he')


def test_stopping_cancels_pending_correction(manager):
    _prepare_correction(manager)
    manager._running = False
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'en')
    assert manager._correction_is_current() is False


def test_superseded_sample_does_not_cancel_unchanged_correction(manager):
    _prepare_correction(manager)
    entered, release = threading.Event(), threading.Event()
    results = []
    context = InputContext(1, 10, 'en')

    def old_sample():
        entered.set()
        release.wait(2)
        return context

    manager.os_backend.get_input_context.side_effect = old_sample
    guard = threading.Thread(target=lambda: results.append(manager._correction_is_current()))
    try:
        guard.start()
        assert entered.wait(1)
        manager.os_backend.get_input_context.side_effect = None
        manager.os_backend.get_input_context.return_value = context
        manager._refresh_input_context()
    finally:
        release.set()
        guard.join(timeout=2)
    assert results == [True]


@pytest.mark.parametrize('cancel_after', [0, 1, 2, 3])
def test_focus_change_stops_remaining_correction_stages(manager, cancel_after):
    _prepare_correction(manager)
    plan = CorrectionPlan(erase_len=4, inject_text='שלום', target_layout='he', send_enter=True)
    calls = []

    def record(name):
        return lambda *args, **kwargs: calls.append(name)

    for name in ('send_string_as_keys', 'send_backspaces', 'toggle_layout', 'send_vk_key'):
        getattr(manager.os_backend, name).side_effect = record(name)
    manager.os_backend.get_current_layout.side_effect = ['en', 'en', 'he']

    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(manager, '_correction_is_current',
                                              side_effect=lambda: len(calls) < cancel_after))
        stack.enter_context(mock.patch.object(hooks.time, 'sleep'))
        result = manager._execute_plan(plan)
    assert result is None
    assert len(calls) == cancel_after


def test_aborts_before_erasing_when_layout_is_already_target(manager):
    _prepare_correction(manager, target='en')
    plan = CorrectionPlan(erase_len=3, inject_text='the ', target_layout='en')
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'en')
    manager.os_backend.get_current_layout.return_value = 'en'
    with mock.patch.object(hooks.time, 'sleep'):
        result = manager._execute_plan(plan)
    assert result is None
    manager.os_backend.send_backspaces.assert_not_called()
    manager.os_backend.send_string_as_keys.assert_not_called()
    manager.os_backend.toggle_layout.assert_not_called()


def test_caps_fix_still_runs_when_already_in_target_hebrew_layout(manager):
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'he')
    manager._refresh_input_context()
    manager._correction_generation = manager._context_generation
    manager._correction_target = 'he'
    manager.is_correcting = True
    caps_on = [True]
    manager.os_backend.is_caps_lock_on.side_effect = lambda: caps_on[0]
    manager.os_backend.toggle_caps_lock.side_effect = lambda: caps_on.__setitem__(0, False)
    plan = CorrectionPlan(erase_len=3, inject_text='שלו', target_layout='he', fix_caps=True)
    manager.os_backend.get_current_layout.return_value = 'he'
    with mock.patch.object(hooks.time, 'sleep'):
        result = manager._execute_plan(plan)
    assert result == 'he'
    manager.os_backend.toggle_caps_lock.assert_called_once()
    manager.os_backend.send_backspaces.assert_called_once()
    manager.os_backend.send_string_as_keys.assert_called()
    manager.os_backend.toggle_layout.assert_not_called()


def test_external_layout_change_before_erase_cancels_correction(manager):
    """If per-window-layout updates the layout to target after correction starts
    but before erase runs, cancel without erasing."""
    engine = mock.Mock()
    engine.evaluate.return_value = (True, 10.0, False, False)
    manager.pipeline.engine = engine
    state = {'layout': 'he'}

    manager.os_backend.get_input_context.side_effect = lambda: InputContext('0xwinB', 2, state['layout'])
    manager.os_backend.get_current_layout.side_effect = lambda: state['layout']

    with mock.patch.object(hooks.time, 'sleep'):
        manager._refresh_input_context()
        started = threading.Event()
        release = threading.Event()
        orig_do_switch = manager._do_switch

        def gated_do_switch(plan):
            started.set()
            release.wait(2)
            return orig_do_switch(plan)

        with mock.patch.object(manager, '_do_switch', side_effect=gated_do_switch):
            try:
                manager._on_key(0x54, True)  # א
                manager._on_key(0x48, True)  # י
                assert manager._on_key(VK_SPACE, True) is True
                assert started.wait(1)
                # External daemon finishes switching layout to 'en' before erase starts.
                state['layout'] = 'en'
                manager._refresh_input_context()
            finally:
                release.set()
                if manager._switch_thread is not None:
                    manager._switch_thread.join(timeout=2)

    manager.os_backend.send_backspaces.assert_not_called()
    manager.os_backend.send_string_as_keys.assert_not_called()
    manager.os_backend.toggle_layout.assert_not_called()
    assert not manager.is_correcting


def test_inflight_ctrl_and_alt_shortcuts_are_not_replayed_as_text(manager):
    _prepare_correction(manager)
    plan = CorrectionPlan(erase_len=4, inject_text='שלום', target_layout='he')
    manager.os_backend.get_input_context.return_value = InputContext(1, 10, 'he')
    manager.os_backend.get_current_layout.return_value = 'he'
    manager._on_key(VK_LCONTROL, True)
    assert manager._on_key(0x43, True) is False  # Ctrl+C
    manager._on_key(VK_LCONTROL, False)
    manager._on_key(VK_LMENU, True)
    assert manager._on_key(VK_TAB, True) is False  # Alt+Tab
    manager._on_key(VK_LMENU, False)
    manager._do_switch(plan)
    manager.os_backend.send_string_as_keys.assert_not_called()
    manager.os_backend.send_vk_key.assert_not_called()
    assert not manager.pending_queue


@pytest.mark.parametrize('shift', [False, True])
def test_enter_trigger_replays_return_with_shift_state(manager, shift):
    engine = mock.Mock()
    engine.evaluate.return_value = (True, 10.0, False, False)
    manager.pipeline.engine = engine
    state = {'layout': 'en'}

    manager.os_backend.get_input_context.side_effect = lambda: InputContext(1, 10, state['layout'])
    manager.os_backend.get_current_layout.side_effect = lambda: state['layout']
    manager.os_backend.toggle_layout.side_effect = lambda t: state.__setitem__('layout', t)

    with mock.patch.object(hooks.time, 'sleep'):
        manager._refresh_input_context()
        manager._on_key(0x41, True)
        manager._on_key(0x4B, True)
        if shift:
            manager._on_key(VK_LSHIFT, True)
        assert manager._on_key(VK_RETURN, True) is True
        manager._switch_thread.join(timeout=2)

    manager.os_backend.send_vk_key.assert_called_once_with(VK_RETURN, shift=shift)


def test_queued_shift_enter_replays_shifted_return(manager):
    _prepare_correction(manager)
    manager.pending_queue.append((VK_RETURN, True, False))
    plan = CorrectionPlan(erase_len=4, inject_text='שלום', target_layout='he')
    state = {'layout': 'en'}
    manager.os_backend.get_input_context.side_effect = lambda: InputContext(1, 10, state['layout'])
    manager.os_backend.get_current_layout.side_effect = lambda: state['layout']
    manager.os_backend.toggle_layout.side_effect = lambda t: state.__setitem__('layout', t)
    with mock.patch.object(hooks.time, 'sleep'):
        manager._do_switch(plan)
    manager.os_backend.send_vk_key.assert_called_once_with(VK_RETURN, shift=True)
