"""Input and exception contents must never reach operational diagnostics."""
import logging
from unittest import mock

from core import hooks
from core.engine import CorrectionPlan, EvaluationEngine, TypingPipeline
from core.hooks import HookManager
from core.os_linux import LinuxOSBackend
from core.osapi import InputContext


SECRET = 'private-passphrase-8493'


class FixedModel:
    def score(self, text):
        return 0.0


def test_debug_evaluation_never_writes_words(caplog):
    caplog.set_level(logging.DEBUG)
    engine = EvaluationEngine(FixedModel(), FixedModel())
    with mock.patch('builtins.open', side_effect=AssertionError('unexpected file access')):
        engine.evaluate(SECRET, SECRET[::-1], 3.0)
    assert SECRET not in caplog.text
    assert SECRET[::-1] not in caplog.text


def test_correction_and_buffer_logs_do_not_include_text(caplog):
    caplog.set_level(logging.DEBUG)
    engine = mock.Mock()
    engine.evaluate.side_effect = [
        (False, 2.0, False, True),
        (True, 10.0, False, False),
    ]
    pipeline = TypingPipeline(engine=engine)
    # Drive real pipeline evaluation, lookback plan construction, and reset with SECRET.
    pipeline._buffer_active = SECRET
    pipeline._buffer_shadow = SECRET[::-1]
    pipeline.on_key(0x20, True, layout='en')  # Space -> evaluates & pushes to history
    pipeline._buffer_active = SECRET
    pipeline._buffer_shadow = SECRET[::-1]
    decision = pipeline.on_key(0x20, True, layout='en')  # Space -> triggers retroactive plan
    assert decision.plan is not None and decision.plan.is_retroactive
    pipeline.reset('privacy_test')

    fake_os = mock.Mock()
    fake_os.get_input_context.return_value = InputContext(1, 10, 'en')
    fake_os.get_current_layout.return_value = 'en'
    fake_os.toggle_layout.side_effect = RuntimeError(SECRET)
    hm = HookManager(pipeline, mock.Mock(), {}, os_backend=fake_os)
    hm._running = True
    hm._input_context = InputContext(1, 10, 'en')
    hm._correction_generation = hm._context_generation
    hm._correction_target = 'he'
    hm.is_correcting = True

    with mock.patch.object(hooks.time, 'sleep'):
        hm._execute_plan(CorrectionPlan(erase_len=len(SECRET), inject_text=SECRET[::-1], target_layout='he'))
        hm._execute_plan(decision.plan)
    assert SECRET not in caplog.text
    assert SECRET[::-1] not in caplog.text


def test_callback_exception_message_is_private(caplog):
    caplog.set_level(logging.DEBUG)
    backend = LinuxOSBackend(desktop=None)
    backend._on_key = mock.Mock(side_effect=RuntimeError(SECRET))
    backend._emit = mock.Mock()
    backend._on_keyboard_event(30, 1)
    assert SECRET not in caplog.text
    assert 'keyboard callback' in caplog.text


def test_windows_callback_exception_message_is_private(caplog):
    import ctypes
    from core import os_windows

    caplog.set_level(logging.DEBUG)
    hu32 = mock.Mock()
    hu32.CallNextHookEx.return_value = 0
    backend = os_windows.WindowsOSBackend(user32=mock.Mock(), kernel32=mock.Mock(), hook_user32=hu32)
    backend._on_key = mock.Mock(side_effect=RuntimeError(SECRET))
    backend._on_click = mock.Mock(side_effect=RuntimeError(SECRET))
    kb = os_windows.KBDLLHOOKSTRUCT(vkCode=0x41, flags=0)
    backend._kb_hook_callback(os_windows.HC_ACTION, os_windows.WM_KEYDOWN, ctypes.addressof(kb))
    backend._mouse_hook_callback(os_windows.HC_ACTION, os_windows.WM_LBUTTONDOWN, 0)
    assert SECRET not in caplog.text


def test_operational_error_logs_omit_exception_text(caplog):
    from core import input_service, service_client

    caplog.set_level(logging.WARNING)

    class FailingWorker:
        def __init__(self):
            self.running = True
            self.process = None

        def start(self, _update):
            raise RuntimeError(SECRET)

        def stop(self):
            self.running = False

    controller = input_service.Controller(FailingWorker())
    controller.set_session_allowed(True)
    controller.connect()
    controller.update({
        'version': 1,
        'op': 'update',
        'context': {'window': '0x1', 'focus': 1, 'layout': 'en', 'exe': 'editor'},
    })

    class FailingDesktop:
        def set_layout(self, _target):
            raise RuntimeError(SECRET)

    with mock.patch.object(
        service_client,
        'sample_context',
        return_value={'window': '0x1', 'focus': 1, 'layout': 'en', 'exe': 'editor'},
    ):
        service_client.perform_layout_request(
            FailingDesktop(),
            {'id': 1, 'target': 'he', 'window': '0x1', 'focus': 1, 'expires_at': 1e18},
        )

    assert SECRET not in caplog.text
    assert 'Input worker IPC failed (RuntimeError)' in caplog.text
    assert 'Layout switch failed (RuntimeError)' in caplog.text
