"""Input and exception contents must never reach operational diagnostics."""
import logging
from unittest import mock

from core import os_linux, switcher
from core.engine import EvaluationEngine
from core.hooks import HookManager, _WordEntry
from core.sensitivity import SensitivityManager


SECRET = 'private-passphrase-8493'


class FixedModel:
    def score(self, text):
        return 0.0


def test_debug_evaluation_never_writes_words(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    engine = EvaluationEngine(FixedModel(), FixedModel(), storage_dir=str(tmp_path), enable_logging=True)
    engine.set_enable_logging(True)
    engine.evaluate(SECRET, SECRET[::-1], 3.0)
    assert not list(tmp_path.iterdir())
    assert SECRET not in caplog.text


def test_correction_and_buffer_logs_do_not_include_text(caplog):
    caplog.set_level(logging.DEBUG)
    engine = EvaluationEngine(FixedModel(), FixedModel(), enable_logging=False)
    hm = HookManager(engine, SensitivityManager(), mock.Mock(), {})
    hm.buffer_active = SECRET
    hm.buffer_shadow = SECRET[::-1]
    hm.history_deque.append(_WordEntry(SECRET, SECRET[::-1], ' ', True, False, 0))
    hm._build_correction_block()
    hm._evaluate_current('en')
    with mock.patch.object(switcher, 'get_current_layout', return_value='en'), \
            mock.patch.object(switcher, 'send_string_as_keys'), \
            mock.patch.object(switcher, 'send_backspaces'), \
            mock.patch.object(switcher, 'toggle_layout', side_effect=RuntimeError(SECRET)):
        switcher.execute_switch(SECRET, SECRET[::-1], 'he')
        switcher.execute_switch(SECRET, SECRET[::-1], 'he', correction_block=list(hm.history_deque))
    assert SECRET not in caplog.text
    assert SECRET[::-1] not in caplog.text


def test_callback_exception_message_is_private(caplog):
    caplog.set_level(logging.DEBUG)
    with mock.patch.object(os_linux, '_on_key', side_effect=RuntimeError(SECRET)), \
            mock.patch.object(os_linux, '_emit'):
        os_linux._on_keyboard_event(30, 1)
    assert SECRET not in caplog.text
    assert 'keyboard callback' in caplog.text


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
