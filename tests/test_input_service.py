import asyncio
import contextlib
import os
import pwd
import signal
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from core.input_service import Controller, InputServer, SessionMonitor, peer_uid
from core.service_desktop import ServiceDesktop
from core.service_protocol import decode_message, encode_message

CONTEXT = {'window': '0x123', 'focus': 1, 'layout': 'en', 'exe': 'editor'}


class Worker:
    def __init__(self):
        self.running = False
        self.starts = []
        self.updates = []
        self.stops = 0

    def start(self, update):
        self.running = True
        self.starts.append(update)

    def stop(self):
        self.running = False
        self.stops += 1

    def update(self, update):
        self.updates.append(update)

    def status(self):
        return None


def message(context=CONTEXT, **extra):
    return {'version': 1, 'op': 'update', 'context': context, **extra}


def test_no_input_until_both_session_and_fresh_context():
    now = [10.0]
    worker = Worker()
    controller = Controller(worker, lambda: now[0])
    controller.connect()
    controller.update(message())
    assert not worker.running
    controller.set_session_allowed(True)
    controller.update(message())
    assert worker.running
    now[0] += 0.51
    controller.tick()
    assert not worker.running
    assert controller.context is None


def test_lock_disable_disconnect_release_worker_and_clear_context():
    for transition in ['lock', 'disable', 'disconnect', 'unknown_context']:
        worker = Worker()
        controller = Controller(worker)
        controller.connect()
        controller.set_session_allowed(True)
        controller.update(message())
        assert worker.running
        if transition == 'lock':
            controller.set_session_allowed(False)
        elif transition == 'disable':
            controller.update(message(settings={'enabled': False}))
        elif transition == 'unknown_context':
            controller.update(message(None))
        else:
            controller.disconnect()
        assert not worker.running


def test_reconnect_resets_preferences_and_needs_new_context():
    worker = Worker()
    controller = Controller(worker)
    controller.set_session_allowed(True)
    controller.connect()
    controller.update(message(settings={'enabled': False}))
    controller.disconnect()
    controller.connect()
    assert controller.settings['enabled']
    assert not worker.running
    controller.update(message())
    assert worker.running


def test_temporary_suspend_releases_input_until_timeout_or_resume():
    now = [10.0]
    worker = Worker()
    controller = Controller(worker, lambda: now[0])
    controller.connect()
    controller.set_session_allowed(True)
    controller.update(message(settings={'suspend_duration_sec': 2}))
    assert worker.running
    assert controller.update(message(suspend=True))['suspended']
    assert not worker.running
    now[0] += 1
    assert controller.update(message())['suspended']
    now[0] += 1
    assert not controller.update(message())['suspended']
    assert worker.running
    controller.update(message(suspend=True))
    assert not controller.update(message(suspend=False))['suspended']
    assert worker.running


@pytest.mark.skipif(sys.platform != 'linux', reason='prctl is Linux-only')
def test_worker_core_dumps_can_be_disabled():
    subprocess.run([sys.executable, '-c', '''
import ctypes
from core.input_service import _disable_core_dumps
_disable_core_dumps()
assert ctypes.CDLL(None).prctl(3, 0, 0, 0, 0) == 0
'''], check=True)


def test_settings_merge_and_worker_failure_rate_limit():
    now = [10.0]
    worker = Worker()
    controller = Controller(worker, lambda: now[0])
    controller.connect()
    controller.set_session_allowed(True)
    controller.update(message(settings={'baseline_delta': 7.0}))
    controller.update(message(settings={'sensitivity_alpha': 0.3}))
    assert worker.updates[-1]['settings']['baseline_delta'] == 7
    worker.running = False
    controller.update(message())
    assert len(worker.starts) == 1
    now[0] += 2.1
    controller.update(message())
    assert len(worker.starts) == 2


class _WaitingCondition:
    """Wrap a threading.Condition to signal an event when a thread begins waiting."""

    def __init__(self, condition, waiting_event):
        self._condition = condition
        self._waiting_event = waiting_event

    def __enter__(self):
        return self._condition.__enter__()

    def __exit__(self, *args):
        return self._condition.__exit__(*args)

    def wait(self, timeout=None):
        self._waiting_event.set()
        return self._condition.wait(timeout)

    def notify_all(self):
        self._condition.notify_all()


def _start_layout_switch(desktop, target='he'):
    waiting = threading.Event()
    real_condition = desktop._condition
    desktop._condition = _WaitingCondition(real_condition, waiting)
    errors = []

    def switch():
        try:
            desktop.set_layout(target)
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=switch)
    thread.start()
    return thread, waiting, errors, real_condition


def test_layout_request_requires_ack_same_focus_and_matching_layout():
    desktop = ServiceDesktop()
    desktop.update(dict(CONTEXT))
    thread, waiting, errors, real_condition = _start_layout_switch(desktop, 'he')
    try:
        assert waiting.wait(timeout=1.0)
        request = desktop.pending_request()
        assert request['target'] == 'he'
        desktop.update(CONTEXT | {'layout': 'he'}, {'id': request['id'], 'ok': True})
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert not errors
        assert desktop.pending_request() is None
    finally:
        desktop._condition = real_condition
        desktop.disconnect()
        thread.join(timeout=2.0)


@pytest.mark.parametrize('cancel', ['focus', 'disconnect', 'negative_ack'])
def test_layout_change_cancelled_safely(cancel):
    desktop = ServiceDesktop()
    desktop.update(dict(CONTEXT))
    thread, waiting, errors, real_condition = _start_layout_switch(desktop, 'he')
    try:
        assert waiting.wait(timeout=1.0)
        request = desktop.pending_request()
        if cancel == 'focus':
            desktop.update(CONTEXT | {'focus': 2})
        elif cancel == 'disconnect':
            desktop.disconnect()
        else:
            desktop.update(CONTEXT, {'id': request['id'], 'ok': False})
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], TimeoutError)
    finally:
        desktop._condition = real_condition
        desktop.disconnect()
        thread.join(timeout=2.0)


def test_service_desktop_rejects_invalid_target_and_concurrent_set_layout():
    desktop = ServiceDesktop()
    desktop.update(dict(CONTEXT))
    with pytest.raises(ValueError, match='Unsupported layout'):
        desktop.set_layout('fr')

    thread, waiting, errors, real_condition = _start_layout_switch(desktop, 'he')
    try:
        assert waiting.wait(timeout=1.0)
        with pytest.raises(RuntimeError, match='unavailable'):
            desktop.set_layout('he')
    finally:
        desktop._condition = real_condition
        desktop.disconnect()
        thread.join(timeout=2.0)
    assert len(errors) == 1 and isinstance(errors[0], TimeoutError)


def test_service_desktop_deadline_timeout():
    now = [10.0]
    desktop = ServiceDesktop(clock=lambda: now[0])
    desktop.update(dict(CONTEXT))
    thread, waiting, errors, real_condition = _start_layout_switch(desktop, 'he')
    try:
        assert waiting.wait(timeout=1.0)
        now[0] += 0.51
        with real_condition:
            real_condition.notify_all()
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], TimeoutError)
        assert desktop.pending_request() is None
    finally:
        desktop._condition = real_condition
        desktop.disconnect()
        thread.join(timeout=2.0)


def test_service_desktop_ignores_unacked_layout_and_mismatched_ack_id():
    desktop = ServiceDesktop()
    desktop.update(dict(CONTEXT))
    thread, waiting, errors, real_condition = _start_layout_switch(desktop, 'he')
    try:
        assert waiting.wait(timeout=1.0)
        request = desktop.pending_request()
        # Layout changed without acknowledgement must not complete early.
        desktop.update(CONTEXT | {'layout': 'he'})
        assert thread.is_alive()
        assert desktop.pending_request() is not None

        # Mismatched acknowledgement id must be ignored.
        desktop.update(CONTEXT | {'layout': 'he'}, {'id': request['id'] + 99, 'ok': True})
        assert thread.is_alive()
        assert desktop.pending_request() is not None

        desktop.update(CONTEXT | {'layout': 'he'}, {'id': request['id'], 'ok': True})
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert not errors
    finally:
        desktop._condition = real_condition
        desktop.disconnect()
        thread.join(timeout=2.0)


def test_desktop_metadata_expiration():
    now = [10.0]
    desktop = ServiceDesktop(clock=lambda: now[0])
    desktop.update(dict(CONTEXT))
    assert desktop.get_layout() == 'en'
    now[0] += 0.51
    assert desktop.get_layout() == 'unknown'
    assert desktop.input_identity() == (None, None)
    assert desktop.foreground_exe() == ''


def test_session_signals_are_authenticated_and_fail_closed():
    allowed = []
    monitor = SessionMonitor(1000, 'seat0', allowed.append)
    monitor.owner = ':1.2'
    monitor.session_path = '/session/test'
    sleep = SimpleNamespace(sender=':1.3', interface='org.freedesktop.login1.Manager',
                            member='PrepareForSleep', body=[True], path='/org/freedesktop/login1')
    monitor._signal(sleep)
    assert not allowed
    sleep.sender = ':1.2'
    monitor._signal(sleep)
    assert allowed == [False]
    assert monitor.sleeping
    monitor._signal(SimpleNamespace(sender=':1.2', interface='org.freedesktop.login1.Session',
                                   member='Lock', body=[], path='/session/test'))
    assert monitor.locked
    assert allowed[-1] is False


def test_session_monitor_name_owner_changed_disconnects_and_denies():
    allowed = []
    disconnected = []
    monitor = SessionMonitor(1000, 'seat0', allowed.append)
    monitor.owner = ':1.2'
    monitor.bus = SimpleNamespace(disconnect=lambda: disconnected.append(True))

    # Other bus names are ignored.
    monitor._signal(SimpleNamespace(
        sender='org.freedesktop.DBus',
        interface='org.freedesktop.DBus',
        member='NameOwnerChanged',
        body=['org.example.Other', ':1.5', ''],
        path='/org/freedesktop/DBus',
    ))
    assert monitor.owner == ':1.2'
    assert not allowed
    assert not disconnected

    monitor._signal(SimpleNamespace(
        sender='org.freedesktop.DBus',
        interface='org.freedesktop.DBus',
        member='NameOwnerChanged',
        body=['org.freedesktop.login1', ':1.2', ''],
        path='/org/freedesktop/DBus',
    ))
    assert monitor.owner is None
    assert monitor.generation == 1
    assert allowed == [False]
    assert disconnected == [True]


def test_session_monitor_properties_changed_and_unlock():
    allowed = []
    monitor = SessionMonitor(1000, 'seat0', allowed.append)
    monitor.owner = ':1.2'
    monitor.session_path = '/session/test'

    # Non-sensitive property change is ignored.
    monitor._signal(SimpleNamespace(
        sender=':1.2',
        interface='org.freedesktop.DBus.Properties',
        member='PropertiesChanged',
        body=['org.freedesktop.login1.Session', {'IdleHint': SimpleNamespace(value=True)}, []],
        path='/session/test',
    ))
    assert monitor.generation == 0
    assert not allowed

    # Sensitive changed property locks and denies.
    monitor._signal(SimpleNamespace(
        sender=':1.2',
        interface='org.freedesktop.DBus.Properties',
        member='PropertiesChanged',
        body=['org.freedesktop.login1.Session', {'LockedHint': SimpleNamespace(value=True)}, []],
        path='/session/test',
    ))
    assert monitor.locked is True
    assert monitor.saw_locked_hint is True
    assert monitor.generation == 1
    assert allowed == [False]

    # Unlock clears locked flag and bumps generation without granting access before refresh.
    monitor._signal(SimpleNamespace(
        sender=':1.2',
        interface='org.freedesktop.login1.Session',
        member='Unlock',
        body=[],
        path='/session/test',
    ))
    assert monitor.locked is False
    assert monitor.generation == 2
    assert allowed == [False]

    # Sensitive invalidated property also bumps generation and denies.
    monitor._signal(SimpleNamespace(
        sender=':1.2',
        interface='org.freedesktop.DBus.Properties',
        member='PropertiesChanged',
        body=['org.freedesktop.login1.Session', {}, ['Active']],
        path='/session/test',
    ))
    assert monitor.generation == 3
    assert allowed == [False, False]


@pytest.mark.parametrize('sessions', [
    [],
    [
        ['1', 1000, 'ariel', 'seat0', '/session/one'],
        ['2', 1000, 'ariel', 'seat0', '/session/two'],
    ],
])
def test_session_monitor_rejects_ambiguous_session_count(sessions):
    async def run():
        allowed = []
        monitor = SessionMonitor(1000, 'seat0', allowed.append)
        properties = {
            'Active': True, 'State': 'active', 'Remote': False, 'Type': 'wayland',
            'Class': 'user', 'Seat': ['seat0', '/seat'], 'User': [1000, '/user'],
            'LockedHint': False,
        }

        async def read_properties(_path, interface):
            return {'PreparingForSleep': False} if interface.endswith('Manager') else properties

        async def call(*_args):
            return [sessions]

        monitor._properties = read_properties
        monitor._call = call
        await monitor._refresh()
        assert allowed == [False]

    asyncio.run(run())


def test_session_state_requires_matching_local_unlocked_wayland_user():
    async def run():
        allowed = []
        monitor = SessionMonitor(1000, 'seat0', allowed.append)
        properties = {'Active': True, 'State': 'active', 'Remote': False, 'Type': 'wayland',
                      'Class': 'user', 'Seat': ['seat0', '/seat'], 'User': [1000, '/user'],
                      'LockedHint': False}
        async def read_properties(path, interface):
            return {'PreparingForSleep': False} if interface.endswith('Manager') else properties
        async def call(*args):
            return [[['1', 1000, 'ariel', 'seat0', '/session/test']]]
        monitor._properties = read_properties
        monitor._call = call
        await monitor._refresh()
        assert allowed[-1] is True
        for key, bad in [('LockedHint', True), ('Active', False), ('Remote', True),
                         ('Type', 'tty'), ('Seat', ['seat1']), ('User', [1001])]:
            old = properties[key]
            properties[key] = bad
            await monitor._refresh()
            assert allowed[-1] is False
            properties[key] = old
        monitor.sleep_signal = True
        await monitor._refresh()
        assert allowed[-1] is False
    asyncio.run(run())


def test_peer_credentials_use_kernel_identity():
    left, right = socket.socketpair()
    try:
        assert peer_uid(left) == os.getuid()
    finally:
        left.close()
        right.close()


def test_lock_signal_during_refresh_cannot_be_overwritten_by_stale_properties():
    async def run():
        allowed = []
        monitor = SessionMonitor(1000, 'seat0', allowed.append)
        monitor.owner = ':1.2'
        monitor.session_path = '/session/test'
        monitor.saw_locked_hint = True

        async def read_properties(path, interface):
            if interface.endswith('Manager'):
                return {'PreparingForSleep': False}
            monitor._signal(SimpleNamespace(sender=monitor.owner, path=path,
                                            interface=interface, member='Lock', body=[]))
            return {'Active': True, 'State': 'active', 'Remote': False, 'Type': 'wayland',
                    'Class': 'user', 'Seat': ['seat0'], 'User': [1000], 'LockedHint': False}

        async def list_sessions(*args):
            return [[['1', 1000, 'ariel', 'seat0', monitor.session_path]]]

        monitor._properties = read_properties
        monitor._call = list_sessions
        await monitor._refresh()
        assert monitor.locked
        assert allowed and not any(allowed)
    asyncio.run(run())


def test_real_socket_rejects_other_uid_and_malicious_messages(tmp_path):
    async def run():
        worker = Worker()
        controller = Controller(worker)
        controller.set_session_allowed(True)
        handler = InputServer(os.getuid() + 1, controller)
        path = str(tmp_path / 'control.sock')
        server = await asyncio.start_unix_server(handler.handle, path)
        async with server:
            reader, writer = await asyncio.open_unix_connection(path)
            assert await reader.read() == b''
            writer.close()
            await writer.wait_closed()
            handler.uid = os.getuid()
            reader, writer = await asyncio.open_unix_connection(path)
            writer.write(encode_message(message()))
            await writer.drain()
            response = decode_message(await reader.readline())
            assert response['status'] == 'starting'
            assert worker.running
            writer.write(encode_message(message(op='type', text='private')))
            await writer.drain()
            assert await reader.read() == b''
            assert not worker.running
            writer.close()
            await writer.wait_closed()
    asyncio.run(run())


def test_session_monitor_respects_session_types():
    allowed = []
    session_type = 'x11'

    async def fake_properties(path, interface):
        if interface == 'org.freedesktop.login1.Manager':
            return {'PreparingForSleep': False}
        return {
            'Active': True,
            'State': 'active',
            'Remote': False,
            'Type': session_type,
            'Class': 'user',
            'Seat': ['seat0'],
            'User': [1000],
            'LockedHint': False,
        }

    async def fake_call(path, interface, member, *_args):
        assert member == 'ListSessions'
        return [[('1', 1000, 'ariel', 'seat0', '/org/freedesktop/login1/session/_31')]]

    default_monitor = SessionMonitor(1000, 'seat0', allowed.append)
    default_monitor._properties = fake_properties
    default_monitor._call = fake_call
    for current, expected in [('wayland', True), ('x11', True), ('tty', False)]:
        session_type = current
        asyncio.run(default_monitor._refresh())
        assert allowed[-1] is expected

    session_type = 'x11'
    allowed.clear()
    x11_monitor = SessionMonitor(1000, 'seat0', allowed.append, session_types=('x11',))
    x11_monitor._properties = fake_properties
    x11_monitor._call = fake_call
    asyncio.run(x11_monitor._refresh())
    assert allowed[-1] is True

    allowed.clear()
    wayland_only = SessionMonitor(1000, 'seat0', allowed.append, session_types=('wayland',))
    wayland_only._properties = fake_properties
    wayland_only._call = fake_call
    asyncio.run(wayland_only._refresh())
    assert allowed[-1] is False


def test_parse_session_types():
    from core.input_service import parse_session_types

    assert parse_session_types('wayland,x11') == ('wayland', 'x11')
    assert parse_session_types(' x11 , wayland , x11 ') == ('x11', 'wayland')
    assert parse_session_types('wayland') == ('wayland',)

    for bad in ('', ' , ', 'tty', 'wayland,tty', 'Wayland'):
        with pytest.raises(ValueError):
            parse_session_types(bad)


def test_session_monitor_rejects_invalid_session_types():
    for bad in ((), ('tty',), ('wayland', 'tty'), 'wayland'):
        with pytest.raises(ValueError):
            SessionMonitor(1000, 'seat0', lambda _allowed: None, session_types=bad)


def test_cli_parses_session_types(monkeypatch):
    from core import input_service

    captured = []

    async def fake_serve(user, seat, path, session_types=('wayland', 'x11')):
        captured.append((user, seat, path, session_types))

    monkeypatch.setattr(input_service, '_disable_core_dumps', lambda: None)
    monkeypatch.setattr(input_service, 'serve', fake_serve)

    monkeypatch.setattr(sys, 'argv', ['switchlang-input-service', '--user', 'ariel'])
    input_service.main()
    assert captured[-1] == ('ariel', 'seat0', '/run/switchlang/control.sock', ('wayland', 'x11'))

    monkeypatch.setattr(
        sys,
        'argv',
        ['switchlang-input-service', '--user', 'ariel', '--session-types', ' x11 , wayland , x11 '],
    )
    input_service.main()
    assert captured[-1][3] == ('x11', 'wayland')

    monkeypatch.setattr(
        sys,
        'argv',
        ['switchlang-input-service', '--user', 'ariel', '--session-types', 'tty'],
    )
    with pytest.raises(SystemExit) as exc_info:
        input_service.main()
    assert exc_info.value.code == 2


def test_serve_exits_promptly_on_sigterm_with_active_client(tmp_path, monkeypatch):
    from core import input_service

    async def idle_monitor(self):
        await asyncio.sleep(3600)

    monkeypatch.setattr(input_service.SessionMonitor, 'run', idle_monitor)

    async def run():
        sock_path = tmp_path / 'control.sock'
        user = pwd.getpwuid(os.getuid()).pw_name
        loop = asyncio.get_running_loop()
        real_add_handler = loop.add_signal_handler
        sigterm_callbacks = []
        handler_installed = asyncio.Event()

        def capture_signal_handler(sig, callback, *args):
            if sig == signal.SIGTERM:
                sigterm_callbacks.append((callback, args))
                handler_installed.set()
                return
            real_add_handler(sig, callback, *args)

        monkeypatch.setattr(loop, 'add_signal_handler', capture_signal_handler)
        serve_task = asyncio.create_task(
            input_service.serve(user, 'seat0', str(sock_path), ('wayland', 'x11'))
        )
        deadline = time.monotonic() + 2.0
        while not sock_path.exists():
            if serve_task.done():
                await serve_task
                raise AssertionError('serve() exited before creating socket')
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Timed out waiting for socket {sock_path}')
            await asyncio.sleep(0.01)

        await asyncio.wait_for(handler_installed.wait(), timeout=2.0)
        reader, writer = await asyncio.open_unix_connection(str(sock_path))
        got_reply = asyncio.Event()

        async def heartbeat_client():
            payload = encode_message(message(settings={'enabled': False}))
            try:
                while True:
                    writer.write(payload)
                    await writer.drain()
                    raw = await reader.readline()
                    if not raw:
                        break
                    decode_message(raw)
                    got_reply.set()
                    await asyncio.sleep(0.02)
            except OSError:
                pass
            finally:
                writer.close()
                with contextlib.suppress(OSError):
                    await writer.wait_closed()

        client_task = asyncio.create_task(heartbeat_client())
        try:
            await asyncio.wait_for(got_reply.wait(), timeout=2.0)
            callback, args = sigterm_callbacks[0]
            callback(*args)
            await asyncio.wait_for(serve_task, timeout=1.0)
            assert not sock_path.exists()
        finally:
            client_task.cancel()
            await asyncio.gather(client_task, return_exceptions=True)
            if not serve_task.done():
                serve_task.cancel()
                await asyncio.gather(serve_task, return_exceptions=True)

    asyncio.run(run())


def test_engine_worker_stop_warns_when_sigkill_needed(caplog):
    from core.input_service import EngineWorker

    class StubbornProcess:
        def __init__(self):
            self.alive = True
            self.terminated = False
            self.killed = False
            self.closed = False

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.terminated = True

        def join(self, timeout=None):
            if self.killed:
                self.alive = False

        def kill(self):
            self.killed = True

        def close(self):
            self.closed = True

    worker = EngineWorker()
    proc = StubbornProcess()
    worker.process = proc
    with caplog.at_level('WARNING', logger='switchlang.service'):
        worker.stop()
    assert proc.terminated and proc.killed and proc.closed
    assert 'sending SIGKILL' in caplog.text


def test_engine_worker_stop_cleans_up_when_process_start_fails(monkeypatch):
    import errno
    import multiprocessing
    from core.input_service import EngineWorker

    ctx = multiprocessing.get_context('spawn')
    worker = EngineWorker(ctx)
    controller = Controller(worker, clock=lambda: 10.0)
    controller.connect()
    controller.set_session_allowed(True)
    monkeypatch.setattr(
        ctx.Process, 'start',
        lambda self: (_ for _ in ()).throw(OSError(errno.EAGAIN, 'Resource temporarily unavailable')),
    )

    response = controller.update(message())
    assert response['status'] == 'input_unavailable'
    assert worker.process is None
    assert worker.updates is None
    assert worker.statuses is None
    controller.disconnect()


def test_controller_reports_input_unavailable_after_unexpected_worker_exit():
    now = [10.0]

    class CrashingWorker(Worker):
        def __init__(self):
            super().__init__()
            self.process = None

        def start(self, update):
            super().start(update)
            self.process = SimpleNamespace(exitcode=1)

        def stop(self):
            super().stop()
            self.process = None

        def status(self):
            return {'version': 1, 'enabled': True, 'suspended': False,
                    'active': False, 'status': 'input_unavailable'}

    worker = CrashingWorker()
    controller = Controller(worker, lambda: now[0])
    controller.connect()
    controller.set_session_allowed(True)

    r1 = controller.update(message())
    assert r1['status'] == 'input_unavailable'

    worker.running = False
    now[0] += 0.1
    r2 = controller.update(message())
    assert r2['status'] == 'input_unavailable'

    now[0] += 1.0
    r3 = controller.update(message())
    assert r3['status'] == 'input_unavailable'
    assert len(worker.starts) == 1


def test_engine_process_reports_suspended_status_when_manager_suspended(monkeypatch):
    import queue
    from core import input_service
    import core.engine
    import core.hooks
    import core.quadgram

    started = threading.Event()

    captured = {}

    class FakeManager:
        def __init__(self, pipeline, blacklist, config, os_backend=None):
            captured['blacklist'] = blacklist
            captured['os_backend'] = os_backend
            self.enabled = True
            self.is_suspended = True

        def start(self):
            started.set()

        def stop(self):
            pass

        def apply_config(self, config):
            pass

    monkeypatch.setattr(input_service, '_disable_core_dumps', lambda: None)
    monkeypatch.setattr(core.quadgram, 'load_models', lambda *a, **kw: {'en': None, 'he': None})
    monkeypatch.setattr(core.engine.TypingPipeline, 'from_models', classmethod(lambda cls, *a, **kw: object()))
    monkeypatch.setattr(core.hooks, 'HookManager', FakeManager)

    updates = queue.Queue()
    statuses = queue.Queue()
    settings = dict(input_service.DEFAULT_SETTINGS)
    updates.put({'context': dict(CONTEXT), 'settings': settings})
    emitted = []

    def observe_and_stop():
        try:
            assert started.wait(timeout=2.0)
            captured['check_context_on_key'] = captured['os_backend'].check_context_on_key
            captured['exe'] = captured['blacklist'].get_foreground_exe()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                try:
                    status = statuses.get(timeout=0.1)
                except queue.Empty:
                    continue
                emitted.append(status)
                if status['active']:
                    break
        except Exception as exc:
            captured['error'] = exc
        finally:
            updates.put({'context': None, 'settings': settings})

    observer = threading.Thread(target=observe_and_stop, daemon=True)
    observer.start()
    input_service._engine_process(updates, statuses)
    observer.join(timeout=2.0)

    assert 'error' not in captured, captured.get('error')
    assert captured['check_context_on_key'] is True
    assert captured['exe'] == CONTEXT['exe']

    while not statuses.empty():
        emitted.append(statuses.get_nowait())
    assert any(s['active'] and s['suspended'] and s['status'] == 'suspended' for s in emitted)
