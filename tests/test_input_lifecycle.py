"""Device lifecycle tests use mocked descriptors, never real input devices."""
import threading
from unittest import mock

from core import os_linux, osapi
from core.hooks import HookManager
from core.sensitivity import SensitivityManager


def test_shutdown_stops_injection_even_with_old_descriptor():
    with mock.patch.object(os_linux, '_running', False), \
            mock.patch.object(os_linux, '_uinput', 99), \
            mock.patch.object(os_linux.os, 'write') as write:
        os_linux._emit((30, 1))
    write.assert_not_called()


def test_failed_start_releases_created_device():
    with mock.patch.object(os_linux, 'desktop', mock.Mock()), \
            mock.patch.object(os_linux, '_create_uinput', return_value=99), \
            mock.patch.object(os_linux, '_read_caps_lock_sysfs', return_value=False), \
            mock.patch.object(os_linux, '_rescan', return_value=0), \
            mock.patch.dict(os_linux._keyboards, {}, clear=True), \
            mock.patch.object(os_linux, 'stop_hooks') as stop:
        try:
            os_linux.start_hooks(mock.Mock(), mock.Mock())
        except PermissionError:
            pass
        else:
            raise AssertionError('Missing keyboards must prevent startup')
    stop.assert_called_once()


def test_manager_stop_clears_pending_sensitive_state():
    hm = HookManager(mock.Mock(), SensitivityManager(), mock.Mock(), {})
    hm._running = True
    hm.buffer_active = 'private'
    hm.buffer_shadow = 'secret'
    hm.history_deque.append('private history')
    hm.pending_queue.append((65, False, False))
    hm._shift_pressed = hm._ctrl_pressed = hm._alt_pressed = hm._win_pressed = True
    with mock.patch.object(osapi, 'stop_hooks'):
        hm.stop()
    assert not hm.buffer_active and not hm.buffer_shadow
    assert not hm.history_deque and not hm.pending_queue
    assert not any((hm._shift_pressed, hm._ctrl_pressed, hm._alt_pressed, hm._win_pressed))


def test_manager_stop_joins_inflight_correction():
    hm = HookManager(mock.Mock(), SensitivityManager(), mock.Mock(), {})
    hm._running = True
    entered = threading.Event()
    exited = threading.Event()

    def correction():
        entered.set()
        while hm._running:
            exited.wait(0.001)
        exited.set()

    worker = threading.Thread(target=correction)
    hm._switch_thread = worker
    worker.start()
    assert entered.wait(1)
    with mock.patch.object(osapi, 'stop_hooks'):
        hm.stop()
    assert not worker.is_alive()
    assert exited.is_set()


def test_virtual_device_close_waits_for_inflight_write():
    entered, finish_write, stopped = threading.Event(), threading.Event(), threading.Event()
    order = []

    def write(fd, data):
        entered.set()
        assert finish_write.wait(1)
        order.append('write')
        return len(data)

    with mock.patch.object(os_linux, '_running', True), \
            mock.patch.object(os_linux, '_uinput', 99), \
            mock.patch.object(os_linux, '_reader', None), \
            mock.patch.object(os_linux, '_inotify', None), \
            mock.patch.object(os_linux, '_stop_event', threading.Event()), \
            mock.patch.dict(os_linux._keyboards, {}, clear=True), \
            mock.patch.dict(os_linux._pointers, {}, clear=True), \
            mock.patch.object(os_linux, 'desktop', None), \
            mock.patch.object(os_linux.os, 'write', side_effect=write), \
            mock.patch.object(os_linux.os, 'close', side_effect=lambda fd: order.append('close')), \
            mock.patch.object(os_linux.fcntl, 'ioctl'):
        writer = threading.Thread(target=lambda: os_linux._emit((30, 1)))
        writer.start()
        assert entered.wait(1)
        stopper = threading.Thread(target=lambda: (os_linux.stop_hooks(), stopped.set()))
        stopper.start()
        assert not stopped.wait(0.02)
        assert not order
        finish_write.set()
        writer.join(1)
        stopper.join(1)
        assert stopped.is_set()
        assert os_linux._uinput is None
    assert order == ['write', 'close']


def test_stalled_reader_never_has_descriptors_closed_under_it():
    import pytest

    reader = mock.Mock()
    reader.is_alive.return_value = True
    with mock.patch.object(os_linux, '_running', True), \
            mock.patch.object(os_linux, '_uinput', 99), \
            mock.patch.object(os_linux, '_reader', reader), \
            mock.patch.object(os_linux, '_stop_event', threading.Event()), \
            mock.patch.object(os_linux, 'desktop', None), \
            mock.patch.object(os_linux.os, 'close') as close:
        with pytest.raises(RuntimeError, match='service restart required'):
            os_linux.stop_hooks()
    close.assert_not_called()


def test_virtual_device_creation_failure_closes_descriptor():
    import pytest

    with mock.patch.object(os_linux.os, 'open', return_value=99), \
            mock.patch.object(os_linux.fcntl, 'ioctl', side_effect=OSError('failed')), \
            mock.patch.object(os_linux.os, 'close') as close:
        with pytest.raises(OSError):
            os_linux._create_uinput()
    close.assert_called_once_with(99)
