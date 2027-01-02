"""Device lifecycle tests use mocked descriptors, never real input devices."""
import threading
from unittest import mock

import pytest

from core import os_linux
from core.engine import TypingPipeline, VK_A, VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_LWIN
from core.hooks import HookManager
from core.os_linux import LinuxOSBackend


def test_shutdown_stops_injection_even_with_old_descriptor():
    backend = LinuxOSBackend(desktop=None)
    backend._running = False
    backend._uinput = 99
    with mock.patch.object(os_linux.os, 'write') as write:
        backend._emit((30, 1))
    write.assert_not_called()


def test_failed_start_releases_created_device():
    backend = LinuxOSBackend(desktop=mock.Mock())
    with mock.patch.object(os_linux, '_create_uinput', return_value=99), \
            mock.patch.object(os_linux, '_read_caps_lock_sysfs', return_value=False), \
            mock.patch.object(backend, '_rescan', return_value=0), \
            mock.patch.object(backend, 'stop_hooks') as stop:
        with pytest.raises(PermissionError):
            backend.start_hooks(mock.Mock(), mock.Mock())
    stop.assert_called_once()


def test_manager_stop_clears_pending_sensitive_state():
    pipeline = TypingPipeline(engine=None)
    fake_os = mock.Mock()
    hm = HookManager(pipeline, mock.Mock(), {}, os_backend=fake_os)
    hm._running = True
    pipeline.on_key(VK_A, True, layout='en')
    pipeline.on_key(VK_LSHIFT, True)
    pipeline.on_key(VK_LCONTROL, True)
    pipeline.on_key(VK_LMENU, True)
    pipeline.on_key(VK_LWIN, True)
    hm.pending_queue.append((65, False, False))
    hm.stop()
    fake_os.stop_hooks.assert_called_once()
    assert not pipeline.buffer_active and not pipeline.buffer_shadow
    assert not pipeline.has_pending_text and not hm.pending_queue
    assert not any((pipeline.shift_pressed, pipeline.ctrl_pressed,
                    pipeline.alt_pressed, pipeline.win_pressed))


def test_manager_stop_joins_inflight_correction():
    fake_os = mock.Mock()
    hm = HookManager(TypingPipeline(engine=None), mock.Mock(), {}, os_backend=fake_os)
    hm._running = True
    entered = threading.Event()
    exited = threading.Event()

    def correction():
        entered.set()
        stopped = hm._stop_event.wait(timeout=2)
        if stopped and not hm._running:
            exited.set()

    worker = threading.Thread(target=correction)
    hm._switch_thread = worker
    try:
        worker.start()
        assert entered.wait(1)
        hm.stop()
    finally:
        hm._stop_event.set()
        worker.join(timeout=2)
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

    backend = LinuxOSBackend(desktop=None)
    backend._running = True
    backend._uinput = 99
    with mock.patch.object(os_linux.os, 'write', side_effect=write), \
            mock.patch.object(os_linux.os, 'close', side_effect=lambda fd: order.append('close')), \
            mock.patch.object(os_linux.fcntl, 'ioctl'):
        writer = threading.Thread(target=lambda: backend._emit((30, 1)))
        stopper = None
        try:
            writer.start()
            assert entered.wait(1)
            stopper = threading.Thread(target=lambda: (backend.stop_hooks(), stopped.set()))
            stopper.start()
            assert not stopped.wait(0.02)
            assert not order
        finally:
            finish_write.set()
            writer.join(timeout=2)
            if stopper is not None:
                stopper.join(timeout=2)
        assert stopped.is_set()
        assert backend._uinput is None
    assert order == ['write', 'close']


def test_stalled_reader_never_has_descriptors_closed_under_it():
    reader = mock.Mock()
    reader.is_alive.return_value = True
    backend = LinuxOSBackend(desktop=None)
    backend._running = True
    backend._uinput = 99
    backend._reader = reader
    with mock.patch.object(os_linux.os, 'close') as close:
        with pytest.raises(RuntimeError, match='service restart required'):
            backend.stop_hooks()
    close.assert_not_called()


def test_virtual_device_creation_failure_closes_descriptor():
    with mock.patch.object(os_linux.os, 'open', return_value=99), \
            mock.patch.object(os_linux.fcntl, 'ioctl', side_effect=OSError('failed')), \
            mock.patch.object(os_linux.os, 'close') as close:
        with pytest.raises(OSError):
            os_linux._create_uinput()
    close.assert_called_once_with(99)
