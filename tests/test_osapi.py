"""
test_osapi.py — every OSBackend adapter imports cleanly and satisfies the full OSBackend seam.
"""

import sys
from types import SimpleNamespace
import unittest
from unittest import mock

from core import osapi
from core.os_macos import MacOSBackend
from core.os_windows import WindowsOSBackend
from core.osapi import OSBackend

if sys.platform != 'win32':
    from core.os_linux import LinuxOSBackend
else:
    LinuxOSBackend = None

REQUIRED_METHODS = {
    'get_per_window_layout_enabled',
    'get_input_context',
    'start_hooks',
    'stop_hooks',
    'is_caps_lock_on',
    'is_password_field_active',
    'get_foreground_exe',
    'get_current_layout',
    'toggle_layout',
    'send_backspaces',
    'toggle_caps_lock',
    'release_shift',
    'send_vk_key',
    'send_string_as_keys',
    'native_key_to_vk',
}


class TestOSBackendInterface(unittest.TestCase):

    def test_every_adapter_implements_osbackend_protocol(self):
        adapters = [
            WindowsOSBackend(user32=mock.Mock(), kernel32=mock.Mock()),
            MacOSBackend(),
        ]
        if LinuxOSBackend is not None:
            adapters.insert(0, LinuxOSBackend(desktop=None))
        for adapter in adapters:
            with self.subTest(adapter=type(adapter).__name__):
                self.assertIsInstance(adapter, OSBackend)
                self.assertIsInstance(adapter.check_context_on_key, bool)
                for method in REQUIRED_METHODS:
                    self.assertTrue(callable(getattr(adapter, method, None)),
                                    f'{type(adapter).__name__} missing {method}')

    def test_create_os_backend_dispatches_by_platform(self):
        if LinuxOSBackend is not None:
            desktop = mock.Mock()
            with mock.patch.object(osapi.sys, 'platform', 'linux'):
                linux_backend = osapi.create_os_backend(desktop=desktop)
            self.assertIsInstance(linux_backend, LinuxOSBackend)
            self.assertIs(linux_backend.desktop, desktop)

        with mock.patch.object(osapi.sys, 'platform', 'darwin'):
            self.assertIsInstance(osapi.create_os_backend(), MacOSBackend)

        sentinel = object()
        with mock.patch.object(osapi.sys, 'platform', 'win32'), \
                mock.patch('core.os_windows.WindowsOSBackend', return_value=sentinel) as ctor:
            self.assertIs(osapi.create_os_backend(), sentinel)
        ctor.assert_called_once_with()

    def test_native_key_to_vk_dispatches_by_platform(self):
        if LinuxOSBackend is not None:
            linux_event = SimpleNamespace(nativeScanCode=lambda: 38)  # evdev 30 (KEY_A) + 8
            with mock.patch.object(osapi.sys, 'platform', 'linux'):
                self.assertEqual(osapi.native_key_to_vk(linux_event), 0x41)

        win_event = SimpleNamespace(nativeVirtualKey=lambda: 0x7B)
        with mock.patch.object(osapi.sys, 'platform', 'win32'):
            self.assertEqual(osapi.native_key_to_vk(win_event), 0x7B)


if __name__ == '__main__':
    unittest.main()
