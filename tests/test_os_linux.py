"""
test_os_linux.py — key tables and the forward-or-block decision of LinuxOSBackend.
"""

import ctypes
import errno
import os
import select
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from core import os_linux
from core.keymap import CHAR_TO_VK_EN, CHAR_TO_VK_HE
from core.os_linux import LinuxOSBackend


class TestHostEnv(unittest.TestCase):

    def test_restores_original_library_path(self):
        with mock.patch.dict(os.environ, {'LD_LIBRARY_PATH': '/tmp/_MEI1', 'LD_LIBRARY_PATH_ORIG': '/usr/lib'}):
            env = os_linux.host_env()
        self.assertEqual(env['LD_LIBRARY_PATH'], '/usr/lib')
        self.assertNotIn('LD_LIBRARY_PATH_ORIG', env)

    def test_frozen_without_original_drops_library_path(self):
        with mock.patch.dict(os.environ, {'LD_LIBRARY_PATH': '/tmp/_MEI1'}), \
                mock.patch.object(sys, 'frozen', True, create=True):
            os.environ.pop('LD_LIBRARY_PATH_ORIG', None)
            env = os_linux.host_env()
        self.assertNotIn('LD_LIBRARY_PATH', env)


class TestKeyTables(unittest.TestCase):

    def test_every_mapped_char_is_typeable(self):
        for layout, table in (('en', CHAR_TO_VK_EN), ('he', CHAR_TO_VK_HE)):
            for ch in table:
                self.assertEqual(len(list(os_linux._key_events(ch, layout))), 1, (layout, ch))

    def test_shifted_char(self):
        self.assertEqual(list(os_linux._key_events('A', 'en')), [(30, True)])

    def test_char_missing_from_layout_uses_same_physical_key(self):
        self.assertEqual(list(os_linux._key_events('ש', 'en')), [(30, False)])

    def test_vk_map_round_trips(self):
        for vk in os_linux._EVDEV_TO_VK.values():
            self.assertEqual(os_linux._EVDEV_TO_VK[os_linux._VK_TO_EVDEV[vk]], vk)

    def test_keypad_enter_maps_to_return_but_main_enter_wins_reverse(self):
        self.assertEqual(os_linux._EVDEV_TO_VK[96], 0x0D)
        self.assertEqual(os_linux._VK_TO_EVDEV[0x0D], 28)

    def test_sysfs_bitmap_word_order(self):
        bits = os_linux._bitmap('1 0 40000000')  # most significant 64-bit word first
        self.assertTrue(bits >> 30 & 1)
        self.assertTrue(bits >> 128 & 1)

    def test_right_super_maps_to_vk_rwin(self):
        self.assertEqual(os_linux._EVDEV_TO_VK[126], 0x5C)


class TestDeviceKind(unittest.TestCase):
    KEYS = 1 << os_linux.KEY_A | 1 << os_linux.KEY_SPACE

    def test_plain_keyboard(self):
        self.assertEqual(os_linux._kind(self.KEYS, 0, 0), 'keyboard')

    def test_keyboard_with_rel_x_is_combo(self):
        self.assertEqual(os_linux._kind(self.KEYS, 1, 0), 'combo')

    def test_keyboard_with_abs_x_is_combo(self):
        self.assertEqual(os_linux._kind(self.KEYS, 0, 1), 'combo')

    def test_mouse_and_touchscreen_are_pointers(self):
        self.assertEqual(os_linux._kind(1 << os_linux.BTN_LEFT, 1, 0), 'pointer')
        self.assertEqual(os_linux._kind(1 << os_linux.BTN_TOUCH, 0, 1), 'pointer')

    def test_axes_without_buttons_are_ignored(self):  # e.g. an accelerometer
        self.assertIsNone(os_linux._kind(0, 0, 1))


class TestDevices(unittest.TestCase):
    KBD_CAPS = f'{TestDeviceKind.KEYS:x}'.encode()
    MOUSE_CAPS = b'70000 0 0 0 0'  # BTN_LEFT/RIGHT/MIDDLE in 64-bit word 4

    def _run_devices(self, env_name=None):
        sys_nodes = {
            '/sys/class/input/event0': (b'AT Translated Set 2 keyboard', self.KBD_CAPS, b'0', b'0'),
            '/sys/class/input/event1': (b'keyd virtual keyboard', self.KBD_CAPS, b'0', b'0'),
            '/sys/class/input/event2': (b'Logitech Mouse', self.MOUSE_CAPS, b'0', b'0'),
        }

        def fake_sysfs(path):
            node, _, suffix = path.partition('/device/')
            name, key, rel, abs_ = sys_nodes[node]
            return {'name': name, 'capabilities/key': key, 'capabilities/rel': rel, 'capabilities/abs': abs_}[suffix]

        env = {'SWITCHLANG_LINUX_KEYBOARD_NAME': env_name} if env_name is not None else {}
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.object(os_linux.glob, 'glob', return_value=sorted(sys_nodes)), \
                mock.patch.object(os_linux, '_sysfs', side_effect=fake_sysfs):
            if env_name is None:
                os.environ.pop('SWITCHLANG_LINUX_KEYBOARD_NAME', None)
            return os_linux._devices()

    def test_filters_keyboards_by_env_name(self):
        self.assertEqual(
            self._run_devices('keyd virtual keyboard'),
            (['/dev/input/event1'], ['/dev/input/event2']),
        )

    def test_unset_or_blank_env_returns_all_keyboards(self):
        expected = (['/dev/input/event0', '/dev/input/event1'], ['/dev/input/event2'])
        for value in (None, '', '   '):
            with self.subTest(value=value):
                self.assertEqual(self._run_devices(value), expected)

    def test_non_matching_env_name_returns_no_keyboards(self):
        self.assertEqual(
            self._run_devices('nonexistent keyboard'),
            ([], ['/dev/input/event2']),
        )


class TestCreateUinput(unittest.TestCase):

    def test_skips_vanished_sysfs_device_during_remapper_check(self):
        with mock.patch.object(os_linux.os, 'open', return_value=999), \
                mock.patch.object(os_linux.os, 'write'), \
                mock.patch.object(os_linux.os, 'close') as close_, \
                mock.patch.object(os_linux.fcntl, 'ioctl'), \
                mock.patch.object(os_linux.time, 'sleep'), \
                mock.patch.object(os_linux.glob, 'glob', return_value=['/sys/class/input/event99']), \
                mock.patch.object(os_linux, '_sysfs', side_effect=FileNotFoundError(2, 'No such file')):
            fd = os_linux._create_uinput()
        self.assertEqual(fd, 999)
        close_.assert_not_called()

    def test_ebusy_remapper_guard_raises_and_closes_both_fds(self):
        def fake_ioctl(fd, cmd, arg=0):
            if fd == 888 and cmd == os_linux.EVIOCGRAB and arg == 1:
                raise OSError(errno.EBUSY, 'Device or resource busy')

        with mock.patch.object(os_linux.os, 'open', side_effect=[999, 888]), \
                mock.patch.object(os_linux.os, 'write'), \
                mock.patch.object(os_linux.os, 'close') as close_, \
                mock.patch.object(os_linux.fcntl, 'ioctl', side_effect=fake_ioctl), \
                mock.patch.object(os_linux.time, 'sleep'), \
                mock.patch.object(os_linux.glob, 'glob', return_value=['/sys/class/input/event99']), \
                mock.patch.object(os_linux, '_sysfs', return_value=os_linux.UINPUT_NAME):
            with self.assertRaisesRegex(RuntimeError, '5357:4c47'):
                os_linux._create_uinput()
        self.assertEqual([c.args[0] for c in close_.call_args_list], [888, 999])


class TestStartHooksGuards(unittest.TestCase):

    def test_rejects_reentry_while_running(self):
        backend = LinuxOSBackend(desktop=mock.Mock())
        backend._running = True
        with self.assertRaisesRegex(RuntimeError, 'already active'):
            backend.start_hooks(mock.Mock(), mock.Mock())

    def test_rejects_missing_desktop(self):
        backend = LinuxOSBackend(desktop=None)
        with self.assertRaisesRegex(RuntimeError, 'Hyprland, GNOME or X11'):
            backend.start_hooks(mock.Mock(), mock.Mock())

    def test_propagates_desktop_prepare_failure_without_creating_uinput(self):
        desktop = mock.Mock()
        desktop.prepare.side_effect = RuntimeError('unsupported layout')
        backend = LinuxOSBackend(desktop=desktop)
        with mock.patch.object(os_linux, '_create_uinput') as create_uinput:
            with self.assertRaisesRegex(RuntimeError, 'unsupported layout'):
                backend.start_hooks(mock.Mock(), mock.Mock())
        create_uinput.assert_not_called()
        self.assertFalse(backend._running)

    def test_all_keyboards_busy_raises_and_cleans_up(self):
        desktop = mock.Mock()
        backend = LinuxOSBackend(desktop=desktop)
        with mock.patch.object(os_linux, '_create_uinput', return_value=999), \
                mock.patch.object(os_linux, '_read_caps_lock_sysfs', return_value=False), \
                mock.patch.object(backend, '_rescan', return_value=1), \
                mock.patch.object(backend, 'stop_hooks') as stop:
            with self.assertRaisesRegex(RuntimeError, 'already grabbed'):
                backend.start_hooks(mock.Mock(), mock.Mock())
        stop.assert_called_once_with()

    def test_no_keyboards_raises_permission_error_with_help(self):
        desktop = mock.Mock()
        backend = LinuxOSBackend(desktop=desktop)
        with mock.patch.object(os_linux, '_create_uinput', return_value=999), \
                mock.patch.object(os_linux, '_read_caps_lock_sysfs', return_value=False), \
                mock.patch.object(backend, '_rescan', return_value=0), \
                mock.patch.object(backend, 'stop_hooks') as stop:
            with self.assertRaises(PermissionError) as cm:
                backend.start_hooks(mock.Mock(), mock.Mock())
        self.assertEqual(str(cm.exception), os_linux._PERMISSION_HELP)
        stop.assert_called_once_with()

    def test_wraps_uinput_permission_error_with_help(self):
        desktop = mock.Mock()
        backend = LinuxOSBackend(desktop=desktop)
        raw_err = PermissionError(errno.EACCES, 'denied')
        with mock.patch.object(os_linux, '_create_uinput', side_effect=raw_err), \
                mock.patch.object(backend, 'stop_hooks') as stop:
            with self.assertRaises(PermissionError) as cm:
                backend.start_hooks(mock.Mock(), mock.Mock())
        self.assertEqual(str(cm.exception), os_linux._PERMISSION_HELP)
        self.assertIs(cm.exception.__cause__, raw_err)
        stop.assert_called_once_with()


class TestRescan(unittest.TestCase):

    def test_opens_only_new_devices(self):
        old, new, mouse = '/dev/input/event1', '/dev/input/event2', '/dev/input/event3'
        backend = LinuxOSBackend(desktop=None)
        backend._keyboards[5] = old
        with mock.patch.object(os_linux, '_devices', return_value=([old, new], [mouse])), \
                mock.patch.object(os_linux, '_open', side_effect=[8, 7]) as open_, \
                mock.patch.object(os_linux.fcntl, 'ioctl', return_value=bytes(96)) as ioctl:
            backend._rescan()
        self.assertEqual(backend._keyboards, {5: old, 7: new})
        self.assertEqual(backend._pointers, {8: mouse})
        self.assertEqual([c.args[0] for c in open_.call_args_list], [mouse, new])
        ioctl.assert_any_call(7, os_linux.EVIOCGRAB, 1)

    def test_startup_unreadable_pointer_warns_immediately_once(self):
        mouse = '/dev/input/event4'
        perm_err = PermissionError(errno.EACCES, 'Permission denied', mouse)
        backend = LinuxOSBackend(desktop=None)
        with mock.patch.object(os_linux, '_devices', return_value=([], [mouse])), \
                mock.patch.object(os_linux.os, 'open', side_effect=perm_err):
            with self.assertLogs('switchlang.os', 'WARNING') as cm:
                backend._rescan()
            self.assertEqual(len(cm.output), 1)
            self.assertIn(f'Skipping {mouse}', cm.output[0])

            # Repeated rescans while the same pointer stays unreadable must not spam warnings.
            with self.assertNoLogs('switchlang.os', 'WARNING'):
                backend._rescan()

            # Once unplugged and seen again later, a fresh failure warns once again.
            with mock.patch.object(os_linux, '_devices', return_value=([], [])):
                backend._rescan()
            with self.assertLogs('switchlang.os', 'WARNING') as cm2:
                backend._rescan()
            self.assertEqual(len(cm2.output), 1)


class TestReadLoop(unittest.TestCase):

    def _run_hotplug_loop(self, events_fn, grace=0.05, expect_warning=False):
        with tempfile.TemporaryDirectory(prefix='switchlang_hotplug_') as tmp:
            dev_input = Path(tmp)
            libc = ctypes.CDLL(None, use_errno=True)
            inotify_fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
            self.assertGreaterEqual(inotify_fd, 0)
            wd = libc.inotify_add_watch(
                inotify_fd,
                os.fsencode(dev_input),
                os_linux.IN_CREATE | os_linux.IN_ATTRIB,
            )
            self.assertGreaterEqual(wd, 0)
            uinput_r, uinput_w = os.pipe()
            present_pointers = []
            opened_paths = []
            backend = LinuxOSBackend(desktop=None, hotplug_retry_grace=grace)
            backend._uinput = uinput_r
            backend._inotify = inotify_fd
            backend._running = True

            reader_ready = threading.Event()
            rescan_lock = threading.Lock()
            rescan_done = threading.Condition(rescan_lock)
            rescan_count = [0]
            real_select = select.select
            real_rescan = backend._rescan

            def observed_select(*args, **kwargs):
                reader_ready.set()
                return real_select(*args, **kwargs)

            def observed_rescan(*args, **kwargs):
                result = real_rescan(*args, **kwargs)
                with rescan_done:
                    rescan_count[0] += 1
                    rescan_done.notify_all()
                return result

            def wait_for_rescan(after_count, timeout=2.0):
                deadline = time.monotonic() + timeout
                with rescan_done:
                    while rescan_count[0] <= after_count:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError('Timed out waiting for _rescan')
                        rescan_done.wait(remaining)
                    return rescan_count[0]

            def current_rescan_count():
                with rescan_done:
                    return rescan_count[0]

            log_ctx = (
                self.assertLogs('switchlang.os', 'WARNING')
                if expect_warning
                else self.assertNoLogs('switchlang.os', 'WARNING')
            )
            reader = threading.Thread(target=backend._read_loop, daemon=True)
            try:
                with log_ctx as log_cm, \
                        mock.patch.object(os_linux, '_devices', side_effect=lambda: ([], list(present_pointers))), \
                        mock.patch.object(os_linux.select, 'select', side_effect=observed_select), \
                        mock.patch.object(backend, '_rescan', side_effect=observed_rescan):
                    reader.start()
                    self.assertTrue(reader_ready.wait(timeout=2.0))
                    events_fn(dev_input, present_pointers, wait_for_rescan, current_rescan_count, backend)
                    opened_paths = list(backend._pointers.values())
            finally:
                backend._running = False
                backend._stop_event.set()
                if reader.is_alive():
                    reader.join(timeout=2.0)
                for fd in list(backend._pointers):
                    os.close(fd)
                backend._pointers.clear()
                os.close(inotify_fd)
                os.close(uinput_r)
                os.close(uinput_w)
        warnings = [r.getMessage() for r in log_cm.records] if expect_warning else []
        return opened_paths, warnings

    def test_hotplug_pointer_waits_for_permissions_without_warning(self):
        created = []

        def events(dev_input, present_pointers, wait_for_rescan, count, _backend):
            event4 = dev_input / 'event4'
            created.append(str(event4))
            present_pointers.append(str(event4))
            before = count()
            os.close(os.open(event4, os.O_CREAT | os.O_WRONLY, 0o000))
            before = wait_for_rescan(before)
            (dev_input / 'mouse0').touch()
            before = wait_for_rescan(before)
            os.chmod(event4, 0o400)
            wait_for_rescan(before)

        opened, warnings = self._run_hotplug_loop(events, grace=2.0, expect_warning=False)
        self.assertEqual(opened, created)
        self.assertEqual(warnings, [])

    def test_hotplug_permanently_unreadable_pointer_warns_once_after_grace(self):
        def events(dev_input, present_pointers, wait_for_rescan, count, backend):
            event4 = dev_input / 'event4'
            present_pointers.append(str(event4))
            before = count()
            os.close(os.open(event4, os.O_CREAT | os.O_WRONLY, 0o000))
            before = wait_for_rescan(before)
            deadline = time.monotonic() + 2.0
            while str(event4) not in backend._warned_pointers:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Timed out waiting for pointer warning')
                before = wait_for_rescan(before, timeout=remaining)
            # Trigger another unrelated inotify event after the warning has fired.
            (dev_input / 'mouse0').touch()
            wait_for_rescan(before)

        opened, warnings = self._run_hotplug_loop(events, grace=0.05, expect_warning=True)
        self.assertEqual(opened, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn('Permission denied', warnings[0])

    def test_unplugged_device_is_removed_and_closed(self):
        for attr, path in (('_keyboards', '/dev/input/event1'), ('_pointers', '/dev/input/event2')):
            with self.subTest(attr=attr):
                dev_r, dev_w = os.pipe()
                uinput_r, uinput_w = os.pipe()
                os.write(dev_w, b'x')
                closed = []
                real_read = os.read
                real_close = os.close

                backend = LinuxOSBackend(desktop=None)
                getattr(backend, attr)[dev_r] = path
                backend._uinput = uinput_r
                backend._running = True

                def fake_read(fd, size):
                    if fd == dev_r:
                        backend._running = False
                        raise OSError(errno.ENODEV, 'No such device')
                    return real_read(fd, size)

                def fake_close(fd):
                    closed.append(fd)
                    real_close(fd)

                try:
                    with mock.patch.object(os_linux.os, 'read', side_effect=fake_read), \
                            mock.patch.object(os_linux.os, 'close', side_effect=fake_close), \
                            mock.patch.object(os_linux.fcntl, 'ioctl'):
                        backend._read_loop()
                    self.assertEqual(getattr(backend, attr), {})
                    self.assertIn(dev_r, closed)
                finally:
                    for fd in (dev_r, dev_w, uinput_r, uinput_w):
                        if fd not in closed:
                            real_close(fd)

    def test_pointer_click_filtering_ignores_middle_click_and_release(self):
        cases = [
            (0x110, 1, 1),  # BTN_LEFT down
            (0x110, 0, 0),  # BTN_LEFT up
            (0x111, 1, 1),  # BTN_RIGHT down
            (0x112, 1, 0),  # BTN_MIDDLE down (ignored)
            (0x113, 1, 1),  # BTN_SIDE down
            (0x114, 1, 1),  # BTN_EXTRA down
            (0x14A, 1, 1),  # BTN_TOUCH down
        ]
        for code, val, expected_clicks in cases:
            with self.subTest(code=hex(code), val=val):
                mouse_r, mouse_w = os.pipe()
                uinput_r, uinput_w = os.pipe()
                try:
                    clicks = []
                    backend = LinuxOSBackend(desktop=None)
                    backend._pointers[mouse_r] = '/dev/input/mouse0'
                    backend._uinput = uinput_r
                    backend._running = True
                    backend._on_click = lambda: clicks.append('click')
                    os.write(mouse_w, os_linux._EV.pack(0, 0, os_linux.EV_KEY, code, val))

                    calls = [0]

                    def fake_select(fds, w, x, timeout):
                        calls[0] += 1
                        if calls[0] == 1:
                            return [mouse_r], [], []
                        backend._running = False
                        return [], [], []

                    with mock.patch.object(os_linux.select, 'select', side_effect=fake_select):
                        backend._read_loop()
                    self.assertEqual(len(clicks), expected_clicks)
                finally:
                    for fd in (mouse_r, mouse_w, uinput_r, uinput_w):
                        os.close(fd)

    def test_handler_error_is_logged_and_keyboards_released(self):
        kbd_r, kbd_w = os.pipe()
        uinput_r, uinput_w = os.pipe()
        self.addCleanup(lambda: [os.close(fd) for fd in (kbd_r, kbd_w, uinput_r, uinput_w)])

        backend = LinuxOSBackend(desktop=None)
        backend._keyboards[kbd_r] = '/dev/input/fake'
        backend._uinput = uinput_r
        backend._running = True

        def boom(code, value):
            backend._running = False  # handle this one event, then leave the loop
            raise RuntimeError('boom')

        os.write(kbd_w, os_linux._EV.pack(0, 0, os_linux.EV_KEY, 30, 1))
        with mock.patch.object(backend, '_on_keyboard_event', boom), \
                mock.patch.object(os_linux.fcntl, 'ioctl') as ioctl, \
                self.assertLogs('switchlang.os', 'ERROR'):
            backend._read_loop()
        ioctl.assert_called_once_with(kbd_r, os_linux.EVIOCGRAB, 0)

    def test_blocking_io_error_does_not_drop_live_keyboard(self):
        kbd_r, kbd_w = os.pipe()
        uinput_r, uinput_w = os.pipe()
        os.write(kbd_w, b'x')
        closed = []
        real_read = os.read
        real_close = os.close

        backend = LinuxOSBackend(desktop=None)
        backend._keyboards[kbd_r] = '/dev/input/event0'
        backend._uinput = uinput_r
        backend._running = True

        def fake_read(fd, size):
            if fd == kbd_r:
                backend._running = False
                raise BlockingIOError(errno.EAGAIN, 'EAGAIN')
            return real_read(fd, size)

        def fake_close(fd):
            closed.append(fd)
            real_close(fd)

        self.addCleanup(lambda: [real_close(fd) for fd in (kbd_r, kbd_w, uinput_r, uinput_w) if fd not in closed])
        with mock.patch.object(os_linux.os, 'read', side_effect=fake_read), \
                mock.patch.object(os_linux.os, 'close', side_effect=fake_close), \
                mock.patch.object(os_linux.fcntl, 'ioctl'):
            backend._read_loop()
            self.assertEqual(dict(backend._keyboards), {kbd_r: '/dev/input/event0'})
        self.assertNotIn(kbd_r, closed)


class TestKeyboardEvent(unittest.TestCase):

    def setUp(self):
        self.emitted = []
        self.backend = LinuxOSBackend(desktop=None)
        self.backend._emit = lambda *keys: self.emitted.extend(keys)

    def _press(self, on_key):
        self.backend._on_key = on_key
        self.backend._on_keyboard_event(30, 1)

    def test_passed_key_is_forwarded(self):
        self._press(lambda vk, down: False)
        self.assertEqual(self.emitted, [(30, 1)])

    def test_blocked_key_is_dropped(self):
        self._press(lambda vk, down: True)
        self.assertEqual(self.emitted, [])

    def test_callback_error_fails_open(self):
        def boom(vk, down):
            raise RuntimeError('boom')
        self._press(boom)
        self.assertEqual(self.emitted, [(30, 1)])


class TestKeyInjection(unittest.TestCase):

    def setUp(self):
        self.batches = []
        self.backend = LinuxOSBackend(desktop=None)
        self.backend._running = True

        def fake_emit(*keys):
            self.batches.append(list(keys))
            return True

        self.backend._emit = fake_emit

    def test_send_backspaces(self):
        with mock.patch.object(os_linux.time, 'sleep'):
            self.backend.send_backspaces(2)
        self.assertEqual(self.batches, [
            [(os_linux.KEY_BACKSPACE, 1), (os_linux.KEY_BACKSPACE, 0)],
            [(os_linux.KEY_BACKSPACE, 1), (os_linux.KEY_BACKSPACE, 0)],
        ])

    def test_send_string_as_keys(self):
        with mock.patch.object(os_linux.time, 'sleep'):
            self.backend.send_string_as_keys('aA', 'en')
        self.assertEqual(self.batches, [
            [(os_linux.KEY_A, 1), (os_linux.KEY_A, 0)],
            [(os_linux.KEY_LEFTSHIFT, 1), (os_linux.KEY_A, 1), (os_linux.KEY_A, 0), (os_linux.KEY_LEFTSHIFT, 0)],
        ])

    def test_send_vk_key_and_unmapped_vk(self):
        with mock.patch.object(os_linux.time, 'sleep'):
            self.backend.send_vk_key(0x41, shift=True)
            with self.assertLogs('switchlang.os', 'WARNING'):
                self.backend.send_vk_key(0xFFFF)
        self.assertEqual(self.batches, [
            [(os_linux.KEY_LEFTSHIFT, 1), (os_linux.KEY_A, 1), (os_linux.KEY_A, 0), (os_linux.KEY_LEFTSHIFT, 0)],
        ])

    def test_toggle_caps_lock(self):
        with mock.patch.object(os_linux.time, 'sleep'):
            self.backend.toggle_caps_lock()
        self.assertEqual(self.batches, [
            [(os_linux.KEY_CAPSLOCK, 1), (os_linux.KEY_CAPSLOCK, 0)],
        ])


class TestCapsLockLed(unittest.TestCase):

    def test_led_events_drive_caps_lock_state(self):
        backend = LinuxOSBackend(desktop=None)
        backend._on_led_event(1, 1)  # LED_CAPSL on
        self.assertTrue(backend.is_caps_lock_on())
        backend._on_led_event(1, 0)  # LED_CAPSL off
        self.assertFalse(backend.is_caps_lock_on())

    def test_led_event_mirrored_to_each_grabbed_keyboard(self):
        backend = LinuxOSBackend(desktop=None)
        backend._keyboards[999] = '/dev/input/fake'
        with mock.patch.object(os_linux.os, 'write') as write:
            backend._on_led_event(1, 1)
        write.assert_called_once_with(999, os_linux._EV.pack(0, 0, os_linux.EV_LED, 1, 1) + os_linux._SYN)

    def test_read_caps_lock_sysfs_ignores_vanished_led(self):
        real_open = open

        def fake_open(path, *args, **kwargs):
            if path == '/sys/class/leds/input0::capslock/brightness':
                raise FileNotFoundError(2, 'No such file')
            if path == '/sys/class/leds/input1::capslock/brightness':
                return mock.mock_open(read_data='1\n')()
            return real_open(path, *args, **kwargs)

        paths = [
            '/sys/class/leds/input0::capslock/brightness',
            '/sys/class/leds/input1::capslock/brightness',
        ]
        with mock.patch.object(os_linux.glob, 'glob', return_value=paths), \
                mock.patch('builtins.open', side_effect=fake_open):
            self.assertTrue(os_linux._read_caps_lock_sysfs())


class TestDesktopDelegation(unittest.TestCase):

    def test_toggle_layout_passes_emit_only_for_gnome(self):
        gnome = mock.Mock()
        gnome.__name__ = 'core.desktop_gnome'
        backend = LinuxOSBackend(desktop=gnome)
        backend.toggle_layout('he')
        gnome.set_layout.assert_called_once_with('he', emit=backend._emit)

        hypr = mock.Mock()
        hypr.__name__ = 'core.desktop_hyprland'
        backend_hypr = LinuxOSBackend(desktop=hypr)
        backend_hypr.toggle_layout('en')
        hypr.set_layout.assert_called_once_with('en')

    def test_check_context_on_key_depends_on_desktop(self):
        gnome = mock.Mock()
        gnome.__name__ = 'core.desktop_gnome'
        hypr = mock.Mock()
        hypr.__name__ = 'core.desktop_hyprland'
        self.assertFalse(LinuxOSBackend(desktop=None).check_context_on_key)
        self.assertFalse(LinuxOSBackend(desktop=gnome).check_context_on_key)
        self.assertTrue(LinuxOSBackend(desktop=hypr).check_context_on_key)

    def test_get_foreground_exe_handles_service_desktop_and_truncated_ipc(self):
        service_desktop = mock.Mock()
        service_desktop.foreground_exe.return_value = 'kitty'
        self.assertEqual(LinuxOSBackend(desktop=service_desktop).get_foreground_exe(), 'kitty')

        broken_desktop = mock.Mock(spec=['active_window'])
        broken_desktop.active_window.side_effect = ValueError('truncated json')
        self.assertEqual(LinuxOSBackend(desktop=broken_desktop).get_foreground_exe(), '')


    def test_release_shift_emits_left_and_right_shift_up(self):
        backend = LinuxOSBackend(desktop=None)
        emitted = []
        backend._emit = lambda *keys: emitted.extend(keys) or True

        backend.release_shift()

        self.assertEqual(emitted, [(42, 0), (54, 0)])


if __name__ == '__main__':
    unittest.main()
