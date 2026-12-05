"""
test_os_linux.py — key tables and the forward-or-block decision of the Linux input layer.
"""

import os
import sys
import unittest
from unittest import mock

from core import os_linux
from core.keymap import CHAR_TO_VK_EN, CHAR_TO_VK_HE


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


class TestRescan(unittest.TestCase):

    def test_opens_only_new_devices(self):
        old, new, mouse = '/dev/input/event1', '/dev/input/event2', '/dev/input/event3'
        with mock.patch.dict(os_linux._keyboards, {5: old}, clear=True), \
                mock.patch.dict(os_linux._pointers, {}, clear=True), \
                mock.patch.object(os_linux, '_devices', return_value=([old, new], [mouse])), \
                mock.patch.object(os_linux, '_open', side_effect=[8, 7]) as open_, \
                mock.patch.object(os_linux.fcntl, 'ioctl', return_value=bytes(96)) as ioctl:
            os_linux._rescan()
            self.assertEqual(os_linux._keyboards, {5: old, 7: new})
            self.assertEqual(os_linux._pointers, {8: mouse})
        self.assertEqual([c.args[0] for c in open_.call_args_list], [mouse, new])
        ioctl.assert_any_call(7, os_linux.EVIOCGRAB, 1)


class TestReadLoop(unittest.TestCase):

    def test_handler_error_is_logged_and_keyboards_released(self):
        kbd_r, kbd_w = os.pipe()
        uinput_r, uinput_w = os.pipe()
        self.addCleanup(lambda: [os.close(fd) for fd in (kbd_r, kbd_w, uinput_r, uinput_w)])

        def boom(code, value):
            os_linux._running = False  # handle this one event, then leave the loop
            raise RuntimeError('boom')

        os.write(kbd_w, os_linux._EV.pack(0, 0, os_linux.EV_KEY, 30, 1))
        with mock.patch.dict(os_linux._keyboards, {kbd_r: '/dev/input/fake'}, clear=True), \
                mock.patch.dict(os_linux._pointers, {}, clear=True), \
                mock.patch.object(os_linux, '_uinput', uinput_r), \
                mock.patch.object(os_linux, '_inotify', None), \
                mock.patch.object(os_linux, '_running', True), \
                mock.patch.object(os_linux, '_on_keyboard_event', boom), \
                mock.patch.object(os_linux.fcntl, 'ioctl') as ioctl, \
                self.assertLogs('switchlang.os', 'ERROR'):
            os_linux._read_loop()
        ioctl.assert_called_once_with(kbd_r, os_linux.EVIOCGRAB, 0)


class TestKeyboardEvent(unittest.TestCase):

    def setUp(self):
        self.emitted = []
        patcher = mock.patch.object(os_linux, '_emit', lambda *keys: self.emitted.extend(keys))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _press(self, on_key):
        with mock.patch.object(os_linux, '_on_key', on_key):
            os_linux._on_keyboard_event(30, 1)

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


class TestCapsLockLed(unittest.TestCase):

    def setUp(self):
        patcher = mock.patch.object(os_linux, '_caps_lock', False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_led_events_drive_caps_lock_state(self):
        os_linux._on_led_event(1, 1)  # LED_CAPSL on
        self.assertTrue(os_linux.is_caps_lock_on())
        os_linux._on_led_event(1, 0)  # LED_CAPSL off
        self.assertFalse(os_linux.is_caps_lock_on())

    def test_led_event_mirrored_to_each_grabbed_keyboard(self):
        with mock.patch.dict(os_linux._keyboards, {999: '/dev/input/fake'}), \
                mock.patch.object(os_linux.os, 'write') as write:
            os_linux._on_led_event(1, 1)
        write.assert_called_once_with(999, os_linux._EV.pack(0, 0, os_linux.EV_LED, 1, 1) + os_linux._SYN)


if __name__ == '__main__':
    unittest.main()
