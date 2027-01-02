"""
os_linux.py — Linux OSBackend adapter (Hyprland, GNOME, X11, and ServiceDesktop).

Reads keyboards straight from the kernel (evdev, /dev/input) and grabs them, so
no key reaches the desktop until HookManager has seen it. Allowed keys and all
corrections are re-emitted through ONE virtual keyboard (uinput): a single
output device means injected text can never overtake the keys before it.
Layout switching and the focused window differ per desktop and live in the
desktop_*.py modules.
"""

import ctypes
import errno
import fcntl
import glob
import logging
import os
import select
import struct
import sys
import threading
import time

from core.keymap import CHAR_TO_VK_EN, CHAR_TO_VK_HE
from core.osapi import InputContext, read_context

logger = logging.getLogger('switchlang.os')

# linux/input.h, linux/uinput.h (64-bit)
EV_SYN, EV_KEY, EV_LED = 0, 1, 0x11
_EV = struct.Struct('llHHi')  # struct input_event
_SYN = _EV.pack(0, 0, EV_SYN, 0, 0)
EVIOCGRAB = 0x40044590
EVIOCGKEY = 0x80604518  # 96-byte bitmap of keys currently down
UI_SET_EVBIT, UI_SET_KEYBIT, UI_SET_LEDBIT = 0x40045564, 0x40045565, 0x40045569
UI_DEV_CREATE, UI_DEV_DESTROY = 0x5501, 0x5502
LED_NUML, LED_CAPSL, LED_SCROLLL = 0, 1, 2
KEY_BACKSPACE, KEY_LEFTSHIFT, KEY_RIGHTSHIFT, KEY_A, KEY_SPACE, KEY_CAPSLOCK = 14, 42, 54, 30, 57, 58
BTN_LEFT, BTN_TOUCH = 0x110, 0x14A
# left, right, side, extra, touch; middle excluded as on Windows
_CLICK_BUTTONS = {0x110, 0x111, 0x113, 0x114, 0x14A}

# The fixed id lets remappers that grab every keyboard exclude ours
# (keyd: ids = * -5357:4c47), or injected keys would loop back to us.
UINPUT_NAME = b'SwitchLang virtual keyboard'
UINPUT_VENDOR, UINPUT_PRODUCT = 0x5357, 0x4C47

# Pause after each injected key. Raise it if corrected text drops characters
# (the desktop's per-device event buffer is small).
_KEY_DELAY = 0.001
_HOTPLUG_RETRY_GRACE = 2.0  # seconds to let udev finish permissions on hotplugged pointers

IN_ATTRIB, IN_CREATE = 0x4, 0x100  # sys/inotify.h

# evdev key code -> Windows VK code, so hooks.py keeps one set of constants.
_EVDEV_TO_VK = dict(zip(
    [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 30, 31, 32, 33, 34, 35, 36, 37, 38,
     44, 45, 46, 47, 48, 49, 50],
    map(ord, 'QWERTYUIOPASDFGHJKLZXCVBNM')))
_EVDEV_TO_VK.update({code: 0x30 + d for d, code in enumerate([11, 2, 3, 4, 5, 6, 7, 8, 9, 10])})
_EVDEV_TO_VK.update({code: 0x70 + i for i, code in enumerate([59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 87, 88])})
_EVDEV_TO_VK.update({
    39: 0xBA, 13: 0xBB, 51: 0xBC, 12: 0xBD, 52: 0xBE, 53: 0xBF,        # ; = , - . /
    41: 0xC0, 26: 0xDB, 43: 0xDC, 27: 0xDD, 40: 0xDE,                  # ` [ \ ] '
    14: 0x08, 15: 0x09, 28: 0x0D, 57: 0x20, 58: 0x14, 1: 0x1B,         # Bksp Tab Enter Space Caps Esc
    119: 0x13, 70: 0x91, 104: 0x21, 109: 0x22, 107: 0x23, 102: 0x24,   # Pause ScrLk PgUp PgDn End Home
    105: 0x25, 103: 0x26, 106: 0x27, 108: 0x28, 110: 0x2D, 111: 0x2E,  # Left Up Right Down Ins Del
    42: 0xA0, 54: 0xA1, 29: 0xA2, 97: 0xA3, 56: 0xA4, 100: 0xA5, 125: 0x5B, 126: 0x5C,  # Shift Ctrl Alt Super
})
_EVDEV_TO_VK.update({
    82: 0x60, 79: 0x61, 80: 0x62, 81: 0x63, 75: 0x64, 76: 0x65, 77: 0x66, 71: 0x67, 72: 0x68, 73: 0x69,  # KP0-KP9
    55: 0x6A, 78: 0x6B, 74: 0x6D, 83: 0x6E, 98: 0x6F,                  # KP* + - . /
    96: 0x0D,                                                          # KP Enter = VK_RETURN
})
# KP Enter (96) shares VK_RETURN with main Enter (28); skip it so main Enter wins the reverse map.
_VK_TO_EVDEV = {vk: code for code, vk in _EVDEV_TO_VK.items() if code != 96} | {0x10: 42, 0x11: 29, 0x12: 56}

_PERMISSION_HELP = ('SwitchLang needs access to the keyboard (/dev/input) and to /dev/uinput. '
                    'Run install.sh again, or see README "Linux", then log out and back in.')
_AUTO_DESKTOP = object()


# ----- Pure / stateless helpers ----------------------------------------------

def _detect_desktop():
    if os.environ.get('HYPRLAND_INSTANCE_SIGNATURE'):
        from core import desktop_hyprland
        return desktop_hyprland
    if 'GNOME' in os.environ.get('XDG_CURRENT_DESKTOP', ''):  # also Ubuntu's "ubuntu:GNOME"
        from core import desktop_gnome
        return desktop_gnome
    if os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        from core import desktop_x11
        return desktop_x11
    return None


def host_env():
    """Environment for running system tools. A PyInstaller one-file build points
    LD_LIBRARY_PATH at its bundled libraries (keeping the original in
    LD_LIBRARY_PATH_ORIG); child processes must get the system's back."""
    env = dict(os.environ)
    if 'LD_LIBRARY_PATH_ORIG' in env:
        env['LD_LIBRARY_PATH'] = env.pop('LD_LIBRARY_PATH_ORIG')
    elif getattr(sys, 'frozen', False):
        env.pop('LD_LIBRARY_PATH', None)
    return env


def _bitmap(text):
    """Parse a sysfs capability bitmap (64-bit hex words, most significant first)."""
    return int(''.join(word.zfill(16) for word in text.split()), 16)


def _sysfs(path):
    with open(path, 'rb') as f:
        return f.read().strip()


def _kind(keys, rel, abs_):
    """'keyboard', 'combo' (keyboard that also moves a pointer), 'pointer' or None,
    from the key/rel/abs sysfs capability bitmaps."""
    if keys >> KEY_A & 1 and keys >> KEY_SPACE & 1:
        return 'combo' if rel & 1 or abs_ & 1 else 'keyboard'  # REL_X / ABS_X
    if keys >> BTN_LEFT & 1 or keys >> BTN_TOUCH & 1:  # mouse, touchpad, touchscreen
        return 'pointer'
    return None


def _devices():
    """(keyboards, pointers) as /dev/input paths, excluding our own virtual keyboard."""
    keyboards, pointers = [], []
    keyboard_name = os.getenv('SWITCHLANG_LINUX_KEYBOARD_NAME', '').strip().encode()
    for sys_dir in sorted(glob.glob('/sys/class/input/event*')):
        caps = f'{sys_dir}/device/capabilities'
        try:
            name = _sysfs(f'{sys_dir}/device/name')
            if name == UINPUT_NAME:
                continue
            kind = _kind(*(_bitmap(_sysfs(f'{caps}/{c}').decode()) for c in ('key', 'rel', 'abs')))
        except OSError:  # unplugged while we looked
            continue
        path = f'/dev/input/{os.path.basename(sys_dir)}'
        if kind == 'keyboard':
            if not keyboard_name or name == keyboard_name:
                keyboards.append(path)
        elif kind:
            pointers.append(path)
            if kind == 'combo':  # grabbing it would freeze its pointer
                logger.info('%s is a keyboard with a pointer; its keys bypass SwitchLang', path)
    return keyboards, pointers


def _open(path, flags=os.O_RDONLY, level=logging.INFO):
    try:
        return os.open(path, flags | os.O_NONBLOCK)
    except OSError as exc:
        logger.log(level, 'Skipping %s: %s', path, exc)
        return None


def _create_uinput():
    # O_RDWR: we also read the LED events the desktop writes back to this device.
    fd = os.open('/dev/uinput', os.O_RDWR | os.O_NONBLOCK)
    try:
        fcntl.ioctl(fd, UI_SET_EVBIT, EV_KEY)
        fcntl.ioctl(fd, UI_SET_EVBIT, EV_LED)
        for led in (LED_NUML, LED_CAPSL, LED_SCROLLL):
            fcntl.ioctl(fd, UI_SET_LEDBIT, led)
        for code in range(1, 256):
            fcntl.ioctl(fd, UI_SET_KEYBIT, code)
        # Legacy struct uinput_user_dev: name, input_id (BUS_USB), ff_effects_max, 4 x 64 abs ints.
        os.write(fd, struct.pack('<80sHHHHI', UINPUT_NAME, 0x03, UINPUT_VENDOR, UINPUT_PRODUCT, 1, 0)
                 + bytes(4 * 64 * 4))
        fcntl.ioctl(fd, UI_DEV_CREATE)
        time.sleep(0.5)  # let the desktop (and any remapper) open the new device
        # A remapper that grabbed our device would feed our own keys back to us forever.
        own = []
        for sys_dir in glob.glob('/sys/class/input/event*'):
            try:
                if _sysfs(f'{sys_dir}/device/name') == UINPUT_NAME:
                    own.append(sys_dir)
            except OSError:
                continue
        for sys_dir in own:
            try:
                node = os.open(f'/dev/input/{os.path.basename(sys_dir)}', os.O_RDONLY)
                try:
                    fcntl.ioctl(node, EVIOCGRAB, 1)
                    fcntl.ioctl(node, EVIOCGRAB, 0)
                finally:
                    os.close(node)
            except OSError as exc:
                if exc.errno != errno.EBUSY:
                    logger.warning('Cannot check %s for remappers: %s', sys_dir, exc)
                    continue
                raise RuntimeError('Another program (keyd, kanata, input-remapper…) grabbed SwitchLang\'s '
                                   'virtual keyboard; exclude device 5357:4c47 in its config (README, "keyd").') from exc
        if not own:
            logger.warning("SwitchLang's virtual keyboard has no event node; not checked for remappers")
        return fd
    except Exception:
        os.close(fd)
        raise


def _watch_dev_input():
    """inotify fd for new or newly accessible /dev/input nodes (IN_ATTRIB: udev
    grants the uaccess ACL after creating the node), or None without hotplug."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd < 0 or libc.inotify_add_watch(fd, b'/dev/input', IN_CREATE | IN_ATTRIB) < 0:
            err = ctypes.get_errno()
            if fd >= 0:
                os.close(fd)
            raise OSError(err, os.strerror(err))
        return fd
    except Exception as exc:
        logger.warning('Keyboards plugged in later will not be watched: %s', exc)
        return None


def _read_caps_lock_sysfs():
    """Caps Lock LED state from sysfs. Only read once, at start: grabbed keyboards
    drop the desktop's LED writes, so later changes come in as uinput LED events."""
    for path in glob.glob('/sys/class/leds/input*::capslock/brightness'):
        try:
            with open(path) as f:
                if f.read().strip() != '0':
                    return True
        except OSError:
            continue
    return False


def _key_events(text, layout):
    """Yield (evdev code, shift) pairs that type `text` while `layout` is active.

    A char missing from the layout's table is typed with the key that makes it
    in the other layout. That is all the autocomplete dummy needs: any one
    character, which is erased straight after.
    """
    tables = (CHAR_TO_VK_EN, CHAR_TO_VK_HE) if layout == 'en' else (CHAR_TO_VK_HE, CHAR_TO_VK_EN)
    for ch in text:
        entry = tables[0].get(ch) or tables[1].get(ch)
        if entry is None:
            logger.warning('Unsupported character skipped')
            continue
        vk, shift = entry
        yield _VK_TO_EVDEV[vk], shift


# ----- LinuxOSBackend --------------------------------------------------------

class LinuxOSBackend:
    """Instantiable Linux OSBackend owning evdev/uinput descriptors and threads."""

    def __init__(self, desktop=_AUTO_DESKTOP, hotplug_retry_grace=_HOTPLUG_RETRY_GRACE):
        self.desktop = _detect_desktop() if desktop is _AUTO_DESKTOP else desktop
        self._hotplug_retry_grace = hotplug_retry_grace
        self._keyboards = {}        # fd -> /dev/input path
        self._pointers = {}         # fd -> /dev/input path
        self._pending_pointers = {} # path -> monotonic deadline before warning on open failure
        self._warned_pointers = set()
        self._uinput = None
        self._caps_lock = False     # mirrors the Caps Lock LED; updated from uinput LED events
        self._emit_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._reader = None
        self._inotify = None
        self._running = False
        self._on_key = None
        self._on_click = None

    @property
    def check_context_on_key(self):
        return self.desktop is not None and getattr(self.desktop, '__name__', '') != 'core.desktop_gnome'

    def _wait_for_keys_released(self, fd, timeout=5.0):
        """Grabbing while a key is down strands its release with us and the desktop
        autorepeats it forever (e.g. the Enter that launched us)."""
        deadline = time.monotonic() + timeout
        while any(fcntl.ioctl(fd, EVIOCGKEY, bytes(96))) and time.monotonic() < deadline:
            if self._stop_event.wait(0.05):
                break

    def _rescan(self, release_timeout=0.2, defer_pointer_warnings=False):
        """Open the pointers and grab the keyboards that aren't open yet.
        Returns how many keyboards were skipped because another program grabbed them."""
        keyboards, pointers = _devices()
        pointer_set = set(pointers)
        for path in list(self._pending_pointers):
            if path not in pointer_set:
                self._pending_pointers.pop(path, None)
        self._warned_pointers.intersection_update(pointer_set)
        known = {*self._keyboards.values(), *self._pointers.values()}
        now = time.monotonic()
        for path in pointers:
            if self._stop_event.is_set():
                return 0
            if path in known:
                self._pending_pointers.pop(path, None)
                self._warned_pointers.discard(path)
                continue
            if path in self._warned_pointers:
                should_warn = False
            elif defer_pointer_warnings:
                deadline = self._pending_pointers.setdefault(path, now + self._hotplug_retry_grace)
                should_warn = now >= deadline
            else:
                should_warn = True
            level = logging.WARNING if should_warn else logging.DEBUG
            if (fd := _open(path, level=level)) is not None:
                self._pointers[fd] = path
                self._pending_pointers.pop(path, None)
                self._warned_pointers.discard(path)
            elif should_warn:
                self._pending_pointers.pop(path, None)
                self._warned_pointers.add(path)
        busy = 0
        for path in keyboards:
            if self._stop_event.is_set():
                break
            # RDWR so the LED mirror writes in _on_led_event work
            if path in known or (fd := _open(path, os.O_RDWR)) is None:
                continue
            try:
                self._wait_for_keys_released(fd, release_timeout)
                if self._stop_event.is_set():
                    os.close(fd)
                    break
                fcntl.ioctl(fd, EVIOCGRAB, 1)
            except OSError as exc:  # EBUSY: a remapper (keyd) owns it; we read its virtual keyboard instead
                logger.info('Not grabbing %s: %s', path, exc)
                os.close(fd)
                busy += 1
                continue
            self._keyboards[fd] = path
            logger.info('Grabbed keyboard %s', path)
        return busy

    def start_hooks(self, on_key, on_click):
        if self._running or (self._reader and self._reader.is_alive()):
            raise RuntimeError('Input hooks are already active')
        if self.desktop is None:
            raise RuntimeError('SwitchLang on Linux needs a Hyprland, GNOME or X11 session.')
        self.desktop.prepare()  # Reject unsupported layouts before any word can be erased.
        self._stop_event.clear()
        self._on_key, self._on_click = on_key, on_click
        try:
            self._uinput = _create_uinput()
            self._caps_lock = _read_caps_lock_sysfs()  # LED events keep this current after startup.
            busy = self._rescan(release_timeout=5.0)
            if not self._keyboards:
                if busy:
                    raise RuntimeError('Every keyboard is already grabbed by another program.')
                raise PermissionError(_PERMISSION_HELP)
            self._inotify = _watch_dev_input()
            self._running = True
            self._reader = threading.Thread(target=self._read_loop, daemon=True, name='EvdevReadThread')
            self._reader.start()
        except Exception as exc:
            self.stop_hooks()
            if isinstance(exc, PermissionError):
                raise PermissionError(_PERMISSION_HELP) from exc
            raise

    def stop_hooks(self):
        self._running = False
        self._stop_event.set()
        stop_tracking = getattr(self.desktop, 'stop_context_tracking', None)
        if stop_tracking:
            stop_tracking()
        if self._reader:
            if self._reader is threading.current_thread():
                raise RuntimeError('Input reader cannot close its own devices')
            self._reader.join(timeout=2.0)
            if self._reader.is_alive():
                # Closing descriptors while this thread is alive can let it read a
                # recycled descriptor. The service must terminate on this failure.
                raise RuntimeError('Input reader did not stop; service restart required')
            self._reader = None
        if self._inotify is not None:
            os.close(self._inotify)
            self._inotify = None
        for fd in [*self._keyboards, *self._pointers]:
            os.close(fd)  # Closing a grabbed device releases the grab.
        self._keyboards.clear()
        self._pointers.clear()
        self._pending_pointers.clear()
        self._warned_pointers.clear()
        # A correction worker may be midway through a write when shutdown begins.
        # Serialize close with that write and deny all later emissions.
        with self._emit_lock:
            fd, self._uinput = self._uinput, None
            if fd is not None:
                try:
                    fcntl.ioctl(fd, UI_DEV_DESTROY)
                finally:
                    os.close(fd)
        self._on_key = self._on_click = None

    def _read_loop(self):
        try:
            while self._running:
                # inotify last: unplugged devices are dropped before the rescan reopens their path.
                fds = [*self._keyboards, *self._pointers, self._uinput] + (
                    [self._inotify] if self._inotify is not None else []
                )
                timeout = 0.5
                if self._pending_pointers:
                    timeout = max(0.0, min(timeout, min(self._pending_pointers.values()) - time.monotonic()))
                try:
                    ready = select.select(fds, [], [], timeout)[0]
                except Exception:  # e.g. a closed fd; back off instead of spinning
                    logger.error('Error handling input event')
                    time.sleep(0.5)
                    continue
                for fd in ready:
                    if not self._running:
                        break
                    if fd == self._inotify:
                        try:
                            os.read(fd, 65536)  # drain; what changed doesn't matter
                            self._rescan(defer_pointer_warnings=True)
                        except Exception:
                            logger.error('Error rescanning input devices')
                        continue
                    try:
                        data = os.read(fd, _EV.size * 64)
                    except BlockingIOError:
                        continue
                    except OSError:  # unplugged
                        if fd == self._uinput:
                            continue
                        logger.info('Input device gone: %s',
                                    self._keyboards.pop(fd, None) or self._pointers.pop(fd, None))
                        os.close(fd)
                        continue
                    try:
                        for _, _, ev_type, code, value in _EV.iter_unpack(data):
                            if not self._running:
                                break
                            if fd == self._uinput:
                                if ev_type == EV_LED:
                                    self._on_led_event(code, value)
                            elif ev_type != EV_KEY:
                                continue  # _emit writes its own SYN after every key
                            elif fd in self._keyboards:
                                self._on_keyboard_event(code, value)
                            elif value == 1 and code in _CLICK_BUTTONS:
                                self._on_click()
                    except Exception:
                        logger.error('Error handling input event')  # keep the reader alive
                if self._running and self._pending_pointers and min(self._pending_pointers.values()) <= time.monotonic():
                    try:
                        self._rescan(defer_pointer_warnings=True)
                    except Exception:
                        logger.error('Error rescanning input devices')
        finally:
            # Reader gone (stop or crash): hand the keyboards back so keys reach the desktop.
            for fd in self._keyboards:
                try:
                    fcntl.ioctl(fd, EVIOCGRAB, 0)
                except OSError:
                    pass

    def _on_led_event(self, code, value):
        """The desktop writes LED state to our uinput device; keep Caps Lock current and
        pass the LED on to the grabbed keyboards so their lights follow."""
        if code == LED_CAPSL:
            self._caps_lock = bool(value)
        for fd in self._keyboards:
            try:
                os.write(fd, _EV.pack(0, 0, EV_LED, code, value) + _SYN)
            except OSError as exc:
                logger.debug('LED mirror to %s failed: %s', self._keyboards[fd], exc)

    def _on_keyboard_event(self, code, value):
        """value: 1 = down, 2 = kernel autorepeat, 0 = up. Forward unless HookManager blocks it."""
        # ponytail: kernel autorepeat counts as a keypress, but the desktop repeats at
        # its own rate, so holding a letter can desync the buffer.
        vk = _EVDEV_TO_VK.get(code)
        if vk is not None:
            try:
                if self._on_key(vk, value != 0):
                    return
            except Exception:
                logger.error('Error in keyboard callback')  # fail open: the key still reaches the app
        self._emit((code, value))

    def _emit(self, *keys):
        """Write (code, value) key events to the virtual keyboard, each followed by SYN."""
        with self._emit_lock:
            if not self._running or self._uinput is None:
                return False
            os.write(self._uinput, b''.join(_EV.pack(0, 0, EV_KEY, c, v) + _SYN for c, v in keys))
            return True

    def _tap(self, code, shift=False):
        keys = [(code, 1), (code, 0)]
        if shift:
            keys = [(KEY_LEFTSHIFT, 1), *keys, (KEY_LEFTSHIFT, 0)]
        if self._emit(*keys) is False:
            return False
        time.sleep(_KEY_DELAY)
        return True

    def send_string_as_keys(self, text, layout):
        for code, shift in _key_events(text, layout):
            if self._tap(code, shift) is False:
                break

    def send_backspaces(self, count):
        for _ in range(count):
            if self._tap(KEY_BACKSPACE) is False:
                break

    def toggle_caps_lock(self):
        self._tap(KEY_CAPSLOCK)

    def release_shift(self):
        self._emit((KEY_LEFTSHIFT, 0), (KEY_RIGHTSHIFT, 0))

    def send_vk_key(self, vk, shift=False):
        code = _VK_TO_EVDEV.get(vk)
        if code is None:
            logger.warning('Unsupported key skipped')
            return
        self._tap(code, shift)

    def is_caps_lock_on(self):
        return self._caps_lock

    def is_password_field_active(self):
        # ponytail: Linux has no portable password-field signal; blacklist password
        # managers instead. AT-SPI (accessibility bus) could provide one.
        return False

    def get_per_window_layout_enabled(self):
        query = getattr(self.desktop, 'get_per_window_layout_enabled', None)
        return query() if query else None

    def get_input_context(self):
        if self.desktop is None:
            return None
        if getattr(self.desktop, '__name__', '') == 'core.desktop_gnome':
            layout = self.get_current_layout()
            # Global-mode GNOME retains the existing session-scoped behavior.
            # Per-window mode reports unknown until a Shell integration is available.
            return InputContext('gnome-session', 'gnome-session', layout) if layout != 'unknown' else None
        identity = getattr(self.desktop, 'input_identity', lambda: (self.desktop.active_window()[0], None))
        return read_context(identity, self.get_current_layout)

    def get_current_layout(self):
        try:
            return self.desktop.get_layout()
        except Exception:  # IPC hiccup or no desktop; the poll thread retries in 100 ms
            logger.debug('Layout query failed')
            return 'unknown'

    def toggle_layout(self, target_layout):
        if getattr(self.desktop, '__name__', '') == 'core.desktop_gnome':
            self.desktop.set_layout(target_layout, emit=self._emit)
        else:
            self.desktop.set_layout(target_layout)

    def get_foreground_exe(self):
        if self.desktop is None:
            return ''
        foreground_exe = getattr(self.desktop, 'foreground_exe', None)
        if foreground_exe is not None:
            return foreground_exe()
        try:
            with open(f'/proc/{self.desktop.active_window()[1]}/comm') as f:
                return f.read().strip().lower()
        except (OSError, ValueError):
            return ''

    @staticmethod
    def native_key_to_vk(event):
        """Qt's native scan code on Linux is the XKB keycode, i.e. evdev code + 8."""
        return _EVDEV_TO_VK.get(event.nativeScanCode() - 8, 0)
