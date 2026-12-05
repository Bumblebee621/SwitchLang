"""Tests for platform-appropriate suspension OSD / desktop notifications."""

import os
from unittest import mock

from PyQt6.QtDBus import QDBusMessage

from ui import osd


class _FakeSignal:
    def __init__(self):
        self._callbacks = []

    def connect(self, cb):
        self._callbacks.append(cb)

    def emit(self, *args):
        for cb in list(self._callbacks):
            cb(*args)


class _FakeWatcher:
    def __init__(self, pending):
        self.pending = pending
        self.finished = _FakeSignal()
        self.deleted = False

    def deleteLater(self):
        self.deleted = True


def test_create_osd_selects_backend_by_platform():
    fallback = mock.Mock()

    with mock.patch.object(osd.sys, 'platform', 'linux'):
        backend = osd.create_osd(icon_path='data/icon.png', fallback=fallback)
        assert isinstance(backend, osd.DesktopNotificationOSD)

    with mock.patch.object(osd.sys, 'platform', 'darwin'):
        backend = osd.create_osd(icon_path='data/icon.png', fallback=fallback)
        assert isinstance(backend, osd._FallbackNotificationOSD)
        backend.show_status('Title', 'Body', 2000)
        fallback.assert_called_once_with('Title', 'Body', 2000)

    with mock.patch.object(osd.sys, 'platform', 'win32'), \
            mock.patch.object(osd, 'SuspensionOSD', return_value='win_osd') as win_cls:
        backend = osd.create_osd(icon_path='data/icon.png', fallback=fallback)
        assert backend == 'win_osd'
        win_cls.assert_called_once_with()


def test_icon_arg_uses_existing_path_or_theme_name(tmp_path):
    icon = tmp_path / 'icon.png'
    icon.write_bytes(b'png')

    notifier = osd.DesktopNotificationOSD(icon_path=str(icon))
    assert notifier._icon_arg() == os.path.abspath(str(icon))

    missing = osd.DesktopNotificationOSD(icon_path=str(tmp_path / 'missing.png'))
    assert missing._icon_arg() == 'switchlang'


def test_desktop_notification_falls_back_when_dbus_disconnected():
    fallback = mock.Mock()
    notifier = osd.DesktopNotificationOSD(fallback=fallback)

    fake_bus = mock.Mock()
    fake_bus.isConnected.return_value = False
    with mock.patch('PyQt6.QtDBus.QDBusConnection.sessionBus', return_value=fake_bus):
        notifier.show_status('SwitchLang Suspended', 'Paused', 3000)

    fallback.assert_called_once_with('SwitchLang Suspended', 'Paused', 3000)


def test_desktop_notification_sends_dbus_notify_and_tracks_replaces_id(tmp_path):
    icon = tmp_path / 'icon.png'
    icon.write_bytes(b'png')
    fallback = mock.Mock()
    notifier = osd.DesktopNotificationOSD(icon_path=str(icon), fallback=fallback)

    sent_messages = []
    watchers = []
    replaces_ids = []

    fake_bus = mock.Mock()
    fake_bus.isConnected.return_value = True

    def fake_async_call(msg):
        sent_messages.append(msg)
        return object()

    fake_bus.asyncCall.side_effect = fake_async_call

    def make_watcher(pending):
        w = _FakeWatcher(pending)
        watchers.append(w)
        return w

    from PyQt6.QtDBus import QDBusArgument as RealQDBusArgument

    class TrackingDBusArgument(RealQDBusArgument):
        def add(self, value, type_id):
            replaces_ids.append((value, type_id))
            return super().add(value, type_id)

    reply_ok = mock.Mock()
    reply_ok.type.return_value = QDBusMessage.MessageType.ReplyMessage
    reply_ok.arguments.return_value = [42]

    pending_reply_ok = mock.Mock()
    pending_reply_ok.reply.return_value = reply_ok

    now = [100.0]
    with mock.patch('PyQt6.QtDBus.QDBusConnection.sessionBus', return_value=fake_bus), \
            mock.patch('PyQt6.QtDBus.QDBusPendingCallWatcher', side_effect=make_watcher), \
            mock.patch('PyQt6.QtDBus.QDBusPendingReply', return_value=pending_reply_ok), \
            mock.patch('PyQt6.QtDBus.QDBusArgument', TrackingDBusArgument), \
            mock.patch.object(osd.time, 'monotonic', side_effect=lambda: now[0]):
        notifier.show_status('SwitchLang Suspended', 'Auto-switching paused', 3000)
        assert len(sent_messages) == 1
        msg = sent_messages[0]
        assert msg.service() == 'org.freedesktop.Notifications'
        assert msg.path() == '/org/freedesktop/Notifications'
        assert msg.interface() == 'org.freedesktop.Notifications'
        assert msg.member() == 'Notify'
        args = msg.arguments()
        assert args[0] == 'SwitchLang'
        assert args[2] == os.path.abspath(str(icon))
        assert args[3] == 'SwitchLang Suspended'
        assert args[4] == 'Auto-switching paused'
        assert args[6] == {'desktop-entry': 'switchlang', 'transient': True}
        assert args[7] == 3000
        assert replaces_ids[0][0] == 0

        # Simulate daemon reply with notification ID 42
        watchers[0].finished.emit(watchers[0])
        assert watchers[0].deleted
        assert notifier._notification_id == 42
        fallback.assert_not_called()

        # Second notification while first is still visible replaces ID 42
        now[0] = 101.0
        notifier.show_status('SwitchLang Resumed', 'Auto-switching has resumed.', 1500)
        assert replaces_ids[1][0] == 42
        watchers[1].finished.emit(watchers[1])

        # Third notification after expiry uses replaces_id=0
        now[0] = 120.0
        notifier.show_status('SwitchLang Suspended', 'Paused again', 3000)
        assert replaces_ids[2][0] == 0


def test_desktop_notification_falls_back_on_dbus_error_reply():
    fallback = mock.Mock()
    notifier = osd.DesktopNotificationOSD(fallback=fallback)
    watchers = []

    fake_bus = mock.Mock()
    fake_bus.isConnected.return_value = True
    fake_bus.asyncCall.return_value = object()

    def make_watcher(pending):
        w = _FakeWatcher(pending)
        watchers.append(w)
        return w

    reply_err = mock.Mock()
    reply_err.type.return_value = QDBusMessage.MessageType.ErrorMessage
    reply_err.errorMessage.return_value = 'ServiceUnknown'

    pending_reply_err = mock.Mock()
    pending_reply_err.reply.return_value = reply_err

    with mock.patch('PyQt6.QtDBus.QDBusConnection.sessionBus', return_value=fake_bus), \
            mock.patch('PyQt6.QtDBus.QDBusPendingCallWatcher', side_effect=make_watcher), \
            mock.patch('PyQt6.QtDBus.QDBusPendingReply', return_value=pending_reply_err):
        notifier.show_status('SwitchLang Suspended', 'Paused', 3000)
        watchers[0].finished.emit(watchers[0])

    fallback.assert_called_once_with('SwitchLang Suspended', 'Paused', 3000)
    assert watchers[0].deleted
    assert notifier._notification_id == 0
