"""Tests for platform-appropriate suspension OSD / desktop notifications."""

import os
from contextlib import ExitStack
from unittest import mock

from PyQt6.QtCore import QRect
from PyQt6.QtDBus import QDBusArgument as RealQDBusArgument, QDBusMessage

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


class _DBusNotifyHarness:
    def __init__(self, reply_id=42, initial_time=100.0):
        self.sent_messages = []
        self.sent_args = []
        self.watchers = []
        self.replaces_ids = []
        self.now = initial_time

        self.fake_bus = mock.Mock()
        self.fake_bus.isConnected.return_value = True
        self.fake_bus.asyncCall.side_effect = self._record_call

        reply_ok = mock.Mock()
        reply_ok.type.return_value = QDBusMessage.MessageType.ReplyMessage
        reply_ok.arguments.return_value = [reply_id]
        self.pending_reply = mock.Mock()
        self.pending_reply.reply.return_value = reply_ok

    def _record_call(self, msg):
        self.sent_messages.append(msg)
        return object()

    def _make_watcher(self, pending):
        watcher = _FakeWatcher(pending)
        self.watchers.append(watcher)
        return watcher

    def finish_last(self):
        watcher = self.watchers[-1]
        watcher.finished.emit(watcher)
        return watcher

    def patch_context(self):
        harness = self
        orig_create_method_call = QDBusMessage.createMethodCall

        class _TrackingDBusArgument(RealQDBusArgument):
            def add(self, value, type_id):
                harness.replaces_ids.append((value, type_id))
                return super().add(value, type_id)

        def tracking_method_call(*call_args):
            real_msg = orig_create_method_call(*call_args)

            class _MessageProxy:
                def setArguments(self, arg_list):
                    harness.sent_args.append(list(arg_list))
                    return real_msg.setArguments(arg_list)

                def __getattr__(self, name):
                    return getattr(real_msg, name)

            return _MessageProxy()

        stack = ExitStack()
        stack.enter_context(mock.patch('PyQt6.QtDBus.QDBusConnection.sessionBus', return_value=self.fake_bus))
        stack.enter_context(mock.patch('PyQt6.QtDBus.QDBusPendingCallWatcher', side_effect=self._make_watcher))
        stack.enter_context(mock.patch('PyQt6.QtDBus.QDBusPendingReply', return_value=self.pending_reply))
        stack.enter_context(mock.patch('PyQt6.QtDBus.QDBusArgument', _TrackingDBusArgument))
        stack.enter_context(mock.patch('PyQt6.QtDBus.QDBusMessage.createMethodCall', side_effect=tracking_method_call))
        stack.enter_context(mock.patch.object(osd.time, 'monotonic', side_effect=lambda: harness.now))
        return stack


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


def test_desktop_notification_initial_notify_sends_dbus_message_and_records_id(tmp_path):
    icon = tmp_path / 'icon.png'
    icon.write_bytes(b'png')
    fallback = mock.Mock()
    notifier = osd.DesktopNotificationOSD(icon_path=str(icon), fallback=fallback)
    harness = _DBusNotifyHarness(reply_id=42, initial_time=100.0)

    with harness.patch_context():
        notifier.show_status('SwitchLang Suspended', 'Auto-switching paused', 3000)
        watcher = harness.finish_last()

    assert len(harness.sent_messages) == 1
    msg = harness.sent_messages[0]
    assert msg.service() == 'org.freedesktop.Notifications'
    assert msg.path() == '/org/freedesktop/Notifications'
    assert msg.interface() == 'org.freedesktop.Notifications'
    assert msg.member() == 'Notify'

    args = harness.sent_args[0]
    assert args[0] == 'SwitchLang'
    assert args[2] == os.path.abspath(str(icon))
    assert args[3] == 'SwitchLang Suspended'
    assert args[4] == 'Auto-switching paused'
    assert args[6] == {'desktop-entry': 'switchlang', 'transient': True}
    assert args[7] == 3000
    assert harness.replaces_ids[0][0] == 0
    assert watcher.deleted is True
    assert notifier._notification_id == 42
    fallback.assert_not_called()


def test_desktop_notification_replaces_active_notification_within_window():
    notifier = osd.DesktopNotificationOSD(fallback=mock.Mock())
    harness = _DBusNotifyHarness(reply_id=42, initial_time=100.0)

    with harness.patch_context():
        notifier.show_status('SwitchLang Suspended', 'Paused', 3000)
        harness.finish_last()

        harness.now = 101.0
        notifier.show_status('SwitchLang Resumed', 'Auto-switching has resumed.', 1500)
        watcher = harness.finish_last()

    assert harness.replaces_ids[0][0] == 0
    assert harness.replaces_ids[1][0] == 42
    assert watcher.deleted is True


def test_desktop_notification_resets_replaces_id_after_expiry():
    notifier = osd.DesktopNotificationOSD(fallback=mock.Mock())
    harness = _DBusNotifyHarness(reply_id=42, initial_time=100.0)

    with harness.patch_context():
        notifier.show_status('SwitchLang Suspended', 'Paused', 3000)
        harness.finish_last()

        harness.now = 120.0
        notifier.show_status('SwitchLang Suspended', 'Paused again', 3000)
        watcher = harness.finish_last()

    assert harness.replaces_ids[0][0] == 0
    assert harness.replaces_ids[1][0] == 0
    assert watcher.deleted is True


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


def test_suspension_osd_respects_screen_origin_and_handles_missing_screen(qapp):
    overlay = osd.SuspensionOSD()
    try:
        screen = mock.Mock()
        screen.availableGeometry.return_value = QRect(1920, 40, 1920, 1040)
        with mock.patch('ui.osd.QGuiApplication.primaryScreen', return_value=screen):
            overlay.show_status('SwitchLang Suspended', 'Paused', 1000)

        hint = overlay.sizeHint()
        assert overlay.pos().x() == 1920 + 1920 - hint.width() - 20
        assert overlay.pos().y() == 40 + 1040 - hint.height() - 20

        overlay.hide_timer.stop()
        overlay.hide()

        with mock.patch('ui.osd.QGuiApplication.primaryScreen', return_value=None):
            overlay.show_status('SwitchLang Suspended', 'Paused', 1000)
        assert overlay.isVisible() is False
    finally:
        overlay.hide_timer.stop()
        overlay.hide()
