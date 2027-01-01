"""
osd.py — On-Screen Display (OSD) for real-time application feedback.
"""

import logging
import os
import sys
import time

from PyQt6.QtWidgets import QWidget, QLabel, QVBoxLayout, QGraphicsOpacityEffect
from PyQt6.QtCore import Qt, QTimer, QPropertyAnimation, QEasingCurve
from PyQt6.QtGui import QGuiApplication

logger = logging.getLogger(__name__)


class DesktopNotificationOSD:
    """Send status updates as native desktop notifications (org.freedesktop.Notifications).

    On Wayland/Linux (especially tiling compositors like Hyprland), frameless
    QWidget overlays cannot self-position and are tiled as full windows. Native
    desktop notifications appear as compact floating popups managed by the
    user's notification daemon.
    """

    def __init__(self, icon_path=None, fallback=None):
        self._icon_path = icon_path
        self._fallback = fallback
        self._notification_id = 0
        self._notification_expires_at = 0.0
        self._watchers = set()

    def _icon_arg(self):
        if self._icon_path and os.path.exists(self._icon_path):
            return os.path.abspath(self._icon_path)
        return 'switchlang'

    def _call_fallback(self, title, message, duration_ms):
        if self._fallback is not None:
            self._fallback(title, message, duration_ms)

    def show_status(self, title, message, duration_ms=1500):
        """Display a native desktop notification, falling back if D-Bus is unavailable."""
        if not self._send_dbus(title, message, duration_ms):
            self._call_fallback(title, message, duration_ms)

    def _send_dbus(self, title, message, duration_ms):
        try:
            from PyQt6.QtCore import QMetaType
            from PyQt6.QtDBus import (
                QDBusArgument,
                QDBusConnection,
                QDBusMessage,
                QDBusPendingCallWatcher,
                QDBusPendingReply,
            )
        except ImportError:
            return False

        bus = QDBusConnection.sessionBus()
        if not bus.isConnected():
            return False

        now = time.monotonic()
        replaces_id = self._notification_id if now < self._notification_expires_at else 0

        replaces = QDBusArgument()
        replaces.add(replaces_id, QMetaType.Type.UInt.value)

        actions = QDBusArgument()
        actions.beginArray(QMetaType.Type.QString.value)
        actions.endArray()

        msg = QDBusMessage.createMethodCall(
            'org.freedesktop.Notifications',
            '/org/freedesktop/Notifications',
            'org.freedesktop.Notifications',
            'Notify',
        )
        msg.setArguments([
            'SwitchLang',
            replaces,
            self._icon_arg(),
            title,
            message,
            actions,
            {'desktop-entry': 'switchlang', 'transient': True},
            int(duration_ms),
        ])

        pending = bus.asyncCall(msg)
        watcher = QDBusPendingCallWatcher(pending)
        self._watchers.add(watcher)

        def on_finished(w):
            self._watchers.discard(w)
            reply = QDBusPendingReply(w).reply()
            if reply.type() == QDBusMessage.MessageType.ReplyMessage and reply.arguments():
                try:
                    self._notification_id = int(reply.arguments()[0])
                    self._notification_expires_at = time.monotonic() + max(int(duration_ms), 0) / 1000.0
                except (TypeError, ValueError):
                    pass
            elif reply.type() == QDBusMessage.MessageType.ErrorMessage:
                logger.debug("D-Bus notification failed: %s", reply.errorMessage())
                self._notification_id = 0
                self._notification_expires_at = 0.0
                self._call_fallback(title, message, duration_ms)
            w.deleteLater()

        watcher.finished.connect(on_finished)
        return True


class _FallbackNotificationOSD:
    """Thin adapter forwarding show_status to a tray notification callback."""

    def __init__(self, fallback):
        self._fallback = fallback

    def show_status(self, title, message, duration_ms=1500):
        if self._fallback is not None:
            self._fallback(title, message, duration_ms)


def create_osd(icon_path=None, fallback=None):
    """Create the appropriate status notification backend for the current OS."""
    if sys.platform == 'win32':
        return SuspensionOSD()
    if sys.platform.startswith('linux'):
        return DesktopNotificationOSD(icon_path=icon_path, fallback=fallback)
    return _FallbackNotificationOSD(fallback)


class SuspensionOSD(QWidget):
    """A sleek, animated overlay to show engine suspension state."""

    def __init__(self, parent=None):
        super().__init__(parent)
        
        # Frameless, transparent, doesn't steal focus, always on top
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool |
            Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

        # Layout & Content
        layout = QVBoxLayout(self)
        self.container = QWidget()
        self.container.setObjectName('osd_container')
        # We manually style this in code for maximum portability/WOW factor
        self.container.setStyleSheet("""
            QWidget#osd_container {
                background-color: rgba(30, 30, 46, 230);
                border: 1px solid rgba(137, 180, 250, 100);
                border-radius: 12px;
            }
        """)
        
        inner_layout = QVBoxLayout(self.container)
        inner_layout.setContentsMargins(20, 10, 20, 10)
        inner_layout.setSpacing(2)

        self.title_label = QLabel("SwitchLang")
        self.title_label.setStyleSheet("color: #89b4fa; font-weight: bold; font-size: 14px;")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.status_label = QLabel("Suspended")
        self.status_label.setStyleSheet("color: #cdd6f4; font-size: 12px;")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        inner_layout.addWidget(self.title_label)
        inner_layout.addWidget(self.status_label)
        layout.addWidget(self.container)

        # Opacity animation for fade in/out
        self.opacity_effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.opacity_effect)
        self.opacity_anim = QPropertyAnimation(self.opacity_effect, b"opacity")
        self.opacity_anim.setDuration(300)
        self.opacity_anim.setEasingCurve(QEasingCurve.Type.InOutQuad)

        self.hide_timer = QTimer(self)
        self.hide_timer.setSingleShot(True)
        self.hide_timer.timeout.connect(self.fade_out)

    def show_status(self, title, message, duration_ms=1500):
        """Display the OSD with given text for a specific duration."""
        self.title_label.setText(title)
        self.status_label.setText(message)
        
        # Adjust size based on content
        self.adjustSize()
        hint = self.sizeHint()
        
        # Position at bottom-right of the primary screen
        primary_screen = QGuiApplication.primaryScreen()
        if primary_screen is None:
            return
        screen = primary_screen.availableGeometry()
        margin = 20
        x = screen.x() + screen.width() - hint.width() - margin
        y = screen.y() + screen.height() - hint.height() - margin
        self.move(x, y)

        self.show()
        
        # Reset animation state
        self.opacity_anim.stop()
        try:
            self.opacity_anim.finished.disconnect()
        except TypeError:
            pass # No connections to disconnect
            
        self.opacity_anim.setStartValue(self.opacity_effect.opacity())
        self.opacity_anim.setEndValue(1.0)
        self.opacity_anim.start()
        
        self.hide_timer.start(duration_ms)

    def fade_out(self):
        """Smoothly hide the OSD."""
        self.opacity_anim.stop()
        try:
            self.opacity_anim.finished.disconnect()
        except TypeError:
            pass

        self.opacity_anim.setStartValue(self.opacity_effect.opacity())
        self.opacity_anim.setEndValue(0.0)
        self.opacity_anim.finished.connect(self.hide)
        self.opacity_anim.start()
