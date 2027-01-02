"""Tests for SystemTrayApp status presentation, suspension OSD, and shutdown."""

from types import SimpleNamespace
from unittest import mock

import pytest

from ui.tray import SystemTrayApp


@pytest.fixture
def make_tray(qapp):
    created = []

    def _make(enabled=True, correction_status='', suspend_duration=60):
        hook_manager = SimpleNamespace(
            enabled=enabled,
            correction_status=correction_status,
            _suspend_duration=suspend_duration,
            stop=mock.Mock(),
        )
        tray = SystemTrayApp(settings_window=None, hook_manager=hook_manager)
        tray._status_timer.stop()
        created.append(tray)
        return tray

    yield _make

    for tray in created:
        tray._status_timer.stop()
        tray.hide()
        tray.deleteLater()


def test_unavailable_layout_is_visible_in_tray(make_tray):
    tray = make_tray(enabled=True, correction_status='Layout unavailable')

    tray._update_correction_status()

    assert tray.correction_status_action.isVisible() is True
    assert tray.correction_status_action.text() == 'Layout unavailable'
    assert 'Layout unavailable' in tray.toolTip()


@pytest.mark.parametrize(
    ('enabled', 'reason'),
    [
        (True, ''),
        (False, 'Layout unavailable'),
    ],
)
def test_available_or_disabled_correction_hides_pause_message(make_tray, enabled, reason):
    tray = make_tray(enabled=enabled, correction_status=reason)

    tray._update_correction_status()

    assert tray.correction_status_action.isVisible() is False
    assert tray.correction_status_action.text() == ''
    assert tray.toolTip() == 'SwitchLang — Keyboard layout auto-switcher'


def test_notify_suspension_shows_suspended_osd(make_tray, qapp):
    tray = make_tray(suspend_duration=45)
    tray.osd = mock.Mock()

    tray.notify_suspension(True)
    qapp.processEvents()

    tray.osd.show_status.assert_called_once()
    title, message = tray.osd.show_status.call_args.args
    assert title == 'SwitchLang Suspended'
    assert '45 seconds' in message
    assert tray.osd.show_status.call_args.kwargs['duration_ms'] == 3000


def test_notify_suspension_false_shows_resumed_osd(make_tray, qapp):
    tray = make_tray()
    tray.osd = mock.Mock()

    tray.notify_suspension(False)
    qapp.processEvents()

    tray.osd.show_status.assert_called_once_with(
        'SwitchLang Resumed',
        'Auto-switching has resumed.',
        duration_ms=1500,
    )


def test_quit_hides_tray_stops_hooks_and_exits_app(make_tray):
    tray = make_tray()
    fake_app = mock.Mock()

    with mock.patch('ui.tray.QApplication.instance', return_value=fake_app):
        tray._quit()

    assert tray.isVisible() is False
    tray.hook_manager.stop.assert_called_once_with()
    fake_app.quit.assert_called_once_with()
