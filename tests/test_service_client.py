"""No-device checks for the unprivileged service client and desktop relay."""

import io
import json
import socket
import struct
from types import SimpleNamespace
from unittest import mock

import pytest

from core import service_client
from core.service_client import RemoteHookManager, perform_layout_request, sample_context
from core.service_protocol import DEFAULT_SETTINGS, MAX_MESSAGE_BYTES, ProtocolError


CONTEXT = {'window': '0xab', 'focus': 3, 'layout': 'en', 'exe': 'editor'}
RESPONSE = {
    'version': 1, 'enabled': True, 'suspended': False,
    'active': True, 'status': 'ready',
}


def manager(tmp_path, config=None):
    return RemoteHookManager('/run/switchlang/control.sock', str(tmp_path / 'config.json'), config or {})


def _patch_proc_comm(tmp_path, text, pid=42):
    comm_file = tmp_path / f'comm_{pid}'
    comm_file.write_text(text, encoding='utf-8')
    real_open = open

    def scoped_open(path, *args, **kwargs):
        if path == f'/proc/{pid}/comm':
            return real_open(comm_file, *args, **kwargs)
        return real_open(path, *args, **kwargs)

    return mock.patch.object(service_client, 'open', side_effect=scoped_open, create=True)


def test_sample_discards_focus_change(tmp_path):
    desktop = mock.Mock()
    desktop.input_identity.side_effect = [('0xab', 3), ('0xab', 3), ('0xbc', 4)]
    desktop.get_layout.return_value = 'en'
    desktop.active_window.return_value = ('0xab', 42)
    with _patch_proc_comm(tmp_path, 'editor\n'):
        assert sample_context(desktop) is None


def test_sample_contains_only_bounded_desktop_metadata(tmp_path):
    desktop = mock.Mock()
    desktop.input_identity.return_value = ('0xab', 3)
    desktop.get_layout.return_value = 'en'
    desktop.active_window.return_value = ('0xab', 42)
    with _patch_proc_comm(tmp_path, 'editor\n'):
        assert sample_context(desktop) == CONTEXT


def test_layout_request_requires_current_focus():
    desktop = mock.Mock()
    request = {'id': 1, 'target': 'he', 'window': '0xbc', 'focus': 4, 'expires_at': 20.0}
    with mock.patch.object(service_client.time, 'monotonic', return_value=10.0), \
            mock.patch.object(service_client, 'sample_context', return_value=CONTEXT):
        assert perform_layout_request(desktop, request) == {'id': 1, 'ok': False}
    desktop.set_layout.assert_not_called()


def test_layout_ack_requires_same_focus_and_target_after_change():
    desktop = mock.Mock()
    request = {'id': 1, 'target': 'he', 'window': '0xab', 'focus': 3, 'expires_at': 20.0}
    with mock.patch.object(service_client.time, 'monotonic', return_value=10.0):
        with mock.patch.object(service_client, 'sample_context', side_effect=[CONTEXT, CONTEXT | {'layout': 'he'}]):
            assert perform_layout_request(desktop, request) == {'id': 1, 'ok': True}
        desktop.set_layout.assert_called_once_with('he')
        with mock.patch.object(service_client, 'sample_context', side_effect=[CONTEXT, CONTEXT | {'focus': 4, 'layout': 'he'}]):
            assert perform_layout_request(desktop, request) == {'id': 1, 'ok': False}


def test_rejects_service_socket_with_wrong_uid(tmp_path):
    client = manager(tmp_path)
    connection = mock.Mock()
    connection.getsockopt.return_value = struct.pack('3i', 123, 999, 999)
    with mock.patch.object(service_client.pwd, 'getpwnam', return_value=SimpleNamespace(pw_uid=555)):
        with mock.patch.object(service_client.socket, 'socket', return_value=connection):
            with pytest.raises(PermissionError):
                client._open_connection()
    connection.close.assert_called_once()


def test_accepts_service_socket_with_expected_uid(tmp_path):
    client = manager(tmp_path)
    connection = mock.Mock()
    connection.getsockopt.return_value = struct.pack('3i', 123, 555, 999)
    with mock.patch.object(service_client.pwd, 'getpwnam', return_value=SimpleNamespace(pw_uid=555)):
        with mock.patch.object(service_client.socket, 'socket', return_value=connection):
            assert client._open_connection() is connection
    connection.close.assert_not_called()


class OneReply:
    def __init__(self, client, raw):
        self.client = client
        self.raw = raw
        self.sent = []

    def makefile(self, mode):
        return io.BytesIO(self.raw)

    def sendall(self, raw):
        self.sent.append(json.loads(raw))
        self.client._stop_event.set()


def exchange_once(client, response):
    connection = OneReply(client, json.dumps(response).encode() + b'\n')
    with mock.patch.object(service_client, 'sample_context', return_value=CONTEXT):
        client._serve_connection(connection, mock.Mock())
    return connection.sent


def test_initial_and_reconnected_frames_resend_settings(tmp_path):
    client = manager(tmp_path, {'enabled': False, 'blacklist': ['editor'], 'unrelated_ui_key': 'discard'})
    first = exchange_once(client, RESPONSE)
    client._stop_event.clear()
    second = exchange_once(client, RESPONSE)
    assert first[0] == second[0]
    assert first[0]['settings']['blacklist'] == ['editor']
    assert first[0]['settings']['enabled'] is False
    assert 'unrelated_ui_key' not in first[0]['settings']
    assert first[0]['context'] == CONTEXT
    assert 'layout_ack' not in first[0]


@pytest.mark.parametrize('response', [
    RESPONSE | {'command': 'execute'},
    RESPONSE | {'status': 'typed secret'},
    RESPONSE | {'layout_request': {'id': 1, 'target': 'shell', 'window': '0xab', 'focus': 3}},
    RESPONSE | {'layout_request': {'id': 1, 'target': 'he', 'window': '0xab'}},
    RESPONSE | {'version': True},
])
def test_invalid_response_never_executes_desktop_action(tmp_path, response):
    client = manager(tmp_path)
    with mock.patch.object(service_client, 'perform_layout_request') as perform:
        with pytest.raises((ValueError, ProtocolError)):
            exchange_once(client, response)
    perform.assert_not_called()


def test_oversized_or_unterminated_frame_is_rejected(tmp_path):
    for raw in [b'x' * (MAX_MESSAGE_BYTES + 1), json.dumps(RESPONSE).encode()]:
        client = manager(tmp_path)
        connection = OneReply(client, raw)
        with mock.patch.object(service_client, 'sample_context', return_value=CONTEXT):
            with pytest.raises(ValueError):
                client._serve_connection(connection, mock.Mock())


def test_blacklist_file_changes_sync_without_overwriting_tray_toggle(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'enabled': True, 'blacklist': ['old']}))
    client = manager(tmp_path, {'enabled': True, 'blacklist': ['old']})
    client.set_enabled(False)
    path.write_text(json.dumps({'enabled': True, 'blacklist': ['new'], 'tech_apps': ['editor']}))
    client._reload_config()
    assert client._settings['blacklist'] == ['new']
    assert client._settings['tech_apps'] == ['editor']
    assert client._settings['enabled'] is False


def test_invalid_config_file_keeps_last_valid_settings(tmp_path):
    client = manager(tmp_path, {'blacklist': ['editor']})
    (tmp_path / 'config.json').write_text(json.dumps({'model_mode': 'unknown'}))
    client._reload_config()
    assert client._settings['blacklist'] == ['editor']


@pytest.mark.parametrize('bad_config', [
    {'blacklist': ['/usr/bin/editor']},
    {'blacklist': ['C:\\Apps\\editor.exe']},
    {'tech_apps': ['dir/code']},
    {'model_mode': 'unknown'},
    {'baseline_delta': 'not-a-number'},
    'not-a-dict',
])
def test_init_survives_invalid_config_with_defaults(tmp_path, bad_config, caplog):
    with caplog.at_level('WARNING', logger='switchlang.service_client'):
        client = RemoteHookManager('/run/switchlang/control.sock', str(tmp_path / 'config.json'), bad_config)
    assert client._settings == DEFAULT_SETTINGS
    assert client.enabled is DEFAULT_SETTINGS['enabled']
    assert client._suspend_duration == DEFAULT_SETTINGS['suspend_duration_sec']
    assert 'Ignoring invalid service settings' in caplog.text
    client.set_enabled(False)
    assert DEFAULT_SETTINGS['enabled'] is True


@pytest.mark.parametrize('bad_config', [
    {'blacklist': ['/usr/bin/editor'], 'enabled': True},
    {'blacklist': ['C:\\Apps\\editor.exe'], 'enabled': True},
    {'model_mode': 'unknown', 'enabled': True},
    'not-a-dict',
])
def test_apply_config_survives_invalid_config_and_keeps_previous_settings(tmp_path, bad_config, caplog):
    client = manager(tmp_path, {'enabled': False, 'blacklist': ['editor'], 'suspend_duration_sec': 120})
    with caplog.at_level('WARNING', logger='switchlang.service_client'):
        client.apply_config(bad_config)
    assert client._settings['blacklist'] == ['editor']
    assert client._settings['enabled'] is False
    assert client.enabled is False
    assert client._suspend_duration == 120
    assert 'Ignoring invalid service settings' in caplog.text


def test_stop_closes_connection_to_release_service_input(tmp_path):
    client = manager(tmp_path)
    connection = mock.Mock()
    client._connection = connection
    client.stop()
    connection.shutdown.assert_called_once_with(socket.SHUT_RDWR)
    connection.close.assert_called_once()
    assert client._stop_event.is_set()


def test_suspend_callback_only_on_state_transition(tmp_path):
    client = manager(tmp_path)
    callback = mock.Mock()
    client.set_on_suspend_callback(callback)
    client._publish_response(RESPONSE | {'suspended': True})
    client._publish_response(RESPONSE | {'suspended': True})
    callback.assert_called_once_with(True)


def test_expired_layout_request_does_not_change_layout():
    desktop = mock.Mock()
    request = {'id': 1, 'target': 'he', 'window': '0xab', 'focus': 3, 'expires_at': 9.0}
    with mock.patch.object(service_client.time, 'monotonic', return_value=10.0), \
            mock.patch.object(service_client, 'sample_context', return_value=CONTEXT):
        assert perform_layout_request(desktop, request) == {'id': 1, 'ok': False}
    desktop.set_layout.assert_not_called()


def test_layout_request_expiring_during_sampling_does_not_change_layout():
    desktop = mock.Mock()
    request = {'id': 1, 'target': 'he', 'window': '0xab', 'focus': 3, 'expires_at': 2.0}
    with mock.patch.object(service_client.time, 'monotonic', side_effect=[1.0, 3.0]):
        with mock.patch.object(service_client, 'sample_context', return_value=CONTEXT):
            assert perform_layout_request(desktop, request) == {'id': 1, 'ok': False}
    desktop.set_layout.assert_not_called()


def test_run_reports_permission_denied_status(tmp_path):
    from core import desktop_hyprland

    client = manager(tmp_path)

    def deny_and_stop():
        client._stop_event.set()
        raise PermissionError(13, 'Permission denied', '/run/switchlang/control.sock')

    with mock.patch.object(client, '_open_connection', side_effect=deny_and_stop):
        with mock.patch.object(desktop_hyprland, 'stop_context_tracking') as stop_tracking:
            client._run()

    assert 'switchlang-client' in client.correction_status
    stop_tracking.assert_called_once_with()


def test_serve_connection_uses_desktop_event_wait_when_available(tmp_path):
    client = manager(tmp_path)
    replies = [json.dumps(RESPONSE).encode() + b'\n', json.dumps(RESPONSE).encode() + b'\n']
    sent = []

    class TwoReplies:
        def makefile(self, mode):
            return io.BytesIO(b''.join(replies))

        def sendall(self, raw):
            sent.append(json.loads(raw))
            if len(sent) == 2:
                client._stop_event.set()

    desktop = SimpleNamespace(wait_for_context_event=mock.Mock(return_value=True))
    with mock.patch.object(service_client, 'sample_context', return_value=CONTEXT):
        client._serve_connection(TwoReplies(), desktop)

    assert len(sent) == 2
    desktop.wait_for_context_event.assert_called_once_with(0.05, client._stop_event)


def test_serve_connection_deduplicates_layout_request_and_sends_ack_next_frame(tmp_path):
    client = manager(tmp_path)
    req = {'id': 7, 'target': 'he', 'window': '0xab', 'focus': 3, 'expires_at': 20.0}
    replies = [
        RESPONSE | {'layout_request': req},
        RESPONSE | {'layout_request': req},
        RESPONSE,
    ]
    sent = []

    class MultiReplies:
        def makefile(self, mode):
            return io.BytesIO(b''.join(json.dumps(r).encode() + b'\n' for r in replies))

        def sendall(self, raw):
            sent.append(json.loads(raw))
            if len(sent) == len(replies):
                client._stop_event.set()

    desktop = SimpleNamespace(wait_for_context_event=mock.Mock(return_value=True))
    with mock.patch.object(service_client.time, 'monotonic', return_value=10.0), \
            mock.patch.object(service_client, 'sample_context', return_value=CONTEXT), \
            mock.patch.object(service_client, 'perform_layout_request', return_value={'id': 7, 'ok': True}) as perform:
        client._serve_connection(MultiReplies(), desktop)

    perform.assert_called_once_with(desktop, req)
    assert 'layout_ack' not in sent[0]
    assert sent[1]['layout_ack'] == {'id': 7, 'ok': True}
    assert sent[2]['layout_ack'] == {'id': 7, 'ok': True}


def test_serve_connection_clears_layout_ack_when_no_request_or_inactive(tmp_path):
    client = manager(tmp_path)
    req = {'id': 9, 'target': 'he', 'window': '0xab', 'focus': 3, 'expires_at': 20.0}
    replies = [
        RESPONSE | {'layout_request': req},
        RESPONSE | {'active': False, 'status': 'inactive_session'},
        RESPONSE | {'layout_request': req},
        RESPONSE,
    ]
    sent = []

    class MultiReplies:
        def makefile(self, mode):
            return io.BytesIO(b''.join(json.dumps(r).encode() + b'\n' for r in replies))

        def sendall(self, raw):
            sent.append(json.loads(raw))
            if len(sent) == len(replies):
                client._stop_event.set()

    desktop = SimpleNamespace(wait_for_context_event=mock.Mock(return_value=True))
    with mock.patch.object(service_client.time, 'monotonic', return_value=10.0), \
            mock.patch.object(service_client, 'sample_context', return_value=CONTEXT), \
            mock.patch.object(service_client, 'perform_layout_request', return_value={'id': 9, 'ok': True}) as perform:
        client._serve_connection(MultiReplies(), desktop)

    assert perform.call_count == 2
    assert 'layout_ack' not in sent[0]
    assert sent[1]['layout_ack'] == {'id': 9, 'ok': True}
    assert 'layout_ack' not in sent[2]
    assert sent[3]['layout_ack'] == {'id': 9, 'ok': True}


def test_sample_strips_control_chars_from_exe_and_validates(tmp_path):
    from core.service_protocol import validate_update

    desktop = mock.Mock()
    desktop.input_identity.return_value = ('0xab', 3)
    desktop.get_layout.return_value = 'en'
    desktop.active_window.return_value = ('0xab', 42)
    with _patch_proc_comm(tmp_path, 'foo\tbar\x01\n'):
        ctx = sample_context(desktop)
    assert ctx == {'window': '0xab', 'focus': 3, 'layout': 'en', 'exe': 'foobar'}
    validate_update({'version': 1, 'op': 'update', 'context': ctx})


@pytest.mark.parametrize('bad_window', ['', '0x\tab', '0x\x001'])
def test_sample_rejects_invalid_window_strings(tmp_path, bad_window):
    desktop = mock.Mock()
    desktop.input_identity.return_value = (bad_window, 3)
    desktop.get_layout.return_value = 'en'
    desktop.active_window.return_value = (bad_window, 42)
    desktop.empty_workspace_context.return_value = None
    with _patch_proc_comm(tmp_path, 'editor\n'):
        assert sample_context(desktop) is None


def test_sample_context_handles_index_error_from_empty_workspace():
    desktop = mock.Mock()
    desktop.input_identity.return_value = (None, 5)
    desktop.empty_workspace_context.side_effect = IndexError('list index out of range')
    assert sample_context(desktop) is None


def test_run_catches_index_error_and_marks_disconnected(tmp_path):
    from core import desktop_hyprland

    client = manager(tmp_path)
    connection = mock.Mock()

    def raise_index_error(_conn, _desktop):
        client._stop_event.set()
        raise IndexError('list index out of range')

    with mock.patch.object(client, '_open_connection', return_value=connection), \
            mock.patch.object(client, '_serve_connection', side_effect=raise_index_error), \
            mock.patch.object(desktop_hyprland, 'stop_context_tracking'):
        client._run()

    assert client._status == 'disconnected'
    connection.close.assert_called_once()
