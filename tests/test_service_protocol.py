import pytest

from core.service_protocol import (ProtocolError, MAX_MESSAGE_BYTES, decode_message,
                                   encode_message, project_settings, validate_response,
                                   validate_update)


def update(**changes):
    return {'version': 1, 'op': 'update', 'context': None, **changes}


@pytest.mark.parametrize('change', [
    {'op': 'type'}, {'op': 'read_keys'}, {'version': True}, {'version': 2},
    {'text': 'private'}, {'path': '/etc/passwd'}, {'context': {'layout': 'en'}},
    {'context': {'window': '1', 'focus': True, 'layout': 'en', 'exe': 'app'}},
    {'settings': {'command': '/bin/sh'}}, {'settings': {'enabled': 1}},
    {'settings': {'baseline_delta': float('nan')}},
    {'settings': {'baseline_delta': float('inf')}},
    {'settings': {'baseline_delta': 10**1000}},
    {'settings': {'blacklist': [123]}},
    {'suspend': 1},
    {'settings': {'blacklist': ['/etc/passwd']}},
    {'settings': {'tech_apps': ['x'] * 257}},
    {'settings': {'suspend_keybind_vks': [256]}},
    {'settings': {'suspend_duration_sec': -1}},
    {'layout_ack': {'id': 1, 'ok': True, 'text': 'private'}},
])
def test_rejects_unsafe_requests(change):
    with pytest.raises(ProtocolError):
        validate_update(update(**change))


def test_settings_project_only_supported_fields_and_disable_text_debugging():
    assert project_settings({'enabled': False, 'ui_theme': 'dark', 'debug_mode': True}) == {
        'enabled': False, 'debug_mode': False}


def test_duplicate_keys_and_oversize_rejected():
    for raw in [b'{"version":1,"version":2}', b' ' * (MAX_MESSAGE_BYTES + 1), b'\xff']:
        with pytest.raises(ProtocolError):
            decode_message(raw)


def test_valid_roundtrip_and_partial_settings():
    request = update(settings={'enabled': False})
    assert validate_update(decode_message(encode_message(request))) == request


def test_responses_cannot_expose_text_or_inactive_commands():
    response = {'version': 1, 'enabled': True, 'active': False, 'suspended': False, 'status': 'starting'}
    with pytest.raises(ProtocolError):
        validate_response(response | {'text': 'private'})
    with pytest.raises(ProtocolError):
        validate_response(response | {'layout_request': {'id': 1, 'target': 'he', 'window': '1', 'focus': 2}})
    with pytest.raises(ProtocolError):
        validate_response(response | {'status': []})
