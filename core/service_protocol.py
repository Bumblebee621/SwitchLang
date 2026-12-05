"""Bounded, text-free control protocol for the restricted Linux input service."""

import json

VERSION = 1
MAX_MESSAGE_BYTES = 65536
STATUSES = frozenset({'ready', 'inactive_session', 'waiting_for_desktop', 'starting',
                      'input_unavailable', 'disconnected', 'disabled', 'suspended'})
DEFAULT_SETTINGS = {
    'enabled': True,
    'debug_mode': False,
    'idle_timeout_seconds': 15.0,
    'baseline_delta': 6.0,
    'sensitivity_alpha': 0.1,
    'model_mode': 'standard',
    'suspend_keybind_vks': [],
    'suspend_duration_sec': 60,
    'suspend_switch_layout': False,
    'blacklist': ['keepassxc', '1password', 'bitwarden', 'keepass.exe',
                  'keepassxc.exe', '1password.exe', 'bitwarden.exe',
                  'credentialuibroker.exe', 'consent.exe'],
    'tech_apps': [],
}


class ProtocolError(ValueError):
    """A rejected request; messages deliberately contain no supplied values."""


def _object(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys():
        raise ProtocolError('Invalid message shape')
    if value.keys() - set(required) - set(optional):
        raise ProtocolError('Unsupported message field')


def _integer(value, low=0, high=2**53 - 1):
    if type(value) is not int or not low <= value <= high:
        raise ProtocolError('Invalid integer')


def _string(value, maximum=256, empty=False):
    if not isinstance(value, str) or len(value) > maximum or (not value and not empty):
        raise ProtocolError('Invalid string')
    if any(ord(character) < 32 for character in value):
        raise ProtocolError('Invalid string')


def validate_context(context):
    if context is None:
        return None
    _object(context, ('window', 'focus', 'layout', 'exe'), ('empty_workspace',))
    if 'empty_workspace' in context:
        if context['empty_workspace'] is not True or context['window'] is not None or context['exe'] != '':
            raise ProtocolError('Invalid empty workspace')
    else:
        _string(context['window'])
    _integer(context['focus'])
    _string(context['exe'], empty=True)
    if context['layout'] not in ('en', 'he'):
        raise ProtocolError('Unsupported layout')
    return dict(context)


def validate_settings(settings):
    _object(settings, (), DEFAULT_SETTINGS)
    result = {}
    for key, value in settings.items():
        if key in ('enabled', 'debug_mode', 'suspend_switch_layout'):
            if type(value) is not bool:
                raise ProtocolError('Invalid boolean')
        elif key in ('idle_timeout_seconds', 'baseline_delta', 'sensitivity_alpha'):
            bounds = {'idle_timeout_seconds': (0.1, 3600), 'baseline_delta': (0, 100),
                      'sensitivity_alpha': (0, 10)}
            low, high = bounds[key]
            if type(value) not in (float, int) or not low <= value <= high:
                raise ProtocolError('Invalid numeric setting')
        elif key == 'model_mode':
            if value not in ('standard', 'smart', 'technical'):
                raise ProtocolError('Unsupported model mode')
        elif key == 'suspend_duration_sec':
            _integer(value, 1, 86400)
        elif key == 'suspend_keybind_vks':
            if not isinstance(value, list) or len(value) > 8:
                raise ProtocolError('Invalid hotkey')
            for code in value:
                _integer(code, 1, 255)
        else:
            if not isinstance(value, list) or len(value) > 256:
                raise ProtocolError('Invalid application list')
            for name in value:
                _string(name)
                if '/' in name or '\\' in name:
                    raise ProtocolError('Application name must not be a path')
        result[key] = [name.lower() for name in value] if key in ('blacklist', 'tech_apps') else value
    # Input-bearing diagnostics are never enabled in the service.
    if 'debug_mode' in result:
        result['debug_mode'] = False
    return result


def project_settings(config):
    """Project ordinary UI configuration onto the supported service settings."""
    if not isinstance(config, dict):
        raise ProtocolError('Invalid settings')
    return validate_settings({key: value for key, value in config.items() if key in DEFAULT_SETTINGS})


def validate_update(message):
    _object(message, ('version', 'op', 'context'), ('settings', 'layout_ack', 'suspend'))
    if type(message['version']) is not int or message['version'] != VERSION or message['op'] != 'update':
        raise ProtocolError('Unsupported protocol operation')
    result = dict(message)
    result['context'] = validate_context(message['context'])
    if 'settings' in message:
        result['settings'] = validate_settings(message['settings'])
    if 'suspend' in message and type(message['suspend']) is not bool:
        raise ProtocolError('Invalid suspension request')
    if 'layout_ack' in message:
        ack = message['layout_ack']
        _object(ack, ('id', 'ok'))
        _integer(ack['id'], 1)
        if type(ack['ok']) is not bool:
            raise ProtocolError('Invalid acknowledgement')
    return result


def validate_response(message):
    _object(message, ('version', 'enabled', 'suspended', 'active', 'status'), ('layout_request',))
    if type(message['version']) is not int or message['version'] != VERSION:
        raise ProtocolError('Unsupported protocol version')
    for key in ('enabled', 'suspended', 'active'):
        if type(message[key]) is not bool:
            raise ProtocolError('Invalid status')
    if not isinstance(message['status'], str) or message['status'] not in STATUSES:
        raise ProtocolError('Invalid status')
    if 'layout_request' in message:
        if not message['active']:
            raise ProtocolError('Inactive layout request')
        request = message['layout_request']
        _object(request, ('id', 'target', 'window', 'focus', 'expires_at'))
        _integer(request['id'], 1)
        _string(request['window'])
        _integer(request['focus'])
        expires = request['expires_at']
        if type(expires) not in (int, float) or not 0 <= expires <= 2**53 - 1:
            raise ProtocolError('Invalid request deadline')
        if request['target'] not in ('en', 'he'):
            raise ProtocolError('Unsupported layout')
    return message


def decode_message(raw):
    if len(raw) > MAX_MESSAGE_BYTES:
        raise ProtocolError('Message too large')
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ProtocolError('Duplicate field')
            result[key] = value
        return result
    try:
        return json.loads(raw, object_pairs_hook=unique_object)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ProtocolError('Invalid JSON') from error


def encode_message(message):
    raw = json.dumps(message, allow_nan=False, separators=(',', ':')).encode() + b'\n'
    if len(raw) > MAX_MESSAGE_BYTES:
        raise ProtocolError('Message too large')
    return raw
