"""Empty workspaces retain forwarding without authorizing text correction."""
import json
from unittest import mock

import pytest

from core import desktop_hyprland
from core.input_service import Controller
from core.osapi import read_context
from core.service_client import sample_context
from core.service_desktop import ServiceDesktop
from core.service_protocol import ProtocolError, validate_context

APP_CONTEXT = {'window': '0x123', 'focus': 1, 'layout': 'en', 'exe': 'editor'}
EMPTY = {'window': None, 'focus': 7, 'layout': 'en', 'exe': '', 'empty_workspace': True}


class _Worker:
    def __init__(self):
        self.running = False

    def start(self, _update):
        self.running = True

    def stop(self):
        self.running = False

    def update(self, _update):
        pass

    def status(self):
        return None


def _message(context=APP_CONTEXT, **extra):
    return {'version': 1, 'op': 'update', 'context': context, **extra}


def test_empty_workspace_keeps_worker_but_stale_metadata_stops_it():
    now = [10.0]
    worker = _Worker()
    controller = Controller(worker, lambda: now[0])
    controller.connect()
    controller.set_session_allowed(True)
    controller.update(_message())
    controller.update(_message(EMPTY))
    assert worker.running
    now[0] += 0.51
    controller.tick()
    assert not worker.running


def test_empty_workspace_cannot_authorize_correction():
    assert validate_context(EMPTY) == EMPTY
    desktop = ServiceDesktop()
    desktop.update(EMPTY)
    assert desktop.context() == EMPTY
    assert read_context(desktop.input_identity, desktop.get_layout) is None
    with pytest.raises(RuntimeError):
        desktop.set_layout('he')


@pytest.mark.parametrize('changes', [{'window': '0xab'}, {'exe': 'editor'}, {'empty_workspace': False}])
def test_reject_malformed_empty_workspace(changes):
    with pytest.raises(ProtocolError):
        validate_context(EMPTY | changes)


def test_sample_requires_confirmed_empty_workspace():
    with mock.patch.object(desktop_hyprland, 'input_identity', return_value=(None, 7)), \
         mock.patch.object(desktop_hyprland, 'get_layout', return_value='en'), \
         mock.patch.object(desktop_hyprland, '_ipc', return_value=json.dumps({'id': 4, 'windows': 0})):
        assert sample_context(desktop_hyprland) == EMPTY


def test_missing_focus_on_occupied_workspace_is_unknown():
    with mock.patch.object(desktop_hyprland, 'input_identity', return_value=(None, 7)), \
         mock.patch.object(desktop_hyprland, 'get_layout', return_value='en'), \
         mock.patch.object(desktop_hyprland, '_ipc', return_value=json.dumps({'id': 3, 'windows': 1})):
        assert sample_context(desktop_hyprland) is None


@pytest.mark.parametrize('transition', ['lock', 'disconnect', 'unknown', 'disable', 'suspend'])
def test_empty_workspace_retains_shutdown_protections(transition):
    worker = _Worker()
    controller = Controller(worker)
    controller.connect()
    controller.set_session_allowed(True)
    controller.update(_message(EMPTY))
    assert worker.running
    if transition == 'lock':
        controller.set_session_allowed(False)
    elif transition == 'disconnect':
        controller.disconnect()
    elif transition == 'unknown':
        controller.update(_message(None))
    elif transition == 'disable':
        controller.update(_message(EMPTY, settings={'enabled': False}))
    else:
        controller.update(_message(EMPTY, suspend=True))
    assert not worker.running


def test_return_to_app_restores_correction_context():
    desktop = ServiceDesktop()
    desktop.update(EMPTY)
    desktop.update(APP_CONTEXT)
    context = read_context(desktop.input_identity, desktop.get_layout)
    assert context.window == APP_CONTEXT['window']


def test_empty_workspace_focus_race_is_rejected():
    with mock.patch.object(desktop_hyprland, 'input_identity', side_effect=[(None, 7), ('0xab', 8)]), \
         mock.patch.object(desktop_hyprland, 'get_layout', return_value='en'), \
         mock.patch.object(desktop_hyprland, '_ipc', return_value=json.dumps({'id': 4, 'windows': 0})):
        assert desktop_hyprland.empty_workspace_context() is None
