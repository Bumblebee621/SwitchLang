"""Desktop metadata bridge with bounded lifetime and acknowledged layout changes."""

import secrets
import threading
import time

CONTEXT_MAX_AGE = 0.5
LAYOUT_TIMEOUT = 0.5


class ServiceDesktop:
    __name__ = 'core.service_desktop'

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._condition = threading.Condition()
        self._context = None
        self._received = 0.0
        self._pending = None
        self._acknowledged = False
        self._sequence = secrets.randbits(40) << 12
        self._connected = True

    def update(self, context, acknowledgement=None):
        with self._condition:
            self._context = context
            self._received = self._clock()
            if self._pending:
                expected = (self._pending['window'], self._pending['focus'])
                identity = (context['window'], context['focus']) if context else None
                if identity != expected:
                    self._pending = None
                elif acknowledgement and acknowledgement['id'] == self._pending['id']:
                    if acknowledgement['ok']:
                        self._acknowledged = True
                    else:
                        self._pending = None
            self._condition.notify_all()

    def context(self):
        with self._condition:
            if not self._connected or self._clock() - self._received > CONTEXT_MAX_AGE:
                return None
            return dict(self._context) if self._context else None

    def input_identity(self):
        context = self.context()
        return (context['window'], context['focus']) if context else (None, None)

    def active_window(self):
        return self.input_identity()[0], 0

    def foreground_exe(self):
        context = self.context()
        return context['exe'].lower() if context else ''

    def get_layout(self):
        context = self.context()
        return context['layout'] if context else 'unknown'

    def prepare(self):
        if self.context() is None:
            raise RuntimeError('Desktop context unavailable')

    def pending_request(self):
        with self._condition:
            return dict(self._pending) if self._pending else None

    def set_layout(self, target):
        if target not in ('en', 'he'):
            raise ValueError('Unsupported layout')
        with self._condition:
            context = self.context()
            if not context or context.get('empty_workspace') or self._pending:
                raise RuntimeError('Desktop context unavailable')
            self._sequence += 1
            deadline = self._clock() + LAYOUT_TIMEOUT
            request = {'id': self._sequence, 'target': target,
                       'window': context['window'], 'focus': context['focus'],
                       'expires_at': deadline}
            self._pending = request
            self._acknowledged = False
            try:
                while self._pending == request:
                    current = self.context()
                    if not current:
                        break
                    if self._acknowledged and current['layout'] == target:
                        return
                    remaining = deadline - self._clock()
                    if remaining <= 0:
                        break
                    self._condition.wait(min(remaining, 0.05))
                raise TimeoutError('Desktop layout change was not confirmed')
            finally:
                if self._pending == request:
                    self._pending = None
                self._condition.notify_all()

    def stop_context_tracking(self):
        self.disconnect()

    def disconnect(self):
        with self._condition:
            self._connected = False
            self._context = None
            self._pending = None
            self._condition.notify_all()
