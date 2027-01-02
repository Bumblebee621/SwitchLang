"""Property-based & stateful oracle tests for SwitchLang using Hypothesis."""

import os
from unittest import mock

from hypothesis import HealthCheck, given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

from core import keymap, os_linux, service_protocol, updater
from core.engine import (
    NAVIGATION_VKS,
    TypingPipeline,
    VK_BACK,
    VK_CAPITAL,
    VK_RETURN,
    VK_SHIFT,
    VK_SPACE,
    VK_TAB,
)
from core.input_service import Controller

settings.register_profile('nix', deadline=None, derandomize=True, database=None)
if os.environ.get('HYPOTHESIS_PROFILE'):
    settings.load_profile(os.environ['HYPOTHESIS_PROFILE'])


MAPPED_VKS = sorted(keymap.VK_TO_CHARS.keys())
DIGIT_VKS = list(range(0x30, 0x3A))
SHIFTED_UNMAPPED_VKS = list(range(0x32, 0x39))  # Shift+2..8 -> @#$%^&*
PUNCT_DELIM_VKS = sorted(keymap.SHIFTED_DELIMITER_VKS.keys())
NAV_VKS = sorted(NAVIGATION_VKS)


class _ControllableEngine:
    def __init__(self):
        self.model_mode = 'standard'
        self.next_decision = (False, 0.0, False, False)

    def evaluate(self, s_active, s_shadow, delta,
                 current_layout='en', on_delimiter=False, mode=None, evidence=0.0):
        if len(s_active) < 2:
            return False, 0.0, False, True
        return self.next_decision


class ScreenTypingOracle(RuleBasedStateMachine):
    """Independent simulated text-editor screen oracle for TypingPipeline.

    Tracks visible screen characters, per-keystroke shadows, and per-word letter
    shift history independently of TypingPipeline internals so bugs in either
    erase-length math, buffer swaps, or all-Shift suppression are caught.
    """

    @initialize(layout=st.sampled_from(['en', 'he']), caps=st.booleans())
    def init_state(self, layout, caps):
        self.engine = _ControllableEngine()
        self.pipeline = TypingPipeline(engine=self.engine, baseline_delta=6.0, alpha=0.1)
        self.layout = layout
        self.caps_lock = caps
        self.screen = []  # list of (shown_char, shadow_char_or_None)
        self.safe_start = 0
        # Independent word/delimiter stacks mirroring screen for all-Shift tracking
        self.cur_word_len = 0
        self.cur_word_letter_shifts = []  # list of (offset_in_word, shift_bool)
        self.word_history = []  # list of (word_len, letter_shifts, delim_len)

    def _clear_oracle_word_tracking(self):
        self.cur_word_len = 0
        self.cur_word_letter_shifts.clear()
        self.word_history.clear()

    def _oracle_is_all_shift_he(self):
        return (
            self.layout == 'he'
            and not self.caps_lock
            and bool(self.cur_word_letter_shifts)
            and all(sh for _, sh in self.cur_word_letter_shifts)
        )

    def _screen_and_shadow_for_mapped(self, vk, shift):
        en_ch, he_ch = keymap.get_both_chars(vk, shift, self.caps_lock)
        is_alpha = 0x41 <= vk <= 0x5A
        if self.layout == 'he' and self.caps_lock:
            return (en_ch if is_alpha else he_ch), he_ch
        if self.layout == 'en':
            return en_ch, he_ch
        return he_ch, en_ch

    def _apply_decision(self, decision, shown_if_unblocked, shadow_if_unblocked,
                        is_enter=False, is_delimiter=False, is_all_shift_he_delim=False):
        if decision.invalidated:
            self.safe_start = len(self.screen)
            self._clear_oracle_word_tracking()
            return

        if not decision.block:
            if shown_if_unblocked is not None:
                self.screen.append((shown_if_unblocked, shadow_if_unblocked))
            if is_enter or is_all_shift_he_delim or shadow_if_unblocked is None:
                self.safe_start = len(self.screen)
                self._clear_oracle_word_tracking()
            elif is_delimiter:
                if self.cur_word_len > 0:
                    self.word_history.append(
                        (self.cur_word_len, tuple(self.cur_word_letter_shifts), 1)
                    )
                    self.cur_word_len = 0
                    self.cur_word_letter_shifts.clear()
                elif self.word_history:
                    wlen, shifts, dlen = self.word_history[-1]
                    self.word_history[-1] = (wlen, shifts, dlen + 1)
            return

        plan = decision.plan
        assert plan is not None

        available = len(self.screen) - self.safe_start
        assert 0 <= plan.erase_len <= available, (
            f'Over-erase: erase_len={plan.erase_len} > available={available}, plan={plan}'
        )
        assert '\n' not in plan.inject_text, f'Raw newline in inject_text: {plan}'
        if plan.target_layout == 'he' and self.caps_lock:
            assert plan.fix_caps is True, f'Missing fix_caps when targeting HE with Caps ON: {plan}'

        erased = self.screen[len(self.screen) - plan.erase_len:] if plan.erase_len else []
        if plan.erase_len:
            del self.screen[len(self.screen) - plan.erase_len:]

        expected_pairs = []
        for shown, sh in erased:
            assert sh is not None, f'Erased unmapped/barrier char {shown!r}: plan={plan}'
            expected_pairs.append((shown, sh))
        if shadow_if_unblocked is not None:
            expected_pairs.append((shown_if_unblocked, shadow_if_unblocked))

        expected_full = ''.join(sh for _, sh in expected_pairs)
        injected_full = plan.inject_text + ('\n' if plan.send_enter else '')
        assert injected_full == expected_full, (
            f'Text corruption: injected={injected_full!r} != expected={expected_full!r}, plan={plan}'
        )

        if plan.fix_caps:
            assert self.caps_lock is True
            assert plan.target_layout == 'he'
            self.caps_lock = False
        self.layout = plan.target_layout

        if is_delimiter or plan.send_enter:
            for ch in injected_full:
                self.screen.append((ch, None))
            self.safe_start = len(self.screen)
            self._clear_oracle_word_tracking()
        else:
            # Mid-word switch: compute post-switch shadows independently from oracle pairs.
            cur_len = self.cur_word_len
            prefix_len = len(expected_pairs) - cur_len
            assert prefix_len >= 0
            for _shown, sh in expected_pairs[:prefix_len]:
                self.screen.append((sh, None))
            self.safe_start = len(self.screen)
            for shown, sh in expected_pairs[prefix_len:]:
                # After fix_caps turns Caps Lock off in Hebrew, reverse shadow is lowercase EN.
                new_shadow = keymap.shadow(sh, 'he_to_en') if plan.fix_caps else shown
                self.screen.append((sh, new_shadow))
            self.word_history.clear()
            self.cur_word_letter_shifts = [(i, False) for i in range(cur_len)]

    @rule(
        vk=st.sampled_from(MAPPED_VKS),
        shift=st.booleans(),
        decision_kind=st.sampled_from(['normal', 'ambiguous', 'collision', 'switch', 'fast_switch']),
    )
    def press_mapped_key(self, vk, shift, decision_kind):
        self.engine.next_decision = {
            'normal': (False, -2.0, False, False),
            'ambiguous': (False, 1.5, False, True),
            'collision': (False, 5.0, True, False),
            'switch': (True, 7.0, False, False),
            'fast_switch': (True, 20.0, False, False),
        }[decision_kind]

        shown, shad = self._screen_and_shadow_for_mapped(vk, shift)
        if 0x41 <= vk <= 0x5A:
            self.cur_word_letter_shifts.append((self.cur_word_len, shift))
        self.cur_word_len += 1

        if shift:
            self.pipeline.on_key(VK_SHIFT, True, layout=self.layout, caps_lock=self.caps_lock)
        dec = self.pipeline.on_key(vk, True, layout=self.layout, caps_lock=self.caps_lock)
        if shift:
            self.pipeline.on_key(VK_SHIFT, False, layout=self.layout, caps_lock=self.caps_lock)

        self._apply_decision(dec, shown, shad)

    @rule(
        vk=st.sampled_from([VK_SPACE, VK_RETURN]),
        shift=st.booleans(),
        decision_kind=st.sampled_from(['normal', 'ambiguous', 'collision', 'switch']),
    )
    def press_space_or_enter(self, vk, shift, decision_kind):
        self.engine.next_decision = {
            'normal': (False, -2.0, False, False),
            'ambiguous': (False, 1.5, False, True),
            'collision': (False, 5.0, True, False),
            'switch': (True, 10.0, False, False),
        }[decision_kind]

        delim = ' ' if vk == VK_SPACE else '\n'
        was_all_shift_he = self._oracle_is_all_shift_he()

        if shift:
            self.pipeline.on_key(VK_SHIFT, True, layout=self.layout, caps_lock=self.caps_lock)
        dec = self.pipeline.on_key(vk, True, layout=self.layout, caps_lock=self.caps_lock)
        if shift:
            self.pipeline.on_key(VK_SHIFT, False, layout=self.layout, caps_lock=self.caps_lock)

        if was_all_shift_he:
            assert dec.block is False, 'All-Shift Hebrew word must never trigger a switch'
        if vk == VK_RETURN and dec.block and dec.plan:
            assert dec.plan.send_enter is True
            assert dec.plan.enter_shift is shift

        self._apply_decision(
            dec,
            delim,
            None if was_all_shift_he else delim,
            is_enter=(vk == VK_RETURN),
            is_delimiter=True,
            is_all_shift_he_delim=was_all_shift_he,
        )

    @rule(
        vk=st.sampled_from(PUNCT_DELIM_VKS),
        decision_kind=st.sampled_from(['normal', 'ambiguous', 'collision', 'switch']),
    )
    def press_shifted_punct_delimiter(self, vk, decision_kind):
        self.engine.next_decision = {
            'normal': (False, -2.0, False, False),
            'ambiguous': (False, 1.5, False, True),
            'collision': (False, 5.0, True, False),
            'switch': (True, 10.0, False, False),
        }[decision_kind]

        en_d, he_d = keymap.SHIFTED_DELIMITER_VKS[vk]
        target = 'he' if (self.layout == 'en' or (self.layout == 'he' and self.caps_lock)) else 'en'
        shown = en_d if self.layout == 'en' else he_d
        shad = he_d if target == 'he' else en_d
        was_all_shift_he = self._oracle_is_all_shift_he()

        self.pipeline.on_key(VK_SHIFT, True, layout=self.layout, caps_lock=self.caps_lock)
        dec = self.pipeline.on_key(vk, True, layout=self.layout, caps_lock=self.caps_lock)
        self.pipeline.on_key(VK_SHIFT, False, layout=self.layout, caps_lock=self.caps_lock)

        if was_all_shift_he:
            assert dec.block is False, 'All-Shift Hebrew word must never trigger a switch'

        self._apply_decision(
            dec,
            shown,
            None if was_all_shift_he else shad,
            is_delimiter=True,
            is_all_shift_he_delim=was_all_shift_he,
        )

    @rule(
        vk=st.sampled_from(DIGIT_VKS + SHIFTED_UNMAPPED_VKS + [0x2E, 0x1B]),
        shifted=st.booleans(),
    )
    def press_unmapped_key(self, vk, shifted):
        if shifted and vk in keymap.SHIFTED_DELIMITER_VKS:
            shifted = False
        if shifted:
            self.pipeline.on_key(VK_SHIFT, True, layout=self.layout, caps_lock=self.caps_lock)
        dec = self.pipeline.on_key(vk, True, layout=self.layout, caps_lock=self.caps_lock)
        if shifted:
            self.pipeline.on_key(VK_SHIFT, False, layout=self.layout, caps_lock=self.caps_lock)
        assert not dec.block
        ch = chr(vk) if 0x30 <= vk <= 0x39 else None
        self._apply_decision(dec, ch, None)

    @rule()
    def press_backspace(self):
        dec = self.pipeline.on_key(VK_BACK, True, layout=self.layout, caps_lock=self.caps_lock)
        assert not dec.block
        if self.screen:
            self.screen.pop()
            if self.safe_start > len(self.screen):
                self.safe_start = len(self.screen)
        if self.cur_word_len > 0:
            self.cur_word_len -= 1
            while self.cur_word_letter_shifts and self.cur_word_letter_shifts[-1][0] >= self.cur_word_len:
                self.cur_word_letter_shifts.pop()
        elif self.word_history:
            wlen, shifts, dlen = self.word_history[-1]
            if dlen > 1:
                self.word_history[-1] = (wlen, shifts, dlen - 1)
            else:
                self.word_history.pop()
                self.cur_word_len = wlen
                self.cur_word_letter_shifts = list(shifts)

    @rule(vk=st.sampled_from(NAV_VKS + [VK_TAB]))
    def press_navigation(self, vk):
        dec = self.pipeline.on_key(vk, True, layout=self.layout, caps_lock=self.caps_lock)
        assert dec.invalidated
        self.safe_start = len(self.screen)
        self._clear_oracle_word_tracking()

    @rule()
    def toggle_caps(self):
        dec = self.pipeline.on_key(VK_CAPITAL, True, layout=self.layout, caps_lock=self.caps_lock)
        assert dec.invalidated
        self.caps_lock = not self.caps_lock
        self.safe_start = len(self.screen)
        self._clear_oracle_word_tracking()

    @invariant()
    def pipeline_internal_consistency(self):
        assert len(self.pipeline.buffer_active) == len(self.pipeline.buffer_shadow)
        assert len(self.pipeline.buffer_active) == self.cur_word_len


ScreenTypingOracle.TestCase.settings = settings(
    max_examples=75, stateful_step_count=30, deadline=None
)
TestScreenTypingOracle = ScreenTypingOracle.TestCase


# ── Keymap & Linux evdev injection round-trip ──────────────────────────────

@given(
    vk=st.sampled_from(MAPPED_VKS + [VK_SPACE, VK_RETURN, VK_TAB]),
    shift=st.booleans(),
    caps=st.booleans(),
    layout=st.sampled_from(['en', 'he']),
)
@settings(deadline=None)
def test_keymap_and_linux_events_roundtrip_all_vks(vk, shift, caps, layout):
    ch = keymap.vk_to_char(vk, shift, layout=layout, caps_lock=caps)
    assert ch is not None
    table = keymap.CHAR_TO_VK_EN if layout == 'en' else keymap.CHAR_TO_VK_HE
    rev_vk, rev_shift = table[ch]
    assert keymap.vk_to_char(rev_vk, rev_shift, layout=layout, caps_lock=False) == ch
    events = list(os_linux._key_events(ch, layout))
    assert len(events) == 1
    ev_code, ev_shift = events[0]
    assert keymap.vk_to_char(os_linux._EVDEV_TO_VK[ev_code], ev_shift, layout=layout, caps_lock=False) == ch


@given(
    vk=st.sampled_from(PUNCT_DELIM_VKS),
    layout=st.sampled_from(['en', 'he']),
)
@settings(deadline=None)
def test_shifted_punctuation_delimiters_roundtrip_through_linux_events(vk, layout):
    ch = keymap.vk_to_char(vk, shifted=True, layout=layout, caps_lock=False)
    assert ch in ('!', '(', ')')
    events = list(os_linux._key_events(ch, layout))
    assert len(events) == 1
    ev_code, ev_shift = events[0]
    assert keymap.vk_to_char(os_linux._EVDEV_TO_VK[ev_code], ev_shift, layout=layout, caps_lock=False) == ch


# ── Service protocol & Controller fuzzing ──────────────────────────────────

@given(raw=st.binary(min_size=0, max_size=2048))
@settings(max_examples=200, deadline=None)
def test_decode_message_only_raises_protocol_error(raw):
    try:
        service_protocol.decode_message(raw)
    except service_protocol.ProtocolError:
        pass


_JSON_VALUES = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(min_value=-10**18, max_value=10**18)
    | st.floats(allow_nan=True, allow_infinity=True)
    | st.text(max_size=120),
    lambda children: st.lists(children, max_size=6)
    | st.dictionaries(st.text(max_size=20), children, max_size=6),
    max_leaves=15,
)


@given(payload=_JSON_VALUES)
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_protocol_validators_never_crash_on_arbitrary_json(payload):
    for fn in (
        service_protocol.validate_context,
        service_protocol.validate_settings,
        service_protocol.validate_update,
        service_protocol.validate_response,
        service_protocol.project_settings,
    ):
        try:
            fn(payload)
        except service_protocol.ProtocolError:
            pass


_SAFE_APP_NAME = st.text(
    alphabet=st.characters(min_codepoint=33, max_codepoint=126, blacklist_characters='/\\'),
    min_size=1,
    max_size=30,
)
_VALID_SETTINGS = st.fixed_dictionaries(
    {},
    optional={
        'enabled': st.booleans(),
        'debug_mode': st.booleans(),
        'idle_timeout_seconds': st.floats(min_value=0.1, max_value=3600.0, allow_nan=False, allow_infinity=False),
        'baseline_delta': st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        'sensitivity_alpha': st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        'model_mode': st.sampled_from(['standard', 'smart', 'technical']),
        'suspend_keybind_vks': st.lists(st.integers(min_value=1, max_value=255), max_size=4),
        'suspend_duration_sec': st.integers(min_value=1, max_value=86400),
        'suspend_switch_layout': st.booleans(),
        'blacklist': st.lists(_SAFE_APP_NAME, max_size=10),
        'tech_apps': st.lists(_SAFE_APP_NAME, max_size=10),
    },
)


@given(
    settings_dict=_VALID_SETTINGS,
    layout=st.sampled_from(['en', 'he']),
    focus=st.integers(min_value=0, max_value=10**6),
    suspend=st.one_of(st.none(), st.booleans()),
)
@settings(max_examples=150, deadline=None)
def test_protocol_valid_updates_roundtrip_and_force_debug_mode_false(
    settings_dict, layout, focus, suspend
):
    msg = {
        'version': 1,
        'op': 'update',
        'context': {'window': 'win-1', 'focus': focus, 'layout': layout, 'exe': 'firefox'},
        'settings': settings_dict,
    }
    if suspend is not None:
        msg['suspend'] = suspend

    validated = service_protocol.validate_update(msg)
    assert validated['settings'].get('debug_mode', False) is False
    raw = service_protocol.encode_message(validated)
    assert service_protocol.decode_message(raw) == validated


class _FakeWorkerHandle:
    def __init__(self):
        self.running = False
        self.process = None
        self.layout_req = None
        self.enabled = True

    def start(self, update):
        self.running = True
        self.process = mock.Mock(exitcode=None)
        self.enabled = update['settings']['enabled']

    def update(self, update):
        self.enabled = update['settings']['enabled']

    def stop(self):
        self.running = False
        self.process = None
        self.layout_req = None

    def status(self):
        res = {
            'version': 1,
            'enabled': self.enabled,
            'suspended': False,
            'active': True,
            'status': 'ready',
        }
        if self.layout_req is not None:
            res['layout_request'] = dict(self.layout_req)
        return res


class ControllerStateMachine(RuleBasedStateMachine):
    @initialize()
    def init_state(self):
        self.now = [100.0]
        self.worker = _FakeWorkerHandle()
        self.ctrl = Controller(self.worker, clock=lambda: self.now[0])
        self.session_allowed = False
        self.connected = False

    @rule()
    def connect(self):
        self.ctrl.connect()
        self.connected = True

    @rule()
    def disconnect(self):
        self.ctrl.disconnect()
        self.connected = False

    @rule(allowed=st.booleans())
    def set_session_allowed(self, allowed):
        self.ctrl.set_session_allowed(allowed)
        self.session_allowed = allowed

    @rule(dt=st.floats(min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False))
    def advance_clock_and_tick(self, dt):
        self.now[0] += dt
        self.ctrl.tick()

    @precondition(lambda self: self.worker.running)
    @rule()
    def crash_worker(self):
        self.worker.running = False
        self.worker.process = mock.Mock(exitcode=1)

    @precondition(lambda self: self.worker.running)
    @rule(
        req_id=st.integers(min_value=1, max_value=10),
        target_layout=st.sampled_from(['en', 'he']),
        expired=st.booleans(),
    )
    def inject_layout_request(self, req_id, target_layout, expired):
        self.worker.layout_req = {
            'id': req_id,
            'target': target_layout,
            'window': 'win-1',
            'focus': 1,
            'expires_at': self.now[0] - 1.0 if expired else self.now[0] + 5.0,
        }

    @precondition(lambda self: self.connected)
    @rule(
        has_ctx=st.booleans(),
        empty_ws=st.booleans(),
        layout=st.sampled_from(['en', 'he']),
        focus=st.integers(min_value=0, max_value=5),
        include_settings=st.booleans(),
        enabled=st.booleans(),
        suspend=st.one_of(st.none(), st.booleans()),
    )
    def send_update(self, has_ctx, empty_ws, layout, focus, include_settings, enabled, suspend):
        if not has_ctx:
            ctx = None
        elif empty_ws:
            ctx = {'window': None, 'focus': focus, 'layout': layout, 'exe': '', 'empty_workspace': True}
        else:
            ctx = {'window': f'win-{focus}', 'focus': focus, 'layout': layout, 'exe': 'firefox'}
        msg = {'version': 1, 'op': 'update', 'context': ctx}
        if include_settings:
            msg['settings'] = {'enabled': enabled}
        if suspend is not None:
            msg['suspend'] = suspend

        resp = self.ctrl.update(msg)
        service_protocol.validate_response(resp)
        assert service_protocol.decode_message(service_protocol.encode_message(resp)) == resp
        if not self.session_allowed:
            assert not self.worker.running
            assert resp['active'] is False
            assert 'layout_request' not in resp
        if 'layout_request' in resp:
            assert resp['layout_request']['expires_at'] > self.now[0]

    @invariant()
    def security_invariants(self):
        if not self.session_allowed or not self.connected:
            assert not self.worker.running


ControllerStateMachine.TestCase.settings = settings(
    max_examples=50, stateful_step_count=25, deadline=None
)
TestControllerStateMachine = ControllerStateMachine.TestCase


# ── Updater semver invariants ──────────────────────────────────────────────

_SEMVER = st.lists(st.integers(min_value=0, max_value=20), min_size=1, max_size=4).map(
    lambda xs: '.'.join(map(str, xs))
)


@given(a=_SEMVER, b=_SEMVER, c=_SEMVER)
@settings(max_examples=200, deadline=None)
def test_updater_semver_strict_weak_order(a, b, c):
    assert updater._is_version_higher(a, a) is False
    ab = updater._is_version_higher(a, b)
    bc = updater._is_version_higher(b, c)
    ac = updater._is_version_higher(a, c)
    if ab and bc:
        assert ac
    assert not (ab and updater._is_version_higher(b, a))
