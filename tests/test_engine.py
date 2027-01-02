"""Tests for core.engine threshold decay, evaluation engine, and typing pipeline."""

import json

import marisa_trie
import pytest

from core.engine import (
    EvaluationEngine,
    ThresholdDecay,
    TypingPipeline,
    VK_BACK,
    VK_CAPITAL,
    VK_RETURN,
    VK_SHIFT,
    VK_SPACE,
)
from core.keymap import CHAR_TO_VK_EN, CHAR_TO_VK_HE
from core.quadgram import QuadgramModel


class _FakeModel:
    """In-memory scorer returning configured scores per string."""

    def __init__(self, scores=None, default=-10.0):
        self.scores = dict(scores or {})
        self.default = default
        self.calls = []

    def score(self, text):
        self.calls.append(text)
        return self.scores.get(text, self.default)


def _write_quadgram_model(directory, stem, words, vocab_size=32):
    """Build a real small QuadgramModel from word samples with ' word ' padding."""
    counts = {}
    for word, weight in words.items():
        padded = f' {word.lower()} '
        for i in range(len(padded) - 1):
            bg = padded[i:i + 2]
            counts[bg] = counts.get(bg, 0) + weight
            if i < len(padded) - 2:
                tg = padded[i:i + 3]
                counts[tg] = counts.get(tg, 0) + weight
            if i < len(padded) - 3:
                qg = padded[i:i + 4]
                counts[qg] = counts.get(qg, 0) + weight

    trie = marisa_trie.RecordTrie('<I', [(ng, (c,)) for ng, c in counts.items()])
    marisa_path = directory / f'{stem}.marisa'
    trie.save(str(marisa_path))

    total_bigrams = sum(c for ng, c in counts.items() if len(ng) == 2)
    bigram_first_totals = {}
    for ng, c in counts.items():
        if len(ng) == 2:
            bigram_first_totals[ng[0]] = bigram_first_totals.get(ng[0], 0) + c

    meta = {
        'vocab_size': vocab_size,
        'total_bigrams': total_bigrams,
        'bigram_first_totals': bigram_first_totals,
    }
    (directory / f'{stem}.meta.json').write_text(json.dumps(meta), encoding='utf-8')
    return QuadgramModel(str(marisa_path))


def _vk_en(ch):
    vk, _ = CHAR_TO_VK_EN[ch]
    return vk


def _vk_he(ch):
    vk, _ = CHAR_TO_VK_HE[ch]
    return vk


def _type_word(pipeline, text, layout='en', caps_lock=False):
    """Feed each character of *text* as a key-down event; return decisions list."""
    vk_for = _vk_en if layout == 'en' else _vk_he
    return [
        pipeline.process_key(vk_for(ch), layout=layout, caps_lock=caps_lock)
        for ch in text
    ]


# ── ThresholdDecay ──────────────────────────────────────────────────────────

def test_threshold_decay_grows_polynomially():
    decay = ThresholdDecay(baseline_delta=6.0, alpha=0.5, p=2.0)

    assert decay.delta == pytest.approx(6.0)

    decay.on_word_complete()
    assert decay.delta == pytest.approx(6.0 + 0.5 * (1 ** 2.0))

    decay.on_word_complete()
    assert decay.delta == pytest.approx(6.0 + 0.5 * (2 ** 2.0))

    decay.on_word_complete()
    assert decay.delta == pytest.approx(6.0 + 0.5 * (3 ** 2.0))


def test_threshold_decay_reset_restores_baseline():
    decay = ThresholdDecay(baseline_delta=5.0, alpha=0.25, p=2.0)
    decay.on_word_complete()
    decay.on_word_complete()

    decay.reset(reason='test')

    assert decay.delta == pytest.approx(5.0)


def test_threshold_decay_update_config_updates_and_resets():
    decay = ThresholdDecay(baseline_delta=6.0, alpha=0.1, p=2.0)
    decay.on_word_complete()
    decay.on_word_complete()

    decay.update_config(baseline_delta=4.0, alpha=0.5, p=3.0)
    assert decay.delta == pytest.approx(4.0)

    decay.on_word_complete()
    decay.on_word_complete()
    assert decay.delta == pytest.approx(4.0 + 0.5 * (2 ** 3.0))


# ── EvaluationEngine ────────────────────────────────────────────────────────

def test_evaluation_engine_short_circuit_under_two_chars():
    en_model = _FakeModel(default=-10.0)
    he_model = _FakeModel(default=0.0)
    engine = EvaluationEngine(en_model, he_model)

    should_switch, diff, is_colliding, is_ambiguous = engine.evaluate('a', 'ש', delta=1.0)

    assert (should_switch, diff, is_colliding, is_ambiguous) == (False, 0.0, False, True)
    assert en_model.calls == []
    assert he_model.calls == []


def test_evaluation_engine_collision_case_insensitive_blocks_switch_and_not_ambiguous(tmp_path):
    collisions_path = tmp_path / 'collisions.json'
    collisions_path.write_text(json.dumps(['abc', 'שלום']), encoding='utf-8')
    en_model = _FakeModel(default=-10.0)
    he_model = _FakeModel(default=0.0)
    engine = EvaluationEngine(en_model, he_model, collisions_path=str(collisions_path))

    switch_active, diff_active, coll_active, amb_active = engine.evaluate(
        'AbC', 'שדג', delta=1.0, current_layout='en'
    )
    switch_shadow, diff_shadow, coll_shadow, amb_shadow = engine.evaluate(
        'akuo', 'שלום', delta=1.0, current_layout='en'
    )

    assert (switch_active, coll_active, amb_active) == (False, True, False)
    assert diff_active == pytest.approx(10.0)
    assert (switch_shadow, coll_shadow, amb_shadow) == (False, True, False)
    assert diff_shadow == pytest.approx(10.0)


def test_evaluation_engine_technical_mode_uses_max_of_std_and_so():
    en_std = _FakeModel({' abc': -8.0})
    en_so = _FakeModel({' abc': -2.0})
    he_model = _FakeModel({' שדג': -1.0})
    engine = EvaluationEngine(en_std, he_model, en_so_model=en_so, model_mode='technical')

    should_switch, diff, _, is_ambiguous = engine.evaluate(
        'abc', 'שדג', delta=3.0, current_layout='en'
    )

    assert should_switch is False
    assert is_ambiguous is True
    assert diff == pytest.approx((-1.0) - max(-8.0, -2.0))


def test_evaluation_engine_standard_mode_ignores_so_model():
    en_std = _FakeModel({' abc': -8.0})
    en_so = _FakeModel({' abc': -2.0})
    he_model = _FakeModel({' שדג': -1.0})
    engine = EvaluationEngine(en_std, he_model, en_so_model=en_so, model_mode='standard')

    should_switch, diff, _, _ = engine.evaluate(
        'abc', 'שדג', delta=3.0, current_layout='en'
    )

    assert should_switch is True
    assert diff == pytest.approx((-1.0) - (-8.0))
    assert en_so.calls == []


def test_evaluation_engine_technical_mode_without_so_falls_back_to_std():
    en_std = _FakeModel({' abc': -8.0})
    he_model = _FakeModel({' שדג': -1.0})
    engine = EvaluationEngine(en_std, he_model, en_so_model=None, model_mode='technical')

    should_switch, diff, _, _ = engine.evaluate(
        'abc', 'שדג', delta=3.0, current_layout='en'
    )

    assert should_switch is True
    assert diff == pytest.approx(7.0)


def test_evaluation_engine_hebrew_layout_scores_he_as_active_and_en_as_shadow():
    en_model = _FakeModel({' hello': -1.0})
    he_model = _FakeModel({' שלום': -9.0})
    engine = EvaluationEngine(en_model, he_model)

    should_switch, diff, _, _ = engine.evaluate(
        'שלום', 'hello', delta=5.0, current_layout='he'
    )

    assert should_switch is True
    assert diff == pytest.approx(8.0)


def test_evaluation_engine_on_delimiter_pads_trailing_space():
    en_model = _FakeModel(default=-2.0)
    he_model = _FakeModel(default=-1.0)
    engine = EvaluationEngine(en_model, he_model)

    engine.evaluate('abc', 'שדג', delta=5.0, current_layout='en', on_delimiter=True)

    assert en_model.calls == [' abc ']
    assert he_model.calls == [' שדג ']


@pytest.mark.parametrize('mode', ['standard', 'smart', 'technical'])
def test_evaluation_engine_set_model_mode_accepts_valid_modes(mode):
    engine = EvaluationEngine(_FakeModel(), _FakeModel(), model_mode='standard')

    engine.set_model_mode(mode)

    assert engine.model_mode == mode


@pytest.mark.parametrize('invalid_mode', ['invalid', '', 'turbo', None])
def test_evaluation_engine_set_model_mode_ignores_invalid_modes(invalid_mode):
    engine = EvaluationEngine(_FakeModel(), _FakeModel(), model_mode='smart')

    engine.set_model_mode(invalid_mode)

    assert engine.model_mode == 'smart'


# ── TypingPipeline edge cases ───────────────────────────────────────────────

def test_pipeline_consecutive_delimiters_and_backspace_across_them():
    engine = EvaluationEngine(_FakeModel(default=-1.0), _FakeModel(default=-1.0))
    pipeline = TypingPipeline(engine=engine, baseline_delta=6.0)

    _type_word(pipeline, 'hi', layout='en')
    pipeline.process_key(VK_SPACE, layout='en')
    pipeline.process_key(VK_SPACE, layout='en')
    pipeline.process_key(VK_RETURN, layout='en')

    # First two backspaces strip '\n' and the second ' '; word buffer stays empty.
    pipeline.process_key(VK_BACK, layout='en')
    assert pipeline.buffer_active == ''
    assert pipeline.has_pending_text is True

    pipeline.process_key(VK_BACK, layout='en')
    assert pipeline.buffer_active == ''
    assert pipeline.has_pending_text is True

    # Third backspace strips the last delimiter char and reopens 'hi' into the buffer.
    pipeline.process_key(VK_BACK, layout='en')
    assert pipeline.buffer_active == 'hi'


def test_pipeline_retroactive_block_includes_collisions_and_stops_at_normal_word(tmp_path):
    collisions_path = tmp_path / 'collisions.json'
    collisions_path.write_text(json.dumps(['cc']), encoding='utf-8')
    en_scores = {
        ' aa ': -1.0,   # normal word (diff <= 0)
        ' bb ': -3.0,   # ambiguous (diff = +2)
        ' cc ': -10.0,  # colliding (included in block despite blocking its own switch)
        ' ddd': -10.0,  # decisive mid-word trigger
    }
    he_scores = {
        ' שש ': -5.0,
        ' ננ ': -1.0,
        ' בב ': -1.0,
        ' גגג': 0.0,
    }
    engine = EvaluationEngine(
        _FakeModel(en_scores, default=-1.0),
        _FakeModel(he_scores, default=-1.0),
        collisions_path=str(collisions_path),
    )
    pipeline = TypingPipeline(engine=engine, baseline_delta=6.0, alpha=0.0, fast_margin=2.0)

    # Word 1: normal ('aa' -> 'שש', diff = -4 <= 0, stops lookback)
    _type_word(pipeline, 'aa', layout='en')
    pipeline.process_key(VK_SPACE, layout='en')
    # Word 2: ambiguous ('bb' -> 'ננ', diff = +2, >0 and <=delta)
    _type_word(pipeline, 'bb', layout='en')
    pipeline.process_key(VK_SPACE, layout='en')
    # Word 3: colliding ('cc' -> 'בב', included in block despite blocking its own switch)
    _type_word(pipeline, 'cc', layout='en')
    pipeline.process_key(VK_SPACE, layout='en')
    # Word 4: decisive mid-word trigger on 3rd char ('ddd' -> 'גגג')
    decisions = _type_word(pipeline, 'ddd', layout='en')

    plan = decisions[-1].plan
    assert decisions[-1].block is True
    assert plan is not None
    assert plan.is_retroactive is True
    # Block contains ['bb ', 'cc ']; mid-word trigger blocks the 3rd 'd' so erase_len = 2 + 3 + 3 = 8.
    assert plan.erase_len == 8
    assert plan.inject_text == 'ננ בב גגג'
    assert plan.target_layout == 'he'


def test_pipeline_midword_confirmation_resets_on_non_hit():
    en_scores = {
        ' aaa': -8.0,   # hit 1: diff = +7 (> delta=6, <= delta+fast_margin=9.5)
        ' aaab': -1.0,  # non-hit: diff = 0 -> resets confirmation counter
        ' aaabb': -8.0, # hit 1 again after reset -> must NOT switch yet
        ' aaabbb': -8.0,# hit 2 consecutive -> switches now
    }
    he_model = _FakeModel(default=-1.0)
    engine = EvaluationEngine(_FakeModel(en_scores, default=-1.0), he_model)
    pipeline = TypingPipeline(
        engine=engine,
        baseline_delta=6.0,
        alpha=0.0,
        fast_margin=3.5,
        req_confirmations=2,
    )

    decisions = _type_word(pipeline, 'aaabbb', layout='en')

    assert [d.block for d in decisions] == [False, False, False, False, False, True]
    assert decisions[-1].plan is not None
    assert decisions[-1].plan.erase_len == 5


def test_pipeline_midword_all_shift_hebrew_word_is_suppressed():
    en_model = _FakeModel(default=0.0)
    he_model = _FakeModel(default=-10.0)
    engine = EvaluationEngine(en_model, he_model)
    pipeline = TypingPipeline(engine=engine, baseline_delta=2.0, alpha=0.0, fast_margin=0.0)

    pipeline.update_modifier(VK_SHIFT, True)
    decisions = _type_word(pipeline, 'שלם', layout='he', caps_lock=False)
    delimiter_decision = pipeline.process_key(VK_SPACE, layout='he', caps_lock=False)

    assert all(d.block is False and d.plan is None for d in decisions)
    assert delimiter_decision.block is False
    assert delimiter_decision.plan is None
    assert en_model.calls == []
    assert he_model.calls == []


def test_pipeline_midword_hebrew_with_capslock_sets_fix_caps_true():
    en_model = _FakeModel(default=-10.0)
    he_model = _FakeModel(default=0.0)
    engine = EvaluationEngine(en_model, he_model)
    pipeline = TypingPipeline(engine=engine, baseline_delta=4.0, alpha=0.0, fast_margin=2.0)

    # Under Hebrew layout + CapsLock, pressing physical a/k/o keys emits uppercase EN 'AKO'
    # whose shadow is Hebrew 'שלם'.
    decisions = _type_word(pipeline, 'שלם', layout='he', caps_lock=True)

    assert decisions[-1].block is True
    plan = decisions[-1].plan
    assert plan is not None
    assert plan.fix_caps is True
    assert plan.target_layout == 'he'
    assert plan.inject_text == 'שלם'
    assert plan.erase_len == 2


def test_pipeline_unmapped_key_is_ignored_without_mutating_buffer():
    engine = EvaluationEngine(_FakeModel(default=-10.0), _FakeModel(default=0.0))
    pipeline = TypingPipeline(engine=engine, baseline_delta=4.0)

    _type_word(pipeline, 'ab', layout='en')
    decision = pipeline.process_key(0x31, layout='en')  # digit '1' is unmapped

    assert decision.block is False
    assert decision.plan is None
    assert decision.invalidated is False
    assert pipeline.buffer_active == 'ab'


# ── End-to-end integration with real QuadgramModels ─────────────────────────

def test_pipeline_from_models_switches_mistyped_en_to_he_and_he_to_en(tmp_path):
    en_model = _write_quadgram_model(tmp_path, 'en_quadgrams', {'hello': 500, 'world': 500})
    he_model = _write_quadgram_model(tmp_path, 'he_quadgrams', {'שלום': 500, 'עולם': 500})

    # Mistyped Hebrew 'שלום' typed on EN layout produces 'akuo'
    pipeline_en = TypingPipeline.from_models(en_model, he_model, baseline_delta=4.0, alpha=0.0)
    en_decisions = _type_word(pipeline_en, 'akuo', layout='en')
    en_space = pipeline_en.process_key(VK_SPACE, layout='en')
    en_plans = [d.plan for d in (*en_decisions, en_space) if d.plan is not None]

    assert len(en_plans) == 1
    assert en_plans[0].target_layout == 'he'
    assert en_plans[0].inject_text.startswith('שלו')

    # Mistyped English 'hello' typed on HE layout produces 'יקךךם'
    pipeline_he = TypingPipeline.from_models(en_model, he_model, baseline_delta=4.0, alpha=0.0)
    he_decisions = _type_word(pipeline_he, 'יקךךם', layout='he')
    he_space = pipeline_he.process_key(VK_SPACE, layout='he')
    he_plans = [d.plan for d in (*he_decisions, he_space) if d.plan is not None]

    assert len(he_plans) == 1
    assert he_plans[0].target_layout == 'en'
    assert he_plans[0].inject_text.startswith('hel')
