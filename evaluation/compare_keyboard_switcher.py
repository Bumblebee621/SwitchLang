"""Reproducible isolated-word comparison with KeyboardSwitcher's upstream harness.

Requires an external pinned KeyboardSwitcher checkout and ONNX Runtime.
This measures offline detection, not the Windows application's input hooks.
"""

import argparse
import ast
import hashlib
import importlib
import json
import platform
import random
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.sensitivity import SensitivityManager
from evaluation.benchmark import EvaluationHarness

UPSTREAM_REVISION = 'b305b909fd0ae8800a1fcd1c02f43b1541f0717f'


def error_counts(intended, active, predictions):
    if intended == active:
        return sum(p is not None and p != active for p in predictions), 0
    return 0, sum(p != intended for p in predictions)


def sample_words(path, lang, count, seed):
    """Reservoir-sample token occurrences; do not overweight rare distinct words."""
    pattern = re.compile(r'[a-z]{2,20}' if lang == 'en' else r'[א-ת]{2,20}')
    rng, sample, eligible = random.Random(seed), [], 0
    with Path(path).open(encoding='utf-8') as source:
        for line in source:
            for word in line.lower().split():
                if not pattern.fullmatch(word):
                    continue
                eligible += 1
                if len(sample) < count:
                    sample.append(word)
                else:
                    index = rng.randrange(eligible)
                    if index < count:
                        sample[index] = word
    return sample, eligible


def upstream_predictor_factory(module):
    """Expose the upstream nested predictor without rewriting its decisions."""
    tree = ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'evaluate_pair')
    for index, node in enumerate(function.body):
        if isinstance(node, ast.FunctionDef) and node.name == 'predict_best_lang':
            function.body = function.body[:index + 1] + [
                ast.Return(value=ast.Name(id='predict_best_lang', ctx=ast.Load()))]
            break
    else:
        raise ValueError('Upstream predictor structure changed')
    function.name = 'make_predictor'
    namespace = vars(module).copy()
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                 module.__file__, 'exec'), namespace)
    return namespace['make_predictor']


def timing_summary(values_ns):
    ordered = sorted(values_ns)
    return {
        'mean_ms': statistics.mean(values_ns) / 1e6,
        'p50_ms': ordered[len(ordered) // 2] / 1e6,
        'p95_ms': ordered[min(len(ordered) - 1, int(len(ordered) * .95))] / 1e6,
        'p99_ms': ordered[min(len(ordered) - 1, int(len(ordered) * .99))] / 1e6,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--words', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mode', choices=['standard', 'technical'], default='technical')
    args = parser.parse_args()
    if args.words < 1:
        parser.error('--words must be positive')

    import onnxruntime as ort
    ort.disable_telemetry_events()
    model_dir = args.upstream / 'model'
    model_path = model_dir / 'lang_model.onnx'
    digest = hashlib.sha1(b'blob ' + str(model_path.stat().st_size).encode()
                          + b'\0' + model_path.read_bytes()).hexdigest()
    if digest != '03a3d563efd716d14a5dd755b0aa0eb77925eed4':
        raise ValueError('Expected the researched KeyboardSwitcher model revision')
    sys.path.insert(0, str(model_dir))
    languages = importlib.import_module('Languages')
    transitions = importlib.import_module('evaluate_transitions')
    # Disable upstream process-wide memoization: repeated corpus words must
    # exercise real inference during timing, rather than a dictionary lookup.
    transitions.predict_language_with_confidence = (
        languages._predict_language_with_confidence_uncached)
    factory = upstream_predictor_factory(transitions)

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    start = time.perf_counter()
    session = ort.InferenceSession(str(model_path), options,
                                  providers=['CPUExecutionProvider'])
    keyboard_load_ms = (time.perf_counter() - start) * 1000
    dictionary = json.loads((model_dir / 'dictionary.json').read_text())
    model_args = [session, {k: int(v) for k, v in dictionary.items()}, 45]

    start = time.perf_counter()
    switchlang = EvaluationHarness(str(ROOT / 'data'), mode=args.mode)
    switchlang_load_ms = (time.perf_counter() - start) * 1000

    def keyboard(word, intended, active):
        text = languages.convert_text_bidirectional(
            word, transitions.LAYOUTS[intended], transitions.LAYOUTS[active])
        other = 'he' if active == 'en' else 'en'
        # New closure per word prevents the harness's inter-word variant cache
        # from turning the timing into cached-answer speed.
        return factory({}, active, other, model_args)(text, active)

    def current(word, intended, active):
        result = switchlang._simulate_word(
            word, intended, active, SensitivityManager(baseline_delta=6.0), evidence=0.0)
        return ('he' if active == 'en' else 'en') if result.switched else None

    # Characterization check: extracting the predictor must preserve upstream
    # aggregate decisions, including how an unexpected third language is counted.
    fixtures = {'en': ['hello', 'world', 'hi', 'test'],
                'he': ['שלום', 'עולם', 'אח', 'בדיקה']}
    for active, target in [('en', 'he'), ('he', 'en')]:
        expected = transitions.evaluate_pair(fixtures, active, target, model_args)
        actual = (sum(keyboard(w, target, active) == target for w in fixtures[target]),
                  len(fixtures[target]),
                  sum(keyboard(w, active, active) == target for w in fixtures[active]),
                  len(fixtures[active]))
        assert actual == expected, (actual, expected)

    samples, provenance = {}, {}
    for lang in ('en', 'he'):
        path = ROOT / 'data' / 'corpus_ab' / 'test' / f'{lang}_v2.txt'
        samples[lang], eligible = sample_words(path, lang, args.words, args.seed)
        if len(samples[lang]) != args.words:
            raise ValueError(f'Not enough eligible {lang} words')
        provenance[lang] = {'path': str(path), 'eligible_tokens': eligible,
                            'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                            'sample_sha256': hashlib.sha256(
                                json.dumps(samples[lang], ensure_ascii=False).encode()).hexdigest()}
        print(f'Sampled {args.words:,} {lang} token occurrences from {eligible:,}', flush=True)

    results = {'upstream_revision': UPSTREAM_REVISION, 'upstream_blob': digest,
               'python': sys.version, 'platform': platform.platform(),
               'onnxruntime': ort.__version__, 'threads': 1, 'seed': args.seed,
               'switchlang_mode': args.mode, 'delta': 6.0, 'confirmations': 2,
               'provenance': provenance, 'rows': [],
               'model_load_ms': {'KeyboardSwitcher': keyboard_load_ms,
                                 'SwitchLang': switchlang_load_ms}}
    for app, detect in [('SwitchLang', current), ('KeyboardSwitcher', keyboard)]:
        for lang in ('en', 'he'):
            for wrong in (False, True):
                active = ('he' if lang == 'en' else 'en') if wrong else lang
                for word in samples[lang][:30]:
                    detect(word, lang, active)
                times, predictions, errors = [], [], []
                for index, word in enumerate(samples[lang], 1):
                    start = time.perf_counter_ns()
                    prediction = detect(word, lang, active)
                    times.append(time.perf_counter_ns() - start)
                    predictions.append(prediction)
                    if ((wrong and prediction != lang) or
                            (not wrong and prediction is not None and prediction != active)):
                        if len(errors) < 15:
                            errors.append({'word': word, 'prediction': prediction})
                    if index % 2000 == 0:
                        print(f'{app} {lang} {"FN" if wrong else "FP"}: {index}', flush=True)
                fp, fn = error_counts(lang, active, predictions)
                rows_by_length = {}
                for length in ('2', '3-4', '5+'):
                    subset = [p for w, p in zip(samples[lang], predictions)
                              if ('2' if len(w) == 2 else '3-4' if len(w) <= 4 else '5+') == length]
                    fpl, fnl = error_counts(lang, active, subset)
                    rows_by_length[length] = {'words': len(subset), 'fp': fpl, 'fn': fnl}
                row = {'app': app, 'intended': lang, 'active': active,
                       'test': 'FN' if wrong else 'FP', 'words': len(predictions),
                       'fp': fp, 'fn': fn, 'error_percent': (fp + fn) / len(predictions) * 100,
                       'third_language': sum(p == 'ru' for p in predictions),
                       'seconds': sum(times) / 1e9, 'timing': timing_summary(times),
                       'by_length': rows_by_length, 'error_examples': errors}
                results['rows'].append(row)
                print(json.dumps({k: v for k, v in row.items()
                                  if k not in ('error_examples', 'by_length')}), flush=True)
    results['diagnostics'] = {
        app: {f'{lang}:{word}': detect(word, lang, 'en' if lang == 'he' else 'he')
              for lang, word in [('he', 'אח'), ('he', 'שלום'), ('en', 'hello'), ('en', 'tj')]}
        for app, detect in [('SwitchLang', current), ('KeyboardSwitcher', keyboard)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    args.output.with_suffix('.samples.json').write_text(
        json.dumps(samples, ensure_ascii=False, indent=2) + '\n')
    print('Saved', args.output, flush=True)


if __name__ == '__main__':
    main()
