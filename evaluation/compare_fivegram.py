"""Fivegram vs quadgram on the preserved three-layer experiment's exact folds."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

import marisa_trie

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.engine import EvaluationEngine
from core.keymap import shadow
from core.quadgram import QuadgramModel
from evaluation.benchmark import hook_words, run_test, shutdown_pool
from evaluation.kfold_cv import load_pool, extract_words_from_lines, CHARS
from scripts.build_quadgrams import _process_chunk, ALLOWED_EN, ALLOWED_HE

PRIOR = ROOT / 'evaluation/three_layer_gru_2026-10-31'
OUT = ROOT / 'evaluation/fivegram_2026-10-31'


def build_fivegram(lines, lang, base):
    """Keep all lower-order contexts; prune only fivegram numerators at count <= 2."""
    quads, tris, bis, chars = _process_chunk(lines, ALLOWED_EN if lang == 'en' else ALLOWED_HE)
    fives = Counter()
    for word in extract_words_from_lines(lines, CHARS[lang], max_words=None):
        text = ' ' + word + ' '
        fives.update(text[i:i+5] for i in range(len(text) - 4))
    fives = {key: count for key, count in fives.items() if count > 2}
    counts = {**bis, **tris, **quads, **fives}
    marisa_trie.RecordTrie('<I', [(key, (count,)) for key, count in counts.items()]).save(str(base) + '.marisa')
    first = Counter()
    for key, count in bis.items():
        first[key[0]] += count
    meta = {'order': 5, 'vocab_size': len(chars) + 1, 'total_bigrams': sum(bis.values()),
            'bigram_first_totals': dict(first), 'min_count': 2,
            'counts': {str(n): sum(len(key) == n for key in counts) for n in range(2, 6)}}
    Path(str(base) + '.meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
    return str(base) + '.marisa'


def timing(paths, cases):
    models = [QuadgramModel(paths[f'{lang}_model_path']) for lang in ['en', 'he']]
    engine = EvaluationEngine(*models, collisions_path=str(ROOT / 'data/collisions.json'), enable_logging=False)
    for active, other, lang, delimiter in cases[:64]:
        assert len(engine.evaluate(active, other, 6.0, current_layout=lang, on_delimiter=delimiter)) == 4
    values = []
    for _ in range(5):
        for active, other, lang, delimiter in cases:
            start = time.perf_counter_ns()
            engine.evaluate(active, other, 6.0, current_layout=lang, on_delimiter=delimiter)
            values.append((time.perf_counter_ns() - start) / 1e6)
    return values


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / 'models').mkdir(exist_ok=True)
    (OUT / '.gitignore').write_text('models/\n')
    manifest = json.loads((PRIOR / 'manifest.json').read_text())
    baseline = json.loads((PRIOR / 'results.json').read_text())
    old_models = next((PRIOR / 'models').glob('switchlang_kfold_en_*'))
    pools = {lang: load_pool(lang, str(PRIOR / 'original_corpora'), 3, 150000, 1000000, shuffle_seed=42)
             for lang in ['en', 'he']}
    rows = []
    all_times = {'quadgram': [], 'fivegram': []}
    rng = random.Random(42)
    try:
        for fold in range(3):
            five_paths = {}
            tests = {}
            for lang, lines in pools.items():
                train = [line for i, line in enumerate(lines) if i % 3 != fold]
                test = [line for i, line in enumerate(lines) if i % 3 == fold]
                assert not set(train) & set(test)
                assert hashlib.sha256('\n'.join(test).encode()).hexdigest() == manifest['corpora'][lang]['folds'][fold]['test_sha256']
                assert hashlib.sha256('\n'.join(train).encode()).hexdigest() == manifest['corpora'][lang]['folds'][fold]['train_sha256']
                tests[lang] = test
                start = time.perf_counter()
                five_paths[f'{lang}_model_path'] = build_fivegram(train, lang, OUT / 'models' / f'five_{lang}_f{fold}')
                print(f'Built {lang} fold {fold+1} in {time.perf_counter()-start:.1f}s', flush=True)
            quad_paths = {f'{lang}_model_path': str(old_models / f'quad_{lang}_f{fold}.marisa') for lang in ['en', 'he']}
            for lang in ['he', 'en']:
                result = {'fold': fold + 1, 'lang': lang, 'test_lines': len(tests[lang])}
                for kind, paths in [('quadgram', quad_paths), ('fivegram', five_paths)]:
                    fp = run_test('fp', tests[lang], lang, 6.0, str(ROOT / 'data'), mode='standard', jobs=8, **paths)
                    fn = run_test('fn', tests[lang], lang, 6.0, str(ROOT / 'data'), mode='standard', jobs=8, **paths)
                    if kind == 'quadgram':
                        old = baseline[lang]['6.0'][fold]
                        assert fp.words_tested == old['words']
                        assert math.isclose(fp.fp_per_1k, old['q_fp'], abs_tol=1e-12)
                        assert math.isclose(fn.fn_per_1k, old['q_fn'], abs_tol=1e-12)
                    result[kind] = {'words': fp.words_tested, 'fp_count': fp.fp_count,
                                    'uncorrected_words': fn.words_not_switched,
                                    'fp_per_1000': fp.fp_per_1k, 'fn_per_1000': fn.fn_per_1k,
                                    'mean_delay_chars': statistics.mean(fn.latency_values),
                                    'pair_file_bytes': sum(Path(p).stat().st_size for p in paths.values())}
                rows.append(result)
                (OUT / 'fold_results.json').write_text(json.dumps(rows, indent=2) + '\n')
                print(json.dumps(result), flush=True)
            cases = []
            for lang, lines in tests.items():
                words = [w for line in lines for w in hook_words(line, lang) if 2 <= len(w) <= 12]
                for i, word in enumerate(rng.sample(words, 512)):
                    delimiter = i % 2 == 0
                    word = word if delimiter else word[:rng.randint(2, len(word))]
                    other = shadow(word, 'en_to_he' if lang == 'en' else 'he_to_en')
                    current = lang if i % 4 < 2 else ('he' if lang == 'en' else 'en')
                    cases.append((word, other, current, delimiter) if current == lang else (other, word, current, delimiter))
            rng.shuffle(cases)
            for kind, paths in [('quadgram', quad_paths), ('fivegram', five_paths)]:
                all_times[kind].extend(timing(paths, cases))
            shutdown_pool()
    finally:
        shutdown_pool()
    summary = {'folds': 3, 'shuffle_seed': 42, 'delta': 6.0, 'pruning': 'numerator counts <= 2 removed; lower-order contexts unpruned',
               'method': 'Same preserved corpus pools and fold hashes as GRU experiment; quadgram replay asserted equal to previous results; no tuning on test folds.',
               'languages': {}, 'decision_time': {},
               'limitations': manifest['limitations']}
    for lang in ['en', 'he']:
        summary['languages'][lang] = {kind: {metric: statistics.mean(row[kind][metric] for row in rows if row['lang'] == lang)
                                           for metric in ['fp_per_1000', 'fn_per_1000', 'mean_delay_chars', 'pair_file_bytes']}
                                     for kind in all_times}
    for kind, values in all_times.items():
        ordered = sorted(values)
        summary['decision_time'][kind] = {'mean_ms': statistics.mean(values), 'p95_ms': ordered[int(0.95*(len(ordered)-1))], 'calls': len(values)}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
