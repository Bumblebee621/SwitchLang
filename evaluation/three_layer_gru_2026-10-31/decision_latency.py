"""CPU timing of the application's uncached decision call; no training or corpus writes."""
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.engine import EvaluationEngine
from core.keymap import shadow
from core.neural_model import CharNeuralModel
from core.quadgram import QuadgramModel
from evaluation.benchmark import hook_words
from evaluation.kfold_cv import load_pool

RUN = Path(__file__).resolve().parent
SEED = 42
REPEATS = 5


def describe(values):
    ordered = sorted(values)
    return {'mean_ms': statistics.mean(values), 'median_ms': statistics.median(values),
            'p95_ms': ordered[int(0.95 * (len(ordered) - 1))], 'max_ms': max(values)}


def engine(directory, kind, fold):
    models = {}
    for lang in ['en', 'he']:
        if kind == 'quadgram':
            models[lang] = QuadgramModel(str(directory / f'quad_{lang}_f{fold}.marisa'))
        else:
            path = (ROOT / 'data' / f'{lang}_char_gru.npz' if kind == 'one_layer_gru'
                    else directory / f'neural_{lang}_f{fold}.npz')
            models[lang] = CharNeuralModel(str(path))
    return EvaluationEngine(models['en'], models['he'],
                            collisions_path=str(ROOT / 'data/collisions.json'),
                            enable_logging=False, model_mode='standard',
                            model_type='quadgram' if kind == 'quadgram' else 'neural')


def main():
    rng = random.Random(SEED)
    manifest = json.loads((RUN / 'manifest.json').read_text())
    pools = {lang: load_pool(lang, str(ROOT / 'data'), 3, 150000, 1000000, shuffle_seed=42)
             for lang in ['en', 'he']}
    models_dir = next((RUN / 'models').glob('switchlang_kfold_en_*'))
    kinds = ['quadgram', 'one_layer_gru', 'three_layer_gru']
    results = {kind: [] for kind in kinds}
    stress = {kind: [] for kind in kinds}
    trial_means = {kind: [] for kind in kinds}
    case_hash = hashlib.sha256()
    sizes = {}
    for fold in range(3):
        cases = []
        long_cases = []
        for lang, lines in pools.items():
            heldout = [line for i, line in enumerate(lines) if i % 3 == fold]
            assert hashlib.sha256('\n'.join(heldout).encode()).hexdigest() == manifest['corpora'][lang]['folds'][fold]['test_sha256']
            words = [w for line in heldout for w in hook_words(line, lang) if 2 <= len(w) <= 12]
            for j, word in enumerate(rng.sample(words, 512)):
                delimiter = (j % 2 == 0)
                prefix = word if delimiter else word[:rng.randint(2, len(word))]
                mapped = shadow(prefix, 'en_to_he' if lang == 'en' else 'he_to_en')
                correct = j % 4 < 2
                current = lang if correct else ('he' if lang == 'en' else 'en')
                cases.append((prefix if correct else mapped, mapped if correct else prefix,
                              current, delimiter))
            long_words = [w for w in words if len(w) == 12]
            assert long_words
            for word in rng.sample(long_words, min(64, len(long_words))):
                long_cases.append((word, shadow(word, 'en_to_he' if lang == 'en' else 'he_to_en'), lang, True))
        assert len(cases) == 1024
        rng.shuffle(cases)
        case_hash.update(json.dumps(cases, ensure_ascii=False).encode())
        engines = {kind: engine(models_dir, kind, fold) for kind in kinds}
        for kind, model in engines.items():
            pair = [model.en_model, model.he_model]
            entry = {'pair_file_bytes': sum(Path(m.path).stat().st_size for m in pair)}
            if kind != 'quadgram':
                arrays = [a for m in pair for a in [m.emb, m.weight_fc, m.bias_fc, *(a for layer in m.layers for a in layer)]]
                entry.update(weight_bytes=sum(a.nbytes for a in arrays), parameters=sum(a.size for a in arrays))
            sizes[kind] = entry
            for active, other, layout, delimiter in cases[:64]:
                answer = model.evaluate(active, other, 6.0, current_layout=layout, on_delimiter=delimiter)
                assert len(answer) == 4 and isinstance(answer[0], bool)
        for repeat in range(REPEATS):
            order = kinds.copy()
            rng.shuffle(order)
            for kind in order:
                model = engines[kind]
                times = []
                for active, other, layout, delimiter in cases:
                    start = time.perf_counter_ns()
                    model.evaluate(active, other, 6.0, current_layout=layout, on_delimiter=delimiter)
                    times.append((time.perf_counter_ns() - start) / 1e6)
                results[kind].extend(times)
                trial_means[kind].append(statistics.mean(times))
                for active, other, layout, delimiter in long_cases:
                    start = time.perf_counter_ns()
                    model.evaluate(active, other, 6.0, current_layout=layout, on_delimiter=delimiter)
                    stress[kind].append((time.perf_counter_ns() - start) / 1e6)
        print(f'Fold {fold + 1}/3 timed', flush=True)
    output = {'cpu': 'AMD Ryzen 5 5600X', 'seed': SEED, 'folds': 3,
              'repeats': REPEATS, 'distinct_decisions_per_model': 3072,
              'timed_decisions_per_model': len(results[kinds[0]]),
              'case_sha256': case_hash.hexdigest(),
              'method': 'Actual EvaluationEngine.evaluate; both language scores per decision; correct/wrong layouts and prefix/delimiter calls balanced; no result cache; logging off; CPU only; model loading excluded.',
              'one_layer_reference': 'Existing shipped 1-layer weights; latency reference only, not an accuracy comparison.',
              'thread_environment': {name: os.environ.get(name) for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']},
              'models': {kind: {**describe(results[kind]), 'long_12_character_words': describe(stress[kind]),
                                'trial_mean_range_ms': [min(trial_means[kind]), max(trial_means[kind])],
                                **sizes[kind]} for kind in kinds}}
    target = RUN / ('decision_latency_single_thread.json' if os.environ.get('OPENBLAS_NUM_THREADS') == '1' else 'decision_latency_default.json')
    target.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
