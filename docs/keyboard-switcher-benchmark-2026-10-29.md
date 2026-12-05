# KeyboardSwitcher versus SwitchLang: first CPU benchmark

2026-10-29. This is an **isolated-word detector comparison**, not a native desktop-app benchmark.

## Result

SwitchLang had fewer false positives and false negatives in this test. Mean detection-replay time was **0.025 ms per word for SwitchLang** and **6.39 ms for KeyboardSwitcher**. These are measured Python detector timings, not GUI, keyboard-hook, retyping, or native C++ performance.

A false positive (FP) means switching away from correctly typed text. A false negative (FN) means failing to select the intended language when the wrong layout is active. A switch to Russian counts as an error, not a successful Hebrew/English correction.

## Accuracy

Each language contains 10,000 sampled word occurrences. The same sample was replayed once on the correct layout and once on the wrong layout for each detector: 40,000 word replays per detector, 80,000 total. Percentages use the relevant 10,000-word denominator.

| Detector | Intended language | Test | Errors / words | Error rate | Errors per 1,000 |
| --- | --- | --- | ---: | ---: | ---: |
| SwitchLang | English | FP | 3 / 10,000 | 0.03% | 0.3 |
| SwitchLang | English | FN | 1,202 / 10,000 | 12.02% | 120.2 |
| SwitchLang | Hebrew | FP | 2 / 10,000 | 0.02% | 0.2 |
| SwitchLang | Hebrew | FN | 2,722 / 10,000 | 27.22% | 272.2 |
| KeyboardSwitcher | English | FP | 11 / 10,000 | 0.11% | 1.1 |
| KeyboardSwitcher | English | FN | 6,865 / 10,000 | 68.65% | 686.5 |
| KeyboardSwitcher | Hebrew | FP | 126 / 10,000 | 1.26% | 12.6 |
| KeyboardSwitcher | Hebrew | FN | 5,076 / 10,000 | 50.76% | 507.6 |

KeyboardSwitcher retained its default English/Hebrew/Russian candidate set. Its Hebrew FP count includes **62 switches to Russian** and 64 to English. In the Hebrew FN test, 56 words selected Russian. SwitchLang considers only Hebrew and English.

### Missed corrections by word length

| Detector | Intended language | 2 characters | 3–4 characters | 5–20 characters |
| --- | --- | ---: | ---: | ---: |
| SwitchLang | English | 40.03% (731/1,826) | 10.68% (417/3,905) | 1.26% (54/4,269) |
| SwitchLang | Hebrew | 92.23% (1,377/1,493) | 32.78% (1,175/3,585) | 3.45% (170/4,922) |
| KeyboardSwitcher | English | 100.00% (1,826/1,826) | 100.00% (3,905/3,905) | 26.56% (1,134/4,269) |
| KeyboardSwitcher | Hebrew | 100.00% (1,493/1,493) | 73.75% (2,644/3,585) | 19.08% (939/4,922) |

KeyboardSwitcher's default prefix/confidence/confirmation rules missed every sampled English word of length 2–4. Those short words constitute 57.31% of the English sample, explaining much of its total miss rate. Even among words of length five or more, its miss rate was higher here. No thresholds were tuned to this sample.

For the original `אח` example, neither detector corrected the wrong-layout English reading in the isolated-word diagnostic. SwitchLang did correct the tested wrong-layout readings of `שלום` and `hello`; KeyboardSwitcher's published harness did not. These examples are diagnostics, not representative accuracy estimates.

## CPU speed

Hardware: **AMD Ryzen 5 5600X**, Linux, process pinned to logical CPU 2. ONNX Runtime **1.31.1**, CPU provider, one intra-operation thread and one inter-operation thread. Python 3.14.7. All inference was local; telemetry was disabled through ONNX Runtime's API before session creation.

Each timed operation includes constructing the per-word detector state, layout mapping, encoding/scoring, all required prefix/variant evaluations, and the decision up to its first switch or word completion. SwitchLang includes its delimiter decision. KeyboardSwitcher uses its upstream word-prefix procedure, which does not append a space for an extra decision. A word ending without a switch counts as a miss even if a later word could trigger recovery.

All times below are **milliseconds per word replay**. p50 is the median; p95 and p99 are times within which 95% and 99% of replays completed.

| Detector | Case | Mean | p50 | p95 | p99 |
| --- | --- | ---: | ---: | ---: | ---: |
| SwitchLang | English FP | 0.030 | 0.024 | 0.064 | 0.083 |
| SwitchLang | English FN | 0.021 | 0.018 | 0.032 | 0.041 |
| SwitchLang | Hebrew FP | 0.027 | 0.026 | 0.046 | 0.059 |
| SwitchLang | Hebrew FN | 0.023 | 0.023 | 0.034 | 0.042 |
| KeyboardSwitcher | English FP | 7.577 | 5.579 | 21.779 | 27.470 |
| KeyboardSwitcher | English FN | 5.981 | 5.555 | 11.168 | 13.488 |
| KeyboardSwitcher | Hebrew FP | 6.822 | 5.878 | 13.969 | 19.072 |
| KeyboardSwitcher | Hebrew FN | 5.181 | 5.365 | 10.803 | 13.610 |

Averaging the four equally sized cases gives **0.025 ms** for SwitchLang and **6.39 ms** for KeyboardSwitcher, approximately **252×** apart in this replay. This is not a claim that their complete desktop applications differ by that factor. Word length and early decisions affect how much work each detector performs.

Both the upstream process-wide prediction cache and its cross-word variant cache were bypassed, so repeated common words still exercised inference. The per-word cache that avoids duplicate variant work within the same word remains. Each case received 30 untimed warm-up words. This was one measured pass, not a controlled multi-run hardware study.

Session/model construction with a warm filesystem took 5.90 ms for KeyboardSwitcher and 0.39 ms for SwitchLang. This excludes Python imports and process startup and must not be called cold app startup.

## Test method and limits

- Samples were selected using reservoir sampling, seed 42, across the entire existing `data/corpus_ab/test/en_v2.txt` and `he_v2.txt` files. They preserve token frequency; common words can occur multiple times. Eligible populations were 9,202,023 English and 9,833,645 Hebrew tokens. Only lowercase, wholly alphabetic tokens of 2–20 characters were included. Punctuation-attached tokens, one-letter words, capitalization, mixed text, and longer words were excluded. The source and sample hashes are in the results JSON.
- **Training overlap is unknown.** These existing files are not established as unseen by either model. Results are exploratory and must not be represented as a leakage-free held-out comparison.
- SwitchLang used the current production models, **technical mode**, delta 6.0 and two mid-word confirmations, matching the user's selected mode. Its existing `_simulate_word` replay supplies the word-boundary decision and collision protections. State and accumulated evidence were reset for every word.
- KeyboardSwitcher used its pinned pretrained ONNX model and **unchanged decision logic from `model/evaluate_transitions.py`**. The benchmark exposes that file's nested predictor through Python's syntax tree so it can count every wrong target, including Russian. Four small known words in each language were checked against the original aggregate harness to verify extraction preserved decisions. Letter mappings between the two projects were also checked for equivalence.
- **The upstream Python harness is not the complete C++ application.** Source inspection found additional C++ behavior, including Hebrew final-form normalization, borderline dropped-character retries, phrase consensus, case/layout guards, and adaptive feedback. These were not ported or timed. The quoted FP/FN figures therefore describe the published harness, not a definitive audit of the shipped Windows app.
- **Sentence behavior is outside this first pass.** Both applications can retain information across words; resetting every word removes that advantage. These FN rates are not comparable to SwitchLang's usual sentence-replay FN reports. No model should be adopted or rejected for general typing from this isolated-word test alone.

## Reproduction and artifacts

The runner is [evaluation/compare_keyboard_switcher.py](/home/ariel/Projects/SwitchLang/evaluation/compare_keyboard_switcher.py). Full counts, quantiles, error examples, model hashes, and source/sample hashes are in [the results JSON](/home/ariel/Projects/SwitchLang/docs/keyboard-switcher-benchmark-2026-10-29.json). The sampled words and console log remain locally under `/tmp/switchlang-keyboard-bench/`; no corpus or typing data was uploaded.

1. Obtain the [KeyboardSwitcher source archive at the pinned revision](https://codeload.github.com/kertser/KeyboardSwitcher/tar.gz/b305b909fd0ae8800a1fcd1c02f43b1541f0717f).
2. Make ONNX Runtime available in an isolated Python dependency directory; this run installed it under `/tmp/switchlang-keyboard-bench/deps` and left project dependencies unchanged.
3. Run the linked script with `--upstream` pointing to the extracted checkout, `--words 10000 --seed 42 --mode technical`, and a fresh `--output` JSON path. Set `PYTHONPATH` to the isolated dependencies and pin the process to CPU 2 to reproduce this run's settings.

Upstream revision: `b305b909fd0ae8800a1fcd1c02f43b1541f0717f`; model Git blob: `03a3d563efd716d14a5dd755b0aa0eb77925eed4`. SwitchLang revision: `2c63fbf0bc8de7b5ad20e393b68a5290173f8b82`. The runner verifies the upstream model blob before running. [Upstream harness](https://github.com/kertser/KeyboardSwitcher/blob/b305b909fd0ae8800a1fcd1c02f43b1541f0717f/model/evaluate_transitions.py), [C++ detector](https://github.com/kertser/KeyboardSwitcher/blob/b305b909fd0ae8800a1fcd1c02f43b1541f0717f/cpp/src/Languages.cpp).

Runner checks: 97 tests passed, 3 skipped in the repository suite; the three added tests cover error counting (including a third-language mistake) and sampling. The real-model smoke run and main run both passed the upstream decision-equivalence assertions.

Skipped native Windows-app/retyping timing, sentence replay, threshold tuning, other external models, and training. No existing corpus, model artifact, or application behavior was changed.
