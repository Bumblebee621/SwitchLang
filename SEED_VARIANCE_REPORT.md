# Char-GRU seeds: how much they vary, and what to do about it

Report date: 2026-10-18, updated 2026-10-19. Experiments run 2026-10-09 to 2026-10-19.

## The short version

1. **The random seed matters more than any hyperparameter we tried.** Six models trained with the same settings, differing only in seed, scored anywhere from 3.20 to 4.63 on our error measure. Across 45 different hyperparameter settings in the tuning run, the scores varied *less* than that.
2. **The seed doesn't change how well the model predicts text. It changes how often the model makes a confident wrong call.** All seeds reach nearly the same validation loss. But wrong switches in English varied up to 20× between seeds.
3. **Training longer, with a decaying learning rate, makes the seeds agree on validation loss but not on switching errors.** The spread of the error measure shrank by about a quarter. It didn't go away.
4. **Picking good seeds works. Averaging seeds doesn't.**
   - Averaging the 5 best seeds (chosen on separate data) gave the best result we've measured: **3.25**.
   - Averaging 5 arbitrary seeds gave **4.48**, worse than a typical single seed.
   - The single best seed scored **3.51**, statistically the same as the 5-seed average, at a fifth of the computing cost.
5. **Hyperparameter tuning, as we ran it, found nothing real.** Its ranking can be fully explained by seed noise.
6. **Seeds that look worst early don't end in a worse minimum.** The 3 worst and 2 best of 20 seeds after 3 epochs were trained until validation loss stopped improving. All five finished between 1.643 and 1.650.

## Terms used in this report

| Term | Meaning here |
|---|---|
| **Seed** | The number that starts PyTorch's random number generator before training. It decides three things: the model's starting weights, the order the training words are shown in, and which internal units *dropout* switches off at each step. (Dropout is a training trick: it randomly ignores some of the network's internal units at each step, so the model can't lean too hard on any one of them.) |
| **FP (wrong switch)** | The app switches keyboard layout when the user was typing correctly. Counted per 1,000 typed words. |
| **FN (missed switch)** | The user typed in the wrong layout and the app didn't fix it. Counted per 1,000 words. |
| **Cost** | Our single error score: `10 × (FP_en + FP_he) + FN_en + FN_he`, per 1,000 words. Lower is better. A wrong switch counts as 10 missed ones, because it's far more annoying. |
| **Δ (delta)** | The switch threshold: how much more likely the other language must look before the app switches. A higher Δ means fewer wrong switches but more missed ones. Each model is scored at the Δ (from 6.0 to 13.5) that gives it the lowest cost. |
| **Validation loss** | How well the model predicts the next character of held-out text, as measured during training. Lower is better. |
| **± (confidence interval)** | How far a cost could move just because the test set is a limited sample of text. For example, 3.25 ±0.49 means the true value is very likely (95%) between 2.76 and 3.74. It's computed by treating each error as a random, independent event (a *Poisson* count), so rarer events are less certain. It does **not** include seed-to-seed variation. |
| **SD (standard deviation)** | How far values typically sit from their average. With costs of 3.2, 3.7, 4.0, 4.1, 4.2 and 4.6, the SD is about 0.5, so a typical seed is about half a point away from the average. |
| **Rank correlation** | Whether two orderings agree. +1 means sorting models by A gives exactly the same order as sorting by B; 0 means the two orders are unrelated; −1 means they're reversed. |
| **Quadgram** | The model the app ships today: it counts 4-letter sequences. It has no seed, so it's the stable reference. |
| **Cosine decay** | A schedule that starts the learning rate at its normal value and lowers it smoothly to zero by the end of training, so the model settles instead of continuing to jump around. |
| **Ensemble** | Several models used together. At each keystroke their next-character probabilities are averaged. |
| **Selection split / test split** | Two separate sets of held-out text. Models are *chosen* on the selection split and *judged* on the test split, so a lucky choice can't flatter the final number. |

## What we did, and what each experiment showed

All experiments used the baseline settings (embedding 32, hidden 96, dropout 0.05, learning rate 0.004, batch 512), trained on 300k words per language, unless noted. Every seed was scored on the same test lines, so differences between seeds are real model differences, not different test text.

### 1. Is the same seed reproducible?

Yes. Seed 0 was trained twice in two separate runs. Both times it gave identical wrong-switch counts, missed-switch counts and cost. Validation loss differed only in the 8th decimal place, which is GPU rounding.

**What this means:** "seed 4" is a fixed, reproducible model. The variation below comes from the seed, not from run-to-run randomness. (Before the seed was fixed in training, two runs on identical data differed up to 11× in wrong switches.)

### 2. How much do seeds differ? (3 epochs, constant learning rate)

`evaluation/seed_variance.py`, 6 seeds, about 150k test words per language.

| Seed | Δ | FP en | FN en | FN he | Cost | Validation loss (EN) |
|---|---|---|---|---|---|---|
| 0 | 7.5 | 0.123 | 1.40 | 1.34 | 3.96 ±0.64 | 1.7090 |
| 1 | 9 | 0.075 | 1.36 | 2.09 | 4.21 ±0.55 | 1.7063 |
| 2 | 7.5 | 0.123 | 1.44 | 1.36 | 4.10 ±0.64 | 1.7000 |
| 3 | 7.5 | 0.171 | 1.23 | 1.69 | **4.63** ±0.73 | **1.6974** (best) |
| 4 | 7.5 | 0.041 | 1.52 | 1.27 | **3.20** ±0.44 | 1.7038 |
| 5 | 9 | 0.027 | 1.46 | 1.96 | 3.70 ±0.42 | 1.7023 |
| **Spread** | | 0.027–0.171 | | | **SD 0.49** | range 0.012 |

The quadgram scored 3.27 ±0.46 on the same lines.

**What this shows:**
- Cost ranges from 3.20 to 4.63 for one set of settings. Two seeds land on either side of the quadgram.
- Almost all the spread is in **English wrong switches**: about 4 events for seed 5 and 26 for seed 3 (out of 150k words). Is that just chance? If every seed were really the same model, the limited test text alone would make the count vary, but only between about 7 and 21. A range of 4 to 26 is wider than chance allows, so the seeds really do behave differently.
- **Validation loss can't tell the seeds apart.** Seed 3 has the *best* validation loss and the *worst* cost. All six losses fall within 0.012 of each other.

### 3. Does training to convergence make seeds agree? (15 epochs, cosine decay)

Same script with `--epochs 15 --cosine`, same test lines.

| | 3 epochs, constant learning rate | 15 epochs, cosine decay |
|---|---|---|
| Validation loss (EN), mean | 1.703 | **1.626** (clearly better) |
| Validation loss (EN), range across seeds | 0.012 | **0.006** (seeds agree more) |
| Cost, mean | 3.97 | 3.83 |
| Cost, SD across seeds | 0.49 | 0.36 |
| Cost, range | 3.20–4.63 | 3.12–4.16 |
| FP en, range | 0.027–0.171 | 0.007–0.144 |

**What this shows:**
- Longer training with decay made every seed a better language model, and made the seeds agree more closely on validation loss.
- It only reduced the spread in cost by about a quarter. Wrong switches still varied about 20× between seeds.
- So the seeds don't end up as the same model. Training finds a set of weights that predicts text well, and there are many such sets. Each seed lands on a different one. They predict ordinary text equally well, which is why their validation loss matches. But they disagree on a few unusual words, and those few words are exactly what cause wrong switches. Validation loss is an average over millions of characters, so a handful of bad predictions barely moves it.
- The ranking of seeds also changed: seed 3 went from worst (4.63) to average (3.92), and seed 5 from 3.70 to 4.16. Only seed 4 was the best in both runs.

### 4. Does the seed explain the hyperparameter tuning results?

The tuning run (`scripts/tune_char_gru.py --lang en --coarse-to-fine`) tried 45 settings, each averaged over 2 seeds, on about 43k test words.
- Its costs spread with an SD of **0.28**.
- From experiment 2, changing only the seed moves the English part of the cost by about 0.48 (SD) for a single model. Averaging 2 seeds shrinks that to about **0.34**: averaging n measurements divides the SD by √n. (In the tuning run every setting used the same Hebrew model, so only the English model's seed noise mattered.)
- So seed noise alone is *larger* than the whole spread the tuning run saw. The "winning" settings (3.05 against the baseline's 3.81) can't be told apart from luck.
- Validation loss didn't predict cost there either. Sorting the 45 settings by validation loss gave an order unrelated to sorting them by cost (rank correlation −0.02). The same held for the 20 seeds of experiment 5 (−0.11).

One tuning result *did* hold up: the **unigram floor**, a small fixed share of plain letter frequency mixed into the GRU's predictions. On the same models, cost by floor value was: 0 → 4.28, 0.02 → 3.53, **0.05 → 3.05**, 0.1 → 3.34. Without the floor, Hebrew missed switches rose from about 66 to about 104 events. A gap that size is about three times bigger than chance would typically produce, so the floor genuinely helps. The **fast-switch margin** made no difference to wrong or missed switches at any setting. It only changes how quickly a switch happens.

### 5. Picking seeds vs averaging seeds

`evaluation/ensemble_seeds.py`: 20 seeds, 15 epochs with cosine decay.
- Each seed was scored on a **selection split**. The 5 best formed the "best ensemble".
- Seeds 0–4, picked without looking at scores, formed the "random ensemble".
- All rows were then scored on a separate **test split** of about 150k words per language.

On the selection split, the 20 seeds averaged 3.80 (SD 0.35). The 5 chosen ones (seeds 6, 8, 14, 11, 13) averaged 3.32 there.

| Row (test split) | Δ | FP en | FN en | FN he | Cost |
|---|---|---|---|---|---|
| Best ensemble (5 chosen seeds averaged) | 7.5 | 0.049 | 1.22 | 1.40 | **3.25 ±0.49** |
| Best single seed (seed 6) | 9 | 0.021 | 1.46 | 1.71 | 3.51 ±0.42 |
| Random ensemble (seeds 0–4 averaged) | 7.5 | 0.177 | 1.27 | 1.32 | 4.48 ±0.76 |
| Quadgram, as measured | 7.5 | 0.035 | 1.67 | 5.13 | 7.15 ±0.54 (inflated, see below) |
| Quadgram, without one broken test line (estimate) | | | | ~2.07 | **~4.1** |

**What this shows:**
- **The choice held up on new data.** The 5 chosen seeds scored 3.32 on the selection split and 3.25 on the unseen test split. So good seeds stay good; their advantage wasn't luck.
- **Averaging alone doesn't help.** The random ensemble scored 4.48, worse than a typical single seed, and its English wrong switches went *up* (0.177). We expected averaging to cancel out each seed's odd mistakes. Instead, the averaged model still made confident wrong calls, and more of them. We don't yet know why. One guess: averaging changes how confident the model is overall, so the best Δ shifts and lets more wrong switches through. That's unverified.
- **One good seed is about as good as five.** The best single seed scored 2.97 on the selection split but 3.51 on the test split. That drop is expected: picking the top scorer out of 20 partly picks the one that got luckiest on the selection text, and that luck doesn't repeat on new text. Still, 3.51 against 3.25 is within the noise, and one model costs a fifth as much to run.
- **The GRU now seems to beat the quadgram, but by less than the table suggests.** See the next section.

### 6. The quadgram's suspicious score in experiment 5

The quadgram missed 5.13 Hebrew switches per 1k words on that test split, against 1.6–1.8 everywhere else. Cause: **one test line.** A 464-word Talmud page index ("דף ב ע"א | דף ב ע"ב | …") is made only of 1–3-letter tokens. The quadgram never gathers enough evidence to switch on it, so all 464 words count as missed. That's 59% of its Hebrew missed switches on that split. The GRUs switched on it.

This exposes a weakness in how we measure. Missed switches are counted per word, and the simulation types each test line as one continuous run. So if a model never switches on a long line, every word in that line counts as a miss, and one line can outweigh hundreds of others. Test sets contain lines of up to 6,000 words. Usually they switch early and do no harm; occasionally one dominates the result.

### 7. Do the seeds that look worst early end in a worse minimum?

`evaluation/tmp_plateau_seeds.py` (a temporary script), English only, validation loss only. Switching cost was not measured.
- 20 seeds were trained for 3 epochs at constant learning rate and ranked by validation loss.
- The 3 worst and the 2 best were then trained further. Each run restarted from scratch with the same seed. Because a fixed seed reproduces the same training, the first 3 epochs repeated exactly (epoch-3 loss matched in every run), so this continues the same training.
- **Stopping rule:** the learning rate is cut 10× whenever validation loss fails to improve by at least 0.001 for 4 epochs in a row. A run stops when a 3rd cut would be needed, meaning validation loss stopped improving even at 1/100 of the starting learning rate. Every run stopped this way, after 38–54 epochs; none hit the 100-epoch cap.
- **Data:** the first 300k words of `data/en_corpus.txt`, with the last 5% held out for validation (as `train_char_gru.py` does). This is a different split from experiments 2 and 3, so its losses can't be compared with theirs.

| Seed | Rank after 3 epochs (of 20) | Val loss, epoch 3 | First lr cut after epoch | Best val loss before first cut | Final val loss |
|---|---|---|---|---|---|
| 19 | 1 (best) | 1.7471 | 24 | 1.6711 | 1.6460 |
| 5 | 2 | 1.7477 | 39 | 1.6660 | **1.6429** |
| 17 | 18 | 1.7575 | 16 | 1.6870 | 1.6573 |
| 17, rerun with no cut before epoch 30 | 18 | 1.7575 | 36 | 1.6746 | 1.6499 |
| 1 | 19 | 1.7622 | 26 | 1.6707 | 1.6432 |
| 8 | 20 (worst) | 1.7624 | 29 | 1.6750 | 1.6490 |

**What this shows:**
- **No seed ended in a worse minimum.** Using seed 17's rerun, the five seeds finished within 0.007 of each other (1.6429–1.6499). After 3 epochs the same five spanned 0.015.
- **Rank after 3 epochs didn't carry over.** Seed 1 was 19th of 20 after 3 epochs and finished 0.0003 behind the best seed.
- **Seed 17's first-run gap came from when its learning rate was cut, not from the seed.** In the first run its first cut came after epoch 16, against epochs 24–39 for the others, and it finished 0.008 above the next-worst seed. Rerun with no cut allowed before epoch 30, it finished inside the others' range.
- **Cutting the learning rate was needed to reach the final loss.** Excluding seed 17's first run, validation loss at constant learning rate stopped improving at 1.666–1.675. The lr cuts lowered it by a further 0.023–0.028.

## What works and what doesn't

| Approach | Result | Verdict |
|---|---|---|
| Fixing the seed | Same seed gives exactly the same model | **Works.** Keep it |
| Tuning hyperparameters on 1–2 seeds | Ranking indistinguishable from seed noise | **Doesn't work** at this test size |
| Using validation loss to pick models | No link to cost (correlation about −0.1 to 0) | **Doesn't work** |
| Longer training with cosine decay | Better language model, seeds agree on loss; cost spread only about 25% smaller | **Helps a little** |
| Judging seeds by validation loss after 3 epochs | Didn't predict final validation loss; worst and best seeds finished within 0.007 | **Doesn't work** |
| Averaging arbitrary seeds | Cost got worse (4.48) | **Doesn't work** |
| Picking the best seeds on a selection split | Advantage held on unseen test data (3.32 → 3.25) | **Works** |
| Shipping 1 picked seed instead of 5 averaged | 3.51 vs 3.25, within noise; 5× cheaper to run | **Probably enough** |
| Unigram floor 0.05 | Robustly better than no floor (3.05 vs 4.28) | **Works.** Already shipped |
| Fast-switch margin | No change to wrong or missed switches | **No effect on cost**; affects only speed |

## Limits of these results

- **Old Hebrew corpus.** Every experiment here used the Hebrew corpus *before* the 2026-10-17 site blacklist. Numbers aren't directly comparable with anything measured on the current `data/he_corpus.txt`.
- **One data split per experiment.** A different split could shift every number somewhat.
- **The ± intervals leave out seed noise**, which this report shows is large. Treat single-seed comparisons as rougher than ± suggests.
- **Each row picks its own best Δ on the test data.** That's fair between rows, but makes all absolute costs a little optimistic.
- **Training used 300k words per language.** The app would ship a model trained on more, so absolute numbers may differ.
- **The quadgram estimate (~4.1) is arithmetic**, not a re-run: the bad line's words were removed from its total.
- **Seed 4 was best in two runs.** That hints that some seeds are reliably good, but two runs aren't proof.

## Recommended next steps

1. **Fix the measurement first.** Split test lines into chunks of about 50 words, so no single line can dominate the missed-switch count. Then re-score the quadgram and the chosen GRU seeds.
2. **Re-run the comparison on the current (blacklisted) Hebrew corpus.**
3. **If the GRU still wins, ship seed selection rather than an ensemble.** Train about 20 seeds with 15 epochs of cosine decay, pick the best on a selection split, confirm on a separate test split, and ship that one model.
4. **Stop hyperparameter tuning until it can beat seed noise.** To tell apart two settings that really differ by 0.3 in cost, each would need about 20 seeds averaged. A bigger test set alone wouldn't fix this, because the noise comes from the models, not the test text.

## Where the data lives

| Experiment | Script | Results |
|---|---|---|
| Hyperparameter tuning (45 settings) | `scripts/tune_char_gru.py` | `evaluation/tune_char_gru_en.{json,log}`, section in `evaluation/EXPERIMENTS.md` |
| Seed variance, 3 epochs | `evaluation/seed_variance.py` (an earlier copy of it) | `evaluation/seed_variance_const3.{json,log}` |
| Seed variance, 15 epochs cosine decay | `evaluation/seed_variance.py --epochs 15 --cosine` | `evaluation/seed_variance_cosine15.{json,log}` |
| Best-of-20 ensemble | `evaluation/ensemble_seeds.py` | `evaluation/ensemble_seeds.{json,log}` (not yet committed) |
| Worst seeds trained to a plateau | `evaluation/tmp_plateau_seeds.py`; rerun with `--only 17 --hold 30` | `evaluation/plateau_seeds_en.{json,log}`, `evaluation/plateau_seed17_hold30.{json,log}` (not committed) |
