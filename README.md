# Turkish HMM POS Tagger

Turkish HMM POS Tagger is a part-of-speech tagger for Turkish built from scratch with a Hidden Markov Model — no NLP libraries for the model itself. It pairs a small, modular Python package (bigram/trigram HMM, TnT-style unknown-word model, vectorised Viterbi) with a single-file static web page that runs the trained model entirely in the browser: a live tagger, an animated Viterbi trellis, and before/after results for every improvement stage.

**Live demo:** https://enescaglarr.github.io/turkish-hmm-pos-tagger/

**Also on my portfolio:** https://enescaglar.com/#/demo/hmm-pos-tagger

The project started as a course assignment for a Natural Language Processing class and was then improved step by step, measuring each change on a held-out test set. Against a most-frequent-tag baseline of **86.9%**, the final model reaches **92.8%** token accuracy (14 tags); on words never seen in training it goes from 70.9% to **88.0%**. The original assignment model scored 83.6%, below that baseline.

## Quick Start

For anyone who just wants the commands — see the Detailed Setup Guide below for explanations, verification steps, and troubleshooting.

```bash
# 1. Clone and install
git clone https://github.com/enescaglarr/turkish-hmm-pos-tagger.git
cd turkish-hmm-pos-tagger
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Get the data (two files, ~7 MB, not included in the repo)
curl -LO https://raw.githubusercontent.com/google-research-datasets/turkish-treebanks/master/data/web.conllu
curl -LO https://raw.githubusercontent.com/google-research-datasets/turkish-treebanks/master/data/wiki.conllu

# 3. Run every improvement stage and measure it (~2 min)
python3 experiments.py

# 4. Build the web page and open it
python3 build_site.py
open docs/index.html          # Windows: start docs\index.html
```

No server is needed at any point — the page is a single HTML file with the model embedded.

## Detailed Setup Guide

### 1. Install prerequisites

You need Python 3.10+ and Git. Node.js is optional (only for the JS-vs-Python cross-check).

| Tool | Check if installed | Install if missing |
|---|---|---|
| Python 3 | `python3 --version` | [python.org/downloads](https://www.python.org/downloads/) |
| Git | `git --version` | [git-scm.com/downloads](https://git-scm.com/downloads) |

### 2. Clone the repo and install Python dependencies

```bash
git clone https://github.com/enescaglarr/turkish-hmm-pos-tagger.git
cd turkish-hmm-pos-tagger
python3 -m venv .venv
```

Activate the virtual environment (repeat this line every time you open a new terminal for the project):

```bash
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows (cmd / PowerShell)
```

Then install dependencies:

```bash
pip install -r requirements.txt
```

This installs only `numpy` and `scikit-learn` (used for the train/test split and the accuracy / F1 / confusion-matrix metrics — never for the model). The HMM, the unknown-word model and Viterbi are all implemented in `hmm/model.py`.

### 3. Download the data

The tagger is trained on the [Google Research Turkish Treebanks](https://github.com/google-research-datasets/turkish-treebanks) (web + wiki, 4,851 sentences). The two `.conllu` files are not committed to this repo; put them in the project root:

```bash
curl -LO https://raw.githubusercontent.com/google-research-datasets/turkish-treebanks/master/data/web.conllu
curl -LO https://raw.githubusercontent.com/google-research-datasets/turkish-treebanks/master/data/wiki.conllu
```

Verify it worked:

```bash
python3 -c "from hmm import load_dataset; print(len(load_dataset()))"
```

Should print `4851`.

> **Data note — word forms, not lemmas.** The reader that came with the original assignment used column 3 of the CoNLL-U files, which is the *lemma* (`kiloyla → kilo`), so the assignment model was trained on lemma sequences. This repo reads column 2 — the actual word form — and merges the treebank's inflectional-group pieces (`SpaceAfter=No`) back into whole words, taking the last group's tag as the word's tag. That is what makes the live demo meaningful, and it is harder: the vocabulary grows from 8k to 22k words and the unseen-word rate on the test set from 9% to 32%. Run `HMM_MODE=lemma python3 experiments.py` to reproduce the lemma-based numbers (written to `results/results_lemma.json`).

### 4. Run the experiments

```bash
python3 experiments.py
```

This trains and evaluates every stage in order — baseline, original assignment model, normalised MLE, add-k smoothing, unknown-word model, trigram HMM — on both tag sets (all 14 tags, and the reduced ADJ/ADV/NOUN/VERB/PUNCT set), prints a summary table, and writes:

- `results/results.json` — accuracy, macro/weighted F1, OOV accuracy, confusion matrices, tuning grid, speed benchmark
- `results/run.log` — the console output

Hyper-parameters (the add-k `k`) are chosen on a dev split carved out of the training data; the test set is never used for tuning. The run takes about two minutes on a laptop.

### 5. Build and open the web page

```bash
python3 build_site.py
open docs/index.html
```

`build_site.py` trains the final models, exports them as sparse JSON, and inlines them together with `results/results.json` into `site/template.html`, producing the single self-contained `docs/index.html` (~1.7 MB). Open it directly from disk — there is nothing to serve. Edit `site/template.html` and rebuild to change the page.

Optional cross-check that the JavaScript Viterbi matches the Python one (requires Node.js): the build embeds the same model both use, and the two decoders have been verified to produce identical tags on 300/300 test sentences.

### Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError: web.conllu` | Data files not downloaded, or not in the project root | Redo Step 3; `ls *.conllu` should list both files |
| `ModuleNotFoundError: sklearn` / `numpy` | Virtual environment not activated, or dependencies not installed | `source .venv/bin/activate && pip install -r requirements.txt` |
| `experiments.py` numbers differ slightly from the README | Different `scikit-learn` version changing the shuffle | Numbers should match to the last digit with the pinned split (`random_state=42`); if not, check `pip show scikit-learn` |
| Web page opens but charts are empty | `results/results.json` missing when the site was built | Run `python3 experiments.py` first, then `python3 build_site.py` again |
| Fonts look different / page works offline | Google Fonts are loaded from the network | Expected — the page falls back to system fonts and works fully offline |

## Description of Files and Folders

**`hmm/`:**

- The tagger itself. `data.py` reads CoNLL-U (word-form or lemma mode), splits and filters the data. `model.py` implements `HMMTagger` (bigram HMM with configurable normalisation, add-k smoothing and the TnT-style suffix model for unknown words; vectorised numpy Viterbi plus the original pure-Python loop for the speed comparison), `TrigramHMMTagger` (second-order HMM with deleted-interpolation back-off), `MostFrequentTagger` (the baseline) and `export_json`. `evaluate.py` computes accuracy, macro / weighted F1, confusion matrix and OOV accuracy.

**`experiments.py`:**

- Runs the six improvement stages in order, tunes `k` on a dev split, and writes `results/results.json` + `results/run.log`. `HMM_MODE=lemma` reproduces the assignment's lemma-based setup.

**`build_site.py`** and **`site/template.html`:**

- Build the web page. The template holds all HTML/CSS/JS; the script trains the final models, exports them sparsely, and inlines models + results into `docs/index.html`.

**`docs/`:**

- The published site (GitHub Pages serves this folder): `index.html` (single file, model embedded) and `og.png` (link-preview image, a 1200x630 screenshot of `site/og.html`).

**`results/`:**

- `results.json` (word-form results used by the page and report), `results_lemma.json` (the assignment's lemma-based setup, for the record), `run.log`.

**`export_model.py`:**

- Writes the final bigram models to `results/model_14.json` / `model_5.json` for use elsewhere (gitignored; regenerate on demand).

**`assignment/`:**

- The original course assignment (`hmm_tagger.ipynb`, `hmm_tagger.py`), left untouched for reference.

**`demo.md`:**

- Five example sentences with the model's output as tables and inline `word/TAG` strings, ready to paste into a portfolio.

**`REPORT.md`:**

- The before/after report (in Turkish): what changed at each stage, why, and what it did to the numbers.

**`requirements.txt`:**

- Python dependencies (`numpy`, `scikit-learn`).

**`LICENSE`:**

- MIT License.

## Features

### Model Features

- **From-scratch HMM.** Transition and emission probabilities by maximum-likelihood estimation with `<START>` / `<END>` states; no external HMM library.
- **Unknown-word model (TnT-style).** Every word gets a signature — `<NUM>`, `<PUNCT>`, or capitalisation + last 3/2/1 characters (e.g. `<l:-lar>`). Words seen once in training stand in for unknown words to estimate `P(tag | signature)`, with a prior towards the rare-word tag distribution; the emission is `P(tag | sig) / P(tag)`. This is the single largest improvement (+4 points overall, +12 on unseen words) because Turkish suffixes carry most of the POS signal.
- **Trigram HMM.** `P(t_i | t_{i-2}, t_{i-1})` with deleted interpolation (Brants 2000) back-off to bigram and unigram; the λ weights are learned from the data.
- **Vectorised Viterbi.** A `(T×1) + (T×T)` matrix step with `argmax` instead of a triple loop — 13× faster than the pure-Python version with identical output.
- **Honest evaluation.** Fixed split (`random_state=42`), hyper-parameters tuned on a dev split only, a most-frequent-tag baseline for context, and OOV accuracy reported separately.

### Web Page Features

- **Live tagger.** Type any Turkish sentence; Viterbi runs in JavaScript over the embedded model. Switch between the 14-tag and 5-tag models. Unknown words are marked with the suffix signature the model used.
- **"Why this tag?"** Click a word to see its training tag distribution, the emission and transition log-probabilities, the best-path score, and the margin to the runner-up tag.
- **Compare with the original model.** Toggle to see, word by word, where the assignment's model (unnormalised log-counts, no unknown-word handling) would have gone wrong.
- **Animated Viterbi trellis.** Play / Step / Reset through the algorithm one word at a time, with back-pointer arrows into the current column and the back-traced best path highlighted at the end; hover any cell for its score.
- **Before / after charts** for every stage (accuracy, unknown-word accuracy, weighted F1) with the baseline as a reference line and a table view.
- **Confusion matrix and transition matrix** heatmaps with row/column highlighting on hover.
- **No server, no framework.** One HTML file, works from disk or GitHub Pages, light/dark theme aware.

## Technical Details

### Stages and results (test set, 971 sentences, 13,247 tokens)

| Stage | 14-tag accuracy | 14-tag OOV accuracy | 5-tag accuracy |
|---|---|---|---|
| Baseline — most frequent tag per word | 86.9 | 70.9 | 87.3 |
| 1. Original assignment (log-counts, floor `1e-12`) | 83.6 | 71.3 | 86.3 |
| 2. + Proper MLE (normalise counts) | 88.3 | 74.4 | 88.9 |
| 3. + Add-k smoothing (k tuned on dev) | 88.3 | 74.4 | 88.9 |
| 4. + Unknown-word model | 92.3 | 86.7 | 93.4 |
| 5. + Trigram HMM | **92.8** | **88.0** | **93.9** |

Key takeaways: the original model scored below the trivial baseline because unnormalised counts favour frequent tags; smoothing barely matters (Laplace k=1 actually hurts with a 22k-word vocabulary); the unknown-word model is what makes the difference on an agglutinative language; the most persistent errors are ADJ↔NOUN and VERB↔NOUN, which a bigram tag context cannot resolve.

### Reproducibility

- Split: `train_test_split(test_size=0.2, random_state=42)` on sentences; dev split for tuning: 10% of train with `random_state=7`.
- The JS decoder in the page and the Python decoder produce identical tag sequences on 300/300 checked test sentences, for both the final and the original model.

### Web Technologies

- **Frontend:** plain HTML/CSS/JS, inline SVG charts, CSS `color-mix` for heatmaps, `IntersectionObserver` scroll-spy; Google Fonts (Inter Tight / Inter / JetBrains Mono) with system fallbacks.
- **Build:** one Python script that inlines sparse model JSON into the template.
- **Hosting:** GitHub Pages from the `docs/` folder.

## Example Usage

From `demo.md` (final 14-tag model; `*` = word form never seen in training):

```
Bu/DET yazılım/NOUN 2019/NUM yılında/NOUN yaklaşık/ADJ üç/NUM milyon/NUM kullanıcıya/NOUN ulaştı/VERB ./PUNCT
Dün/NOUN akşam/NOUN arkadaşlarımla/NOUN sinemaya/NOUN gittik/VERB ve/CONJ çok/ADV güzel/ADJ bir/DET film/NOUN izledik/VERB ./PUNCT
```

Using the model from Python:

```python
from hmm import load_dataset, split_dataset, HMMTagger

train, test = split_dataset(load_dataset())
tagger = HMMTagger(k=0.01, unk_model=True).fit(train)
print(tagger.predict(["O", "kitabı", "okudun", "mu", "?"]))
# ['DET', 'NOUN', 'NOUN', 'PRT', 'PUNCT']   <- 'okudun' is a known limitation (VERB↔NOUN)
```

## License

Code is released under the [MIT License](LICENSE). The training data (Google Research Turkish Treebanks) is not included in this repository and is distributed under its own license — see [google-research-datasets/turkish-treebanks](https://github.com/google-research-datasets/turkish-treebanks). The embedded model in `docs/index.html` is derived from that data.

## Credits

Enes Çağlar
