# Turkish HMM POS Tagger

Part-of-speech tagging for Turkish with a Hidden Markov Model written from scratch (a Natural Language Processing course assignment), followed by five
measured improvements and a static web page with an in-browser demo.

**Results (test set, 14 tags, real word forms):** original assignment 83.7% → final 92.8% accuracy; unknown-word accuracy
71.3% → 88.0% thanks to a TnT-style suffix model. See `REPORT.md` for the full before/after breakdown.

**Data note:** the reader supplied with the assignment used the CoNLL-U *lemma* column. This repo reads the *word form* column
and merges the treebank's inflectional-group pieces back into whole words (`hmm/data.py`, `mode="form"`), which is what makes
the live demo meaningful. `HMM_MODE=lemma python experiments.py` reproduces the lemma-based numbers (`results/results_lemma.json`).

## Layout

- `hmm/` — modular code: data loading, bigram/trigram HMM, evaluation, JSON export
- `experiments.py` — runs the six improvement stages and writes `results/results.json`
- `REPORT.md` — before/after report (in Turkish)
- `demo.md` — five example sentences with the model's output, for embedding elsewhere
- `build_site.py` + `site/template.html` — builds the single-file `docs/index.html` (models embedded as sparse JSON, Viterbi in JS)
- `docs/og.png` — Open Graph preview image used when the page link is shared
- `assignment/` — the original course assignment (notebook + script), untouched; note it reads the lemma column

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python experiments.py   # re-run all stages (~2 min), updates results/
.venv/bin/python build_site.py    # regenerate docs/index.html
open docs/index.html              # no server needed
```

Requires `web.conllu` and `wiki.conllu` from
[google-research-datasets/turkish-treebanks](https://github.com/google-research-datasets/turkish-treebanks/tree/master/data)
in the project root.

## The page

- Live tagger (14-tag and 5-tag models) with a "why this tag?" panel per word and a side-by-side comparison with the original assignment model
- Animated Viterbi trellis (play / step / reset) with back-pointer arrows and the back-traced best path
- Before/after charts for every improvement stage, confusion matrix and transition matrix heatmaps
- No server, no framework: one HTML file, dark/light theme aware

## Publish

GitHub → Settings → Pages → Source: `main` branch, `/docs` folder.
To show a "Source ↗" link in the page's nav, set `REPO_URL` at the top of the script in `site/template.html` and rebuild.

## License

Code is released under the [MIT License](LICENSE). The training data (Google Research Turkish Treebanks) is not
included in this repository and is distributed under its own license — see
[google-research-datasets/turkish-treebanks](https://github.com/google-research-datasets/turkish-treebanks).
The embedded model in `docs/index.html` is derived from that data.
