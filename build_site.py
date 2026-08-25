"""site/template.html + results/*.json  ->  docs/index.html (tek dosya, statik)."""
import json, math
from hmm import load_dataset, split_dataset, filter_tags, HMMTagger
from hmm.data import FIVE_TAGS

results = json.load(open("results/results.json"))
best_k = results["meta"]["best_k"]["unk"]
data = load_dataset(); train, _ = split_dataset(data)


def sparse(model):
    """Emisyonları seyrek sakla: her etiket için 'görülmemiş' değeri + sadece görülen (kelime,etiket) çiftleri."""
    T = len(model.tags)
    unseen = model.logE.min(axis=1)                      # add-k ile tüm görülmemişler satırda eşit
    emit = {}
    for j, w in enumerate(model.vocab):
        col = model.logE[:, j]
        ent = {str(i): round(float(col[i]), 2) for i in range(T) if col[i] > unseen[i] + 1e-9}
        emit[w] = ent
    return {
        "tags": model.tags,
        "logStart": [round(float(x), 3) for x in model.log_start],
        "logEnd": [round(float(x), 3) for x in model.log_end],
        "logA": [[round(float(x), 3) for x in r] for r in model.logA],
        "unseen": [round(float(x), 3) for x in unseen],
        "emit": emit,
        "unk": None if model.sig_logp is None else {sg: [round(float(x), 3) for x in v] for sg, v in model.sig_logp.items()},
        "k": model.k,
    }


m14 = HMMTagger(k=best_k["14 etiket"], unk_model=True).fit(train)
m5 = HMMTagger(k=best_k["5 etiket"], unk_model=True).fit(filter_tags(train, FIVE_TAGS))
# Ödevdeki orijinal model (log-sayım, smoothing yok, UNK yok) — canlı karşılaştırma için
m_orig = HMMTagger(normalize=False).fit(train)
orig = sparse(m_orig)              # logE = log(count) olduğundan emit değerleri exp() ile ham sayımı da verir
orig["unk"] = None
payload = {"models": {"14": sparse(m14), "5": sparse(m5), "orig": orig}, "results": results}
blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

html = open("site/template.html", encoding="utf-8").read().replace("__DATA__", blob)
open("docs/index.html", "w", encoding="utf-8").write(html)
print(f"docs/index.html yazıldı ({len(html)/1e6:.2f} MB; veri {len(blob)/1e6:.2f} MB)")
