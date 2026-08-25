"""
Her iyileştirmeyi sırayla uygular ve ölçer. Sonuçlar results/results.json'a yazılır.

Aşamalar:
  0 baseline   : en sık etiket (kelime bilinmiyorsa NOUN)
  1 original   : ödevdeki hali — log(sayım) + 1e-12 taban
  2 normalize  : gerçek MLE olasılıkları
  3 smoothing  : add-k (k dev setinde seçilir)
  4 unk        : + sonek/biçim tabanlı bilinmeyen kelime modeli
  5 trigram    : + ikinci dereceden geçişler (deleted interpolation)
  6 speed      : saf-Python Viterbi vs numpy (aynı model, sadece hız)
"""
import json, time, os
MODE = os.environ.get("HMM_MODE", "form")   # "form" (gerçek kelimeler) | "lemma" (ödevdeki orijinal okuma)
from hmm import load_dataset, split_dataset, filter_tags, HMMTagger, TrigramHMMTagger, MostFrequentTagger, evaluate
from hmm.data import FIVE_TAGS

data = load_dataset(mode=MODE)
print(f"[veri modu: {MODE}] {len(data)} cümle")
train, test = split_dataset(data)
# Hiperparametre seçimi için train içinden dev ayır (test'e hiç bakılmaz)
train_core, dev = split_dataset(train, test_size=0.1, random_state=7)

sets = {
    "14 etiket": (train, test, train_core, dev),
    "5 etiket": (filter_tags(train, FIVE_TAGS), filter_tags(test, FIVE_TAGS),
                 filter_tags(train_core, FIVE_TAGS), filter_tags(dev, FIVE_TAGS)),
}
K_GRID = [0.001, 0.01, 0.1, 0.5, 1.0]
results = {"stages": [], "tuning": {}, "speed": {}}


def run(name, make, note=""):
    row = {"stage": name, "note": note, "sets": {}}
    for sname, (tr, te, _, _) in sets.items():
        m = make().fit(tr)
        r = evaluate(m, te, vocab=set(m.vocab))
        row["sets"][sname] = r
        print(f"  {sname:10s} acc={r['accuracy']:.4f}  f1={r['macro_f1']:.4f}  "
              f"oov_acc={r.get('oov_accuracy', float('nan')):.4f}  ({r['seconds']:.1f}s)")
    results["stages"].append(row)
    return row


def tune(sname, make_k):
    """Dev setinde en iyi k'yi seç."""
    _, _, trc, dv = sets[sname]
    best = None
    for k in K_GRID:
        acc = evaluate(make_k(k).fit(trc), dv)["accuracy"]
        results["tuning"].setdefault(sname, {})[str(k)] = acc
        if best is None or acc > best[1]:
            best = (k, acc)
    print(f"  [{sname}] k grid:", {k: round(results['tuning'][sname][str(k)], 4) for k in K_GRID}, "->", best[0])
    return best[0]


print("0) Baseline: en sık etiket")
run("0 baseline", MostFrequentTagger, "Her kelimeye eğitimde en sık aldığı etiket; bilinmeyen -> NOUN")

print("1) Orijinal (log-sayım, smoothing yok)")
run("1 original", lambda: HMMTagger(normalize=False), "Ödevdeki hali: log(count) + 1e-12 taban")

print("2) Normalize edilmiş MLE")
run("2 normalize", lambda: HMMTagger(normalize=True), "count/total ile gerçek olasılıklar, smoothing yok")

print("3) Add-k smoothing (k dev setinde seçildi)")
best_k = {s: tune(s, lambda k: HMMTagger(k=k)) for s in sets}
row = {"stage": "3 smoothing", "note": f"add-k; k={best_k}", "sets": {}}
for sname, (tr, te, _, _) in sets.items():
    m = HMMTagger(k=best_k[sname]).fit(tr)
    r = evaluate(m, te, vocab=set(m.vocab)); row["sets"][sname] = r
    print(f"  {sname:10s} acc={r['accuracy']:.4f}  f1={r['macro_f1']:.4f}  oov_acc={r['oov_accuracy']:.4f}")
results["stages"].append(row)

print("4) + Bilinmeyen kelime (sonek) modeli")
best_k_unk = {s: tune(s, lambda k: HMMTagger(k=k, unk_model=True)) for s in sets}
row = {"stage": "4 unk", "note": f"add-k + sonek/biçim imzaları; k={best_k_unk}", "sets": {}}
for sname, (tr, te, _, _) in sets.items():
    m = HMMTagger(k=best_k_unk[sname], unk_model=True).fit(tr)
    r = evaluate(m, te, vocab=set(m.vocab)); row["sets"][sname] = r
    print(f"  {sname:10s} acc={r['accuracy']:.4f}  f1={r['macro_f1']:.4f}  oov_acc={r['oov_accuracy']:.4f}")
results["stages"].append(row)

print("5) Trigram HMM + unk")
best_k_tri = {s: tune(s, lambda k: TrigramHMMTagger(k=k, unk_model=True)) for s in sets}
row = {"stage": "5 trigram", "note": f"trigram (deleted interpolation) + unk; k={best_k_tri}", "sets": {}}
for sname, (tr, te, _, _) in sets.items():
    m = TrigramHMMTagger(k=best_k_tri[sname], unk_model=True).fit(tr)
    r = evaluate(m, te, vocab=set(m.vocab)); r["lambdas"] = [float(x) for x in m.lambdas]
    row["sets"][sname] = r
    print(f"  {sname:10s} acc={r['accuracy']:.4f}  f1={r['macro_f1']:.4f}  oov_acc={r['oov_accuracy']:.4f}  lambdas={[round(x,3) for x in m.lambdas]}")
results["stages"].append(row)

print("6) Hız: saf-Python Viterbi vs numpy (14 etiket, aşama-4 modeli, ilk 500 test cümlesi)")
tr, te, _, _ = sets["14 etiket"]
m = HMMTagger(k=best_k_unk["14 etiket"], unk_model=True).fit(tr)
sub = te[:500]
t0 = time.perf_counter(); loop_out = [m.predict_loop([w for w, _ in s]) for s in sub]; t_loop = time.perf_counter() - t0
t0 = time.perf_counter(); vec_out = [m.predict([w for w, _ in s]) for s in sub]; t_vec = time.perf_counter() - t0
same = all(a == b for a, b in zip(loop_out, vec_out))
results["speed"] = {"loop_seconds": t_loop, "numpy_seconds": t_vec, "speedup": t_loop / t_vec, "identical_output": same, "n_sentences": len(sub)}
print(f"  loop={t_loop:.2f}s  numpy={t_vec:.2f}s  speedup={t_loop/t_vec:.1f}x  identical={same}")

results["meta"] = {"n_sentences": len(data), "n_train": len(train), "n_test": len(test),
                   "random_state": 42, "k_grid": K_GRID, "best_k": {"smoothing": best_k, "unk": best_k_unk, "trigram": best_k_tri}}
results["meta"]["mode"] = MODE
out = "results/results.json" if MODE == "form" else f"results/results_{MODE}.json"
json.dump(results, open(out, "w"), indent=2, ensure_ascii=False)
print("yazıldı:", out)

print("\n== ÖZET (test seti) ==")
print(f"{'Aşama':14s} | {'14 acc':>7s} {'14 mF1':>7s} {'14 wF1':>7s} {'14 OOV':>7s} | {'5 acc':>7s} {'5 mF1':>7s} {'5 wF1':>7s} {'5 OOV':>7s}")
for r in results["stages"]:
    a, b = r["sets"]["14 etiket"], r["sets"]["5 etiket"]
    print(f"{r['stage']:14s} | {a['accuracy']:.4f}  {a['macro_f1']:.4f}  {a['weighted_f1']:.4f}  {a.get('oov_accuracy',0):.4f} | {b['accuracy']:.4f}  {b['macro_f1']:.4f}  {b['weighted_f1']:.4f}  {b.get('oov_accuracy',0):.4f}")
