"""
Sıfırdan yazılmış HMM POS tagger'ları.

HMMTagger (bigram) yapılandırılabilir:
  normalize   : False -> orijinal ödevdeki gibi log(sayım) kullan (gerçek olasılık değil)
                True  -> sayımları gerçek olasılıklara normalize et (MLE)
  k           : add-k (Laplace) smoothing katsayısı (0 -> smoothing yok, taban değer floor kullanılır)
  unk_model   : True -> bilinmeyen kelimeler için sonek/biçim tabanlı imza modeli (TnT tarzı P(tag|imza)/P(tag))
  unk_alpha / unk_min_count : imza modelinin prior ağırlığı / bir imzanın kullanılması için asgari gözlem
  rare_threshold : eğitimde sayımı bu değerin altında/eşit olan kelimeler "nadir" sayılır ve imza tablosunu besler

TrigramHMMTagger: P(t_i | t_{i-2}, t_{i-1}) ile ikinci dereceden HMM; deleted interpolation ile
bigram/unigram'a geri çekilir. Emisyon tarafı HMMTagger ile aynı.

MostFrequentTagger: karşılaştırma için baseline (her kelimeye eğitimde en sık gördüğü etiket).
"""
import math
from collections import defaultdict, Counter
import numpy as np

START, END = "<START>", "<END>"
LOG_FLOOR = math.log(1e-12)


# ---------------------------------------------------------------- UNK imzaları
def _word_signatures(word):
    """Bir kelime için genelden özele imza listesi (en özel önce)."""
    if any(ch.isdigit() for ch in word):
        return ["<NUM>"]
    if not any(ch.isalnum() for ch in word):
        return ["<PUNCT>"]
    cap = "C" if word[0].isupper() else "l"
    w = word.lower()
    sigs = []
    for n in (3, 2, 1):
        if len(w) > n:
            sigs.append(f"<{cap}:-{w[-n:]}>")
    sigs.append(f"<{cap}>")
    return sigs


# ---------------------------------------------------------------- Baseline
class MostFrequentTagger:
    def __init__(self, default="NOUN"):
        self.default = default

    def fit(self, sentences):
        c = defaultdict(Counter)
        for s in sentences:
            for w, t in s:
                c[w][t] += 1
        self.best = {w: cnt.most_common(1)[0][0] for w, cnt in c.items()}
        self.vocab = set(self.best)
        return self

    def predict(self, words):
        return [self.best.get(w, self.default) for w in words]


# ---------------------------------------------------------------- Ortak emisyon tabanı
class _EmissionMixin:
    def _fit_emissions(self, sentences):
        self.k_ = self.k
        emis = defaultdict(Counter)
        tag_counts = Counter()
        word_counts = Counter()
        for s in sentences:
            for w, t in s:
                emis[t][w] += 1
                tag_counts[t] += 1
                word_counts[w] += 1

        self.tags = sorted(tag_counts)
        self.tag_idx = {t: i for i, t in enumerate(self.tags)}
        self.vocab = sorted(word_counts)
        self.word_idx = {w: i for i, w in enumerate(self.vocab)}
        self.tag_counts = tag_counts
        T, V = len(self.tags), len(self.vocab)

        # Emisyon matrisi (T x V), log uzayında
        E = np.zeros((T, V))
        for t, cnt in emis.items():
            for w, c in cnt.items():
                E[self.tag_idx[t], self.word_idx[w]] = c
        self.logE = self._to_log(E, axis=1)

        # Bilinmeyen kelime (imza) modeli (TnT tarzı):
        #   P(tag | imza) = (c(tag,imza) + alpha * P(tag | nadir)) / (c(imza) + alpha)
        #   emisyon ∝ P(tag | imza) / P(tag)        (Bayes; P(imza) tüm etiketlerde ortak olduğundan atılır)
        # Nadir kelimeler (sayım <= rare_threshold) bilinmeyen kelimelerin vekili olarak imza tablosunu besler.
        self.sig_logp = None
        if self.unk_model:
            sig_tag = defaultdict(Counter)      # sig -> tag -> count
            rare_tag = Counter()                # nadir tokenların etiket dağılımı (prior)
            for s in sentences:
                for w, t in s:
                    if word_counts[w] <= self.rare_threshold:
                        rare_tag[t] += 1
                        for sg in _word_signatures(w):
                            sig_tag[sg][t] += 1
            n_rare = sum(rare_tag.values())
            prior = np.array([rare_tag[t] / n_rare for t in self.tags])
            p_tag = np.array([tag_counts[t] / sum(tag_counts.values()) for t in self.tags])
            alpha = self.unk_alpha
            self.sig_min_count = self.unk_min_count
            self.sig_logp = {}
            for sg, cnt in sig_tag.items():
                tot = sum(cnt.values())
                if tot < self.sig_min_count:
                    continue
                c = np.array([cnt[t] for t in self.tags])
                p_tag_given_sig = (c + alpha * prior) / (tot + alpha)
                self.sig_logp[sg] = self._safe_log(p_tag_given_sig / p_tag)
            self.sig_logp["__default__"] = self._safe_log(prior / p_tag)

    @staticmethod
    def _safe_log(x):
        with np.errstate(divide="ignore"):
            L = np.log(x)
        L[~np.isfinite(L)] = LOG_FLOOR
        return L

    def _to_log(self, M, axis):
        """Sayım matrisini yapılandırmaya göre log-olasılığa (veya log-sayıma) çevirir."""
        if not self.normalize:
            with np.errstate(divide="ignore"):
                L = np.log(M)
            L[M == 0] = LOG_FLOOR
            return L
        if self.k > 0:
            M = M + self.k
        tot = M.sum(axis=axis, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            L = np.log(M / np.where(tot == 0, 1, tot))
        L[~np.isfinite(L)] = LOG_FLOOR
        return L

    def _emission_column(self, word):
        """Kelime için T boyutlu log-emisyon vektörü."""
        j = self.word_idx.get(word)
        if j is not None:
            return self.logE[:, j]
        if self.sig_logp is None:
            return np.full(len(self.tags), LOG_FLOOR)
        # Bilinmeyen kelime: yeterince gözlenmiş en özel imzadan genele geri çekil
        for sg in _word_signatures(word):
            if sg in self.sig_logp:
                return self.sig_logp[sg]
        return self.sig_logp["__default__"]


# ---------------------------------------------------------------- Bigram HMM
class HMMTagger(_EmissionMixin):
    def __init__(self, normalize=True, k=0.0, unk_model=False, rare_threshold=1, unk_alpha=1.0, unk_min_count=3):
        self.normalize, self.k, self.unk_model, self.rare_threshold = normalize, k, unk_model, rare_threshold
        self.unk_alpha, self.unk_min_count = unk_alpha, unk_min_count

    def fit(self, sentences):
        self._fit_emissions(sentences)
        T = len(self.tags)
        # Geçiş matrisi: satırlar [tags..., START], sütunlar [tags..., END]
        A = np.zeros((T + 1, T + 1))
        for s in sentences:
            prev = T  # START
            for _, t in s:
                cur = self.tag_idx[t]
                A[prev, cur] += 1
                prev = cur
            A[prev, T] += 1  # END
        L = self._to_log(A, axis=1)
        self.log_start = L[T, :T]
        self.log_end = L[:T, T]
        self.logA = L[:T, :T]
        return self

    def predict(self, words):
        """Vektörize Viterbi (numpy)."""
        n, T = len(words), len(self.tags)
        v = self.log_start + self._emission_column(words[0])
        back = np.zeros((n, T), dtype=int)
        for i in range(1, n):
            scores = v[:, None] + self.logA          # (prev, cur)
            back[i] = scores.argmax(0)
            v = scores.max(0) + self._emission_column(words[i])
        v = v + self.log_end
        best = int(v.argmax())
        path = [best]
        for i in range(n - 1, 0, -1):
            best = int(back[i, best])
            path.append(best)
        return [self.tags[i] for i in reversed(path)]

    # Orijinal ödevdeki saf-Python Viterbi'nin eşdeğeri (hız kıyası için)
    def predict_loop(self, words):
        n, T = len(words), len(self.tags)
        v = np.full((T, n), -math.inf)
        back = np.zeros((T, n), dtype=int)
        e0 = self._emission_column(words[0])
        for c in range(T):
            v[c, 0] = self.log_start[c] + e0[c]
        for i in range(1, n):
            e = self._emission_column(words[i])
            for c in range(T):
                best, bp = -math.inf, 0
                for p in range(T):
                    s = v[p, i - 1] + self.logA[p, c] + e[c]
                    if s > best:
                        best, bp = s, p
                v[c, i], back[c, i] = best, bp
        best, bt = -math.inf, 0
        for c in range(T):
            s = v[c, n - 1] + self.log_end[c]
            if s > best:
                best, bt = s, c
        path = [bt]
        for i in range(n - 1, 0, -1):
            bt = back[bt, i]
            path.append(bt)
        return [self.tags[i] for i in reversed(path)]


# ---------------------------------------------------------------- Trigram HMM
class TrigramHMMTagger(_EmissionMixin):
    def __init__(self, k=0.0, unk_model=False, rare_threshold=1, unk_alpha=1.0, unk_min_count=3):
        self.normalize, self.k, self.unk_model, self.rare_threshold = True, k, unk_model, rare_threshold
        self.unk_alpha, self.unk_min_count = unk_alpha, unk_min_count

    def fit(self, sentences):
        self._fit_emissions(sentences)
        T = len(self.tags)
        S = E_ = T                # START (önceki) ve END (sonraki) aynı ekstra indeksi paylaşır
        c3 = np.zeros((T + 1, T + 1, T + 1))   # [p2, p1, cur]  cur E_ olabilir
        c2 = np.zeros((T + 1, T + 1))
        c1 = np.zeros(T + 1)
        for s in sentences:
            p2, p1 = S, S
            seq = [self.tag_idx[t] for _, t in s] + [E_]
            for cur in seq:
                c3[p2, p1, cur] += 1
                c2[p1, cur] += 1
                c1[cur] += 1
                p2, p1 = p1, cur
        N = c1.sum()
        # Deleted interpolation (Brants 2000) ile lambda'lar
        l1 = l2 = l3 = 0.0
        for p2 in range(T + 1):
            for p1 in range(T + 1):
                for cur in range(T + 1):
                    c = c3[p2, p1, cur]
                    if c == 0:
                        continue
                    d3 = (c - 1) / (c2[p2, p1] - 1) if c2[p2, p1] > 1 else 0
                    d2 = (c2[p1, cur] - 1) / (c1[p1] - 1) if c1[p1] > 1 else 0
                    d1 = (c1[cur] - 1) / (N - 1)
                    m = max(d1, d2, d3)
                    if m == d3: l3 += c
                    elif m == d2: l2 += c
                    else: l1 += c
        tot = l1 + l2 + l3
        self.lambdas = (l1 / tot, l2 / tot, l3 / tot)

        with np.errstate(divide="ignore", invalid="ignore"):
            p3 = np.where(c2[:, :, None] > 0, c3 / np.where(c2[:, :, None] == 0, 1, c2[:, :, None]), 0)
            p2m = np.where(c1[:, None] > 0, c2 / np.where(c1[:, None] == 0, 1, c1[:, None]), 0)
            p1v = c1 / N
        P = self.lambdas[2] * p3 + self.lambdas[1] * p2m[None, :, :] + self.lambdas[0] * p1v[None, None, :]
        with np.errstate(divide="ignore"):
            self.logA3 = np.log(P)
        self.logA3[~np.isfinite(self.logA3)] = LOG_FLOOR
        self.S, self.E = S, E_
        return self

    def predict(self, words):
        n, T = len(words), len(self.tags)
        S, E_ = self.S, self.E
        A = self.logA3
        # t=0: durum (p1=START, c)
        v0 = A[S, S, :T] + self._emission_column(words[0])
        if n == 1:
            return [self.tags[int((v0 + A[S, :T, E_]).argmax())]]
        # t=1: durum (c0, c1)
        v = v0[:, None] + A[S, :T, :T] + self._emission_column(words[1])[None, :]
        backs = []
        for i in range(2, n):
            # scores[p2, p1, c] = v[p2, p1] + A[p2, p1, c]
            scores = v[:, :, None] + A[:T, :T, :T]
            bp = scores.argmax(0)                    # (p1, c) -> en iyi p2
            v = scores.max(0) + self._emission_column(words[i])[None, :]
            backs.append(bp)
        v = v + A[:T, :T, E_]
        p1, c = np.unravel_index(int(v.argmax()), v.shape)
        path = [c, p1]
        for bp in reversed(backs):
            p2 = int(bp[p1, c])
            path.append(p2)
            p1, c = p2, p1
        return [self.tags[i] for i in reversed(path)]


# ---------------------------------------------------------------- Web için dışa aktarma
def export_json(model, path):
    """Bigram HMMTagger'ı JS Viterbi'nin doğrudan kullanabileceği JSON'a yazar."""
    import json
    if not isinstance(model, HMMTagger):
        raise TypeError("Sadece bigram HMMTagger dışa aktarılabilir")
    obj = {
        "tags": model.tags,
        "log_start": model.log_start.tolist(),
        "log_end": model.log_end.tolist(),
        "logA": model.logA.tolist(),
        "vocab": model.vocab,
        "logE": [[round(x, 4) for x in row] for row in model.logE.T.tolist()],  # kelime -> etiket sırası
        "unk": None if model.sig_logp is None else {sg: [round(float(x), 4) for x in v] for sg, v in model.sig_logp.items()},
        "config": {"k": model.k, "unk_model": model.unk_model, "rare_threshold": model.rare_threshold},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    return path
