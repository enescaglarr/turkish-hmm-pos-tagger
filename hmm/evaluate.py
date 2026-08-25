"""Accuracy / macro-F1 / confusion matrix + OOV (bilinmeyen kelime) accuracy."""
import time
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def evaluate(tagger, test_sentences, vocab=None):
    gold, pred = [], []
    oov_gold, oov_pred = [], []
    t0 = time.perf_counter()
    for sent in test_sentences:
        words = [w for w, _ in sent]
        tags = [t for _, t in sent]
        p = tagger.predict(words)
        gold.extend(tags)
        pred.extend(p)
        if vocab is not None:
            for w, g, pp in zip(words, tags, p):
                if w not in vocab:
                    oov_gold.append(g)
                    oov_pred.append(pp)
    elapsed = time.perf_counter() - t0
    labels = sorted(set(gold) | set(pred))
    res = {
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, average="macro"),
        "weighted_f1": f1_score(gold, pred, average="weighted"),
        "labels": labels,
        "confusion": confusion_matrix(gold, pred, labels=labels).tolist(),
        "seconds": elapsed,
        "n_tokens": len(gold),
    }
    if oov_gold:
        res["oov_accuracy"] = accuracy_score(oov_gold, oov_pred)
        res["oov_rate"] = len(oov_gold) / len(gold)
    return res
