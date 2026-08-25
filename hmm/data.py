"""Veri okuma, birleştirme, bölme ve etiket filtreleme."""
from sklearn.model_selection import train_test_split

FIVE_TAGS = ["ADJ", "ADV", "NOUN", "VERB", "PUNCT"]


def read_conll(file_path, mode="form"):
    """CoNLL-U dosyasını [(kelime, etiket), ...] cümle listesine çevirir.

    mode="lemma": ödevdeki orijinal davranış — 3. sütun (LEMMA); '_' satırları atlanır.
    mode="form" : 2. sütun (FORM). Bu treebank kelimeleri çekim gruplarına (IG) böler
                  (SpaceAfter=No ile işaretli parçalar); parçalar tam kelimeye birleştirilir,
                  kelimenin POS'u son IG'nin POS'udur (Türkçe IG treebank'lerinde standart).
    """
    sentences, sentence = [], []
    pending = None  # (parçalar, son_pos) — SpaceAfter=No ile devam eden kelime

    def flush_word():
        nonlocal pending
        if pending:
            sentence.append(("".join(pending[0]), pending[1]))
            pending = None

    with open(file_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("#"):
                continue
            if not line:
                flush_word()
                if sentence:
                    sentences.append(sentence)
                    sentence = []
                continue
            cols = line.split("\t")
            if len(cols) <= 3:
                continue
            if mode == "lemma":
                word, tag = cols[2], cols[3]
                if word == "_":
                    continue
                sentence.append((word, tag))
                continue
            form, tag = cols[1], cols[3]
            misc = cols[9] if len(cols) > 9 else ""
            # Noktalama ayrı token kalır: bekleyen kelimeyi kapat, noktalamayı birleştirme
            if tag == "PUNCT" or (pending is not None and pending[1] == "PUNCT"):
                flush_word()
            if pending is None:
                pending = ([form], tag)
            else:
                pending = (pending[0] + [form], tag)
            if "SpaceAfter=No" not in misc or tag == "PUNCT":
                flush_word()
    flush_word()
    if sentence:
        sentences.append(sentence)
    return sentences


def load_dataset(paths=("web.conllu", "wiki.conllu"), mode="form"):
    data = []
    for p in paths:
        data += read_conll(p, mode=mode)
    return data


def split_dataset(sentences, test_size=0.2, random_state=42):
    return train_test_split(sentences, test_size=test_size, random_state=random_state, shuffle=True)


def filter_tags(sentences, tag_list):
    """Sadece tag_list içindeki etiketlere sahip tokenları tutar; boş cümleleri atar."""
    keep = set(tag_list)
    out = []
    for sent in sentences:
        f = [(w, t) for w, t in sent if t in keep]
        if f:
            out.append(f)
    return out
