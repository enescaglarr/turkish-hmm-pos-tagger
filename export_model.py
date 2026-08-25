"""Web sayfası için en iyi bigram modelleri JSON'a yazar (results/model_14.json, results/model_5.json)."""
import json
from hmm import load_dataset, split_dataset, filter_tags, HMMTagger, export_json
from hmm.data import FIVE_TAGS

best_k = json.load(open("results/results.json"))["meta"]["best_k"]["unk"]
data = load_dataset(); train, _ = split_dataset(data)
export_json(HMMTagger(k=best_k["14 etiket"], unk_model=True).fit(train), "results/model_14.json")
export_json(HMMTagger(k=best_k["5 etiket"], unk_model=True).fit(filter_tags(train, FIVE_TAGS)), "results/model_5.json")
print("yazıldı: results/model_14.json, results/model_5.json")
