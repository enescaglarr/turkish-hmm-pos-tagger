# HMM POS Tagger — İyileştirme Raporu (Öncesi / Sonrası)

Veri: Google Turkish Treebanks (web + wiki), 4 851 cümle; %80/%20 bölme, `random_state=42`
(3 880 eğitim / 971 test cümlesi). Hiperparametreler (add-k'nın `k`'sı) test setine bakılmadan, eğitim
setinden ayrılan %10'luk dev setinde seçildi. Tüm sayılar `experiments.py` çıktısıdır
(`results/results.json`, `results/run.log`).

## Önemli: veri okuma düzeltmesi (lemma → kelime)

Ödevle verilen okuma kodu CoNLL-U'nun 3. sütununu (**LEMMA**: `kiloyla → kilo`) alıyordu; yani ödevdeki
model kök dizileri üzerinde eğitilip değerlendirilmişti. Bu rapor ve web sayfası 2. sütunu (**FORM**, gerçek
kelime) kullanır; treebank'in çekim grubu (IG) parçaları (`SpaceAfter=No`) tam kelimeye birleştirilir ve
kelimenin etiketi son IG'nin etiketidir. Etkisi büyük:

| | lemma (ödev) | form (bu rapor) |
|---|---|---|
| Eğitim sözlüğü | 8 064 | 21 760 |
| Test'te görülmemiş token oranı | %9.2 | **%32.3** |

Türkçe eklemeli olduğundan yüzey biçimleri çok daha seyrek; bilinmeyen kelime modeli bu yüzden belirleyici
iyileştirme oldu. Lemma tabanlı eski sonuçlar `results/results_lemma.json`'da saklanıyor
(`HMM_MODE=lemma python experiments.py` ile yeniden üretilir).

## Özet tablo (test seti, 13 247 token)

| Aşama | 14 acc | 14 macro-F1 | 14 weighted-F1 | 14 OOV acc | 5 acc | 5 OOV acc |
|---|---|---|---|---|---|---|
| 0 Baseline (en sık etiket) | 0.8691 | 0.8377 | 0.8600 | 0.7094 | 0.8735 | 0.7326 |
| **1 Orijinal ödev** (log-sayım) | **0.8365** | 0.7433 | 0.8235 | 0.7134 | **0.8634** | 0.7251 |
| 2 + Normalize (gerçek MLE) | 0.8826 | 0.8547 | 0.8804 | 0.7442 | 0.8889 | 0.7717 |
| 3 + Add-k smoothing | 0.8829 | 0.8539 | 0.8807 | 0.7442 | 0.8889 | 0.7717 |
| 4 + Bilinmeyen kelime modeli | 0.9228 | 0.8849 | 0.9222 | 0.8672 | 0.9343 | 0.8907 |
| **5 + Trigram HMM** | **0.9280** | **0.8921** | **0.9275** | **0.8801** | **0.9392** | **0.9012** |

**Net kazanç (orijinal → final):** 14 etiket **0.837 → 0.928** (+9.2 puan, hata oranı %16.4 → %7.2),
5 etiket **0.863 → 0.939** (+7.6 puan). Bilinmeyen kelimelerde 0.713 → 0.880.

## Aşama aşama ne değişti, neden

### 1 → 2: Sayımları gerçek olasılığa çevirmek (+4.6 puan)
Orijinal kod `log(count)` kullanıyordu; satır toplamına bölünmeyen sayımlar sık etiketlere (NOUN) haksız
avantaj verir. Orijinal model bu yüzden "en sık etiket" baseline'ının (0.869) bile altındaydı (0.837).
`count / row_total` ile 0.883'e çıktı. OOV doğruluğu hâlâ 0.74: bilinmeyen kelimeler sabit taban
olasılıkla ele alınıyor ve test tokenlarının üçte biri bilinmeyen olduğundan baskın hata kaynağı bu.

### 2 → 3: Add-k smoothing (≈0)
Dev setinde k ∈ {0.001, 0.01, 0.1, 0.5, 1}; en iyisi k=0.001, etkisi ihmal edilebilir. Laplace (k=1)
**zarar** veriyor (dev acc 0.927 → 0.887): 22k kelimelik dağarcıkta her etikete 22k sahte sayım eklemek
emisyonları düzleştiriyor.

### 3 → 4: Bilinmeyen kelime modeli (+4.0 puan, OOV +12 puan) — en büyük kazanç
İmza: `<NUM>`, `<PUNCT>`, ya da büyük/küçük harf + son 3/2/1 harf (`<l:-lar>`, `<C:-de>`). Eğitimde 1 kez
görülen kelimeler bilinmeyenlerin vekili olarak imza tablosunu besler. TnT (Brants 2000) formülasyonu:
`P(t|imza) = (c(t,imza) + α·P(t|nadir)) / (c(imza) + α)`, emisyon ∝ `P(t|imza)/P(t)`.
(İlk denemem, `P(imza|t)` etiket başına normalize, sabit-NOUN kuralından kötüydü; prior'lu sürüm çözdü.)
Türkçe eklerinin POS bilgisini taşıması (`-dı/-di` → VERB, `-lar/-ler` → NOUN, rakam → NUM) bu adımı
en etkili adım yapıyor.

### 4 → 5: Trigram HMM (+0.5 puan)
`P(t_i | t_{i-2}, t_{i-1})`, deleted interpolation ile bigram/unigram'a geri çekilme; öğrenilen ağırlıklar
(λ1, λ2, λ3) = (0.16, 0.35, 0.49). Kazanç küçük ama artık ölçülebilir; veri küçük (53k token) ve Türkçe'de
sözcük sırası esnek. Web demosu bigram modeli kullanır (JS'e taşıma basitliği; fark 0.5 puan).

### Vektörize Viterbi (hız)
Aynı model, 500 test cümlesi: saf-Python döngü 0.62 s → numpy 0.05 s (**13×**), çıktılar birebir aynı.
Aynı formülasyon sayfadaki JavaScript Viterbi'de; JS çıktısı Python ile 300/300 test cümlesinde aynı.

## Hata analizi (final bigram, 14 etiket)
En sık karışmalar: ADJ→NOUN (161), NOUN→ADJ (113), VERB→NOUN (109), NOUN→VERB (100). Türkçe'de sıfatlar
serbestçe isim gibi kullanılır; fiilimsiler (isim-fiil, sıfat-fiil) VERB–NOUN sınırını bulanıklaştırır.
Bigram bağlamı bunu çözemiyor; ayırt edici bir model (averaged perceptron / CRF) gerekir.

## Baseline'ın gösterdiği
"En sık etiket" 0.869 ile orijinal HMM'yi 3 puan geçiyor; final HMM onu 6 puan geçiyor. Kelimenin kendisi
bilginin çoğunu taşıyor; HMM'nin katkısı belirsiz ve bilinmeyen kelimelerde.

## Kalan sınırlamalar / sonraki adımlar
- İmza modeli son 3 harfe bakıyor; morfolojik analiz (Zemberek vb.) OOV'yi daha da iyileştirir.
- Tek 80/20 bölme; 5-fold CV ile ±std verilirse +0.5 puanlık trigram kazancının güveni netleşir.
- Ayırt edici tagger (perceptron/CRF) ADJ↔NOUN ve VERB↔NOUN karışmaları için asıl adım.

## Dosyalar
- `hmm/data.py` (form/lemma okuma), `hmm/model.py`, `hmm/evaluate.py` — modüler kod
- `experiments.py` — tüm aşamalar → `results/results.json` (+ `HMM_MODE=lemma` → `results_lemma.json`)
- `build_site.py` + `site/template.html` → `docs/index.html`; `demo.md` — örnek çıktılar
- `assignment/` — orijinal ödev (notebook + script), dokunulmadı
