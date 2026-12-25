# Demo — Turkish HMM POS Tagger

Five example sentences tagged by the final bigram HMM (14-tag model, trained on word forms). `*` marks a word form never seen in training, handled by the suffix-based unknown-word model. The last column shows where the original assignment model (unnormalised log-counts, no unknown-word model) disagreed; blank means both agree.

Tag set: NOUN, VERB, ADJ, ADV, PRON, DET, ADP, CONJ, NUM, PRT, PUNCT, AFFIX, ONOM, X.

Test-set accuracy: most-frequent-tag baseline 86.9% → final bigram 92.3% (trigram 92.8%); the original assignment model scored 83.6%. Unknown-word accuracy: baseline 70.9%, original 71.3%, final bigram 86.7%.

## 1. Dün akşam arkadaşlarımla sinemaya gittik ve çok güzel bir film izledik.

| Word | Tag (14) | Tag (5) | Original model |
|---|---|---|---|
| Dün | **NOUN** | NOUN |  |
| akşam | **NOUN** | NOUN |  |
| arkadaşlarımla* | **NOUN** | NOUN |  |
| sinemaya* | **NOUN** | NOUN |  |
| gittik* | **VERB** | ADJ | NOUN |
| ve | **CONJ** | NOUN |  |
| çok | **ADV** | ADV |  |
| güzel | **ADJ** | ADJ |  |
| bir | **DET** | NOUN |  |
| film | **NOUN** | NOUN |  |
| izledik* | **VERB** | VERB | NOUN |
| . | **PUNCT** | PUNCT |  |

Inline: `Dün/NOUN akşam/NOUN arkadaşlarımla/NOUN sinemaya/NOUN gittik/VERB ve/CONJ çok/ADV güzel/ADJ bir/DET film/NOUN izledik/VERB ./PUNCT`

## 2. İstanbul Boğazı, Karadeniz ile Marmara Denizi'ni birbirine bağlar.

| Word | Tag (14) | Tag (5) | Original model |
|---|---|---|---|
| İstanbul | **NOUN** | NOUN |  |
| Boğazı* | **NOUN** | NOUN |  |
| , | **PUNCT** | PUNCT |  |
| Karadeniz | **NOUN** | NOUN |  |
| ile | **ADP** | NOUN |  |
| Marmara* | **NOUN** | NOUN |  |
| Denizi'ni* | **NOUN** | NOUN |  |
| birbirine | **PRON** | NOUN |  |
| bağlar* | **VERB** | VERB |  |
| . | **PUNCT** | PUNCT |  |

Inline: `İstanbul/NOUN Boğazı/NOUN ,/PUNCT Karadeniz/NOUN ile/ADP Marmara/NOUN Denizi'ni/NOUN birbirine/PRON bağlar/VERB ./PUNCT`

## 3. Bu yazılım 2019 yılında yaklaşık üç milyon kullanıcıya ulaştı.

| Word | Tag (14) | Tag (5) | Original model |
|---|---|---|---|
| Bu | **DET** | NOUN |  |
| yazılım | **NOUN** | NOUN |  |
| 2019* | **NUM** | NOUN | NOUN |
| yılında | **NOUN** | NOUN |  |
| yaklaşık | **ADJ** | ADJ |  |
| üç | **NUM** | NOUN |  |
| milyon | **NUM** | NOUN | NOUN |
| kullanıcıya* | **NOUN** | NOUN |  |
| ulaştı | **VERB** | VERB |  |
| . | **PUNCT** | PUNCT |  |

Inline: `Bu/DET yazılım/NOUN 2019/NUM yılında/NOUN yaklaşık/ADJ üç/NUM milyon/NUM kullanıcıya/NOUN ulaştı/VERB ./PUNCT`

## 4. Kuantumsal dolanıklık fenomenini açıklayabilmek oldukça zordur.

| Word | Tag (14) | Tag (5) | Original model |
|---|---|---|---|
| Kuantumsal* | **ADJ** | ADJ | NOUN |
| dolanıklık* | **NOUN** | NOUN |  |
| fenomenini* | **NOUN** | NOUN |  |
| açıklayabilmek* | **NOUN** | NOUN |  |
| oldukça | **ADV** | ADV |  |
| zordur* | **VERB** | VERB |  |
| . | **PUNCT** | PUNCT |  |

Inline: `Kuantumsal/ADJ dolanıklık/NOUN fenomenini/NOUN açıklayabilmek/NOUN oldukça/ADV zordur/VERB ./PUNCT`

## 5. O kitabı okudun mu?

| Word | Tag (14) | Tag (5) | Original model |
|---|---|---|---|
| O | **DET** | NOUN |  |
| kitabı | **NOUN** | NOUN |  |
| okudun* | **NOUN** | NOUN |  |
| mu | **PRT** | VERB |  |
| ? | **PUNCT** | PUNCT |  |

Inline: `O/DET kitabı/NOUN okudun/NOUN mu/PRT ?/PUNCT`
