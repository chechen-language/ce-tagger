---
language:
  - ce
license: mit
library_name: ce-tagger
pipeline_tag: token-classification
tags:
  - chechen
  - code-switching
  - language-identification
  - loanwords
  - corpus-cleaning
---

# ce_ru_tagger, version 3

Marks the words of a Chechen text that are not Chechen: Russian speech, and loans that no dictionary attests. Built
for cleaning Chechen corpora before a frequency wordlist is made. It ships inside the Python package
[`ce-tagger`](https://github.com/chechen-language/ce-tagger).

| | |
| --- | --- |
| Kind of model | word lexicons, two character 5-gram models, three logistic regressions; not a neural network |
| File | `ce_ru_tagger.json.gz`, 7.7 MB, gzip-compressed JSON (no pickle: loading it runs no code) |
| Needs | Python 3.10+, standard library only |
| Speed | about 10 000 words per second on one core; loads in 1.5 s; about 340 MB of memory |
| Script | Chechen Cyrillic |
| Output per word | probability of "not Chechen", mark, kind (`ru` or `other`), whether the dictionaries attest the word |
| Threshold | 0.3 |
| Built | 2026-11-28 |

## What the model decides

The rule it implements (in force since 2026-11-26):

- **Russian speech is not Chechen**: a reply, a quotation, a title, a Russian word dropped into a Chechen phrase.
  Decided for each place in the text.
- **A loan counts as Chechen only if a dictionary attests it**, itself or as a form of a listed word (`машен`,
  `школехь`, `районерчу`). A loan the dictionaries do not attest is marked: kind `ru` if it came from or through
  Russian (`урканаш`, `райцентре`), kind `other` if it came from another language (`биллахӏ`, `яраббий`).
- A Chechen formation on a Russian root is marked unless the word itself is listed (`бригадхо`, `гитлерхойн`).
  A Chechen formation on a root from another language is Chechen (`ӏеламчаш`).
- Names are neither protected nor hunted, and are left out of the scores.

Which error is worse was a deliberate choice. The dictionaries are incomplete (of the largest, one volume of ten
exists), so some legitimate loans are marked. That was accepted in order to pass as few foreign words as possible.
When in doubt, the labels mark.

## How to use

```bash
pip install ce-tagger
ce-tagger corpus.json.gz -o cleaned.json.gz --marked marked.tsv --review review.tsv
```

```python
from ce_tagger import Tagger

tagger = Tagger()                       # or Tagger("ce_ru_tagger.json.gz")
for token in tagger.tag(text).marked:
    print(token.word, token.kind, token.p)
```

## How it works

For each word the model gathers evidence, then two classifiers decide.

1. **What is known about the word.** How often it occurs in Chechen text and as a foreign word in the training
   corpus; how often in a Russian reference list; how Chechen or Russian its letters look (character 5-grams);
   whether the dictionaries attest it (listed, a form of a listed word, or not). For a word the dictionaries do not
   attest: whether it starts with a Russian word, whether it begins or ends with a listed form, and its letters.
2. **Where it stands.** The same evidence for two neighbours on each side, punctuation around the word, whether it
   is inside quotes, capitalisation.
3. **Stage 1** is a logistic regression over all of this. **Stage 2** repeats it with the stage-1 probabilities of
   three neighbours on each side, so that a short homograph (`и`, `а`, `я`, `да`) follows the words around it.
4. A third classifier names the kind of a marked word from its letters.

Every decision can be traced to its features. The model has no notion of meaning: a word it has never seen and no
dictionary lists is judged by its shape and its neighbours only.

## Training data

- **Corpus:** the Bukhia corpus of Chechen fiction, folklore and essays: 654 documents, 653 000 words. One document
  (orthography rules) is left out.
- **Labels for Russian speech:** made by Gemini 4 Hydrogen, word by word in running text, on a third of the corpus
  (1 199 passages): the places where an earlier statistical filter saw Russian or a rare Russian-looking word.
  3 115 words are Russian speech.
  A random sample of the rest was checked the same way: 0 Russian words in 12 861.
- **Labels for loans:** each of the 23 738 different corpus words that the dictionaries do not attest went to
  Gemini 4 Hydrogen with two or three examples, in two independent passes: native, from Russian, from another
  language, a name, not a word. The passes gave the same group for 98.9% of the words. Where they differed, the word
  was marked. For the words that came out as loans the model then named the initial form, again twice; a word whose
  initial form the dictionaries attest in both passes went back to Chechen (362 words). Result: 942 words from
  Russian and 360 from another language, together 0.34% of the text.
- **One book more:** the released tool, with its origin check on, was run on a book of short prose outside the
  corpus. 2 366 words of that book which the model did not know were judged the same way and added: 268 loans and 2 042
  native words, names and forms of listed words. The other words of the book were not used for training, and four
  stories of it were set aside as a test.
- **Dictionaries:** word forms from 12 dictionary titles. A quotation from fiction inside a dictionary entry does
  not count as attestation; an example written by the dictionary's authors does.
- **Russian reference:** word counts from six Russian corpora of the Leipzig Corpora Collection (news, web,
  Wikipedia; 6.3 million words).

A native speaker checked the large model on a blind sample: on the 84 words where the question applied, his answer
and the model's were the same. That is the only human check so far.

## Evaluation

Five-fold cross-validation by document: each document is tagged by a model that has seen no part of it. **All
figures are agreement with Gemini 4 Hydrogen's labels, not accuracy against a native-speaker gold standard.**

"New word" means the word occurs nowhere in the training folds with a label. On a new corpus this is the row that
matters: the model has only the shape of the word to go by.

| Not Chechen: found | P > 0.2 | **P > 0.3** | P > 0.5 |
| --- | --- | --- | --- |
| Russian speech (2 917 words) | 96.8% | **96.2%** | 94.8% |
| Loan from Russian, word seen in training (185) | 98.9% | **98.9%** | 98.4% |
| Loan from Russian, new word (1 659) | 77.3% | **72.4%** | 62.1% |
| Loan from another language, word seen in training (277) | 96.0% | **96.0%** | 95.7% |
| Loan from another language, new word (536) | 34.3% | **28.7%** | 22.0% |

| Chechen: marked by mistake | P > 0.2 | **P > 0.3** | P > 0.5 |
| --- | --- | --- | --- |
| Word the dictionaries attest (593 663) | 156 | **110** | 76 |
| Native word the dictionaries do not attest, new word (18 497) | 3.2% | **2.1%** | 1.1% |
| All Chechen words (626 030) | 0.121% | **0.082%** | 0.045% |
| Names, for information (24 080) | 4.7% | **3.6%** | 2.2% |

The kind of a marked word is right for 97.3% of the words from Russian and 83.4% of the words from another language.

### Held-out stories

Four stories of the added book (11 000 words) were never used for training. On the 497 word occurrences there that
Gemini 4 Hydrogen judged:

| | Version 2 | Version 3 |
| --- | --- | --- |
| Native word or name marked by mistake (472) | 14 | 4 |
| Loan found (25) | 17 | 18 |

The stories hold too few loans to measure how many are found. What the table shows is fewer false marks on new
native words of the same author.

### What learning one more book changed

Between version 2 and version 3 the figures for new words stayed the same within a point or two. Learning a book
makes the model remember the words of that book. It does not teach it to recognise an unknown loan from Arabic or a
Turkic language in the next book.

## Weak spots

- **A loan from Arabic or a Turkic language that the model has never seen is mostly missed** (29% found). By its
  letters it looks like a Chechen word: `шекхал`, `гавур`, `акхсакхал`. Only a dictionary, more training text or the
  origin check of the package tells them apart.
- **About a quarter of unseen loans from Russian are missed**: Chechen formations on a Russian root (`россерчу`),
  short stems (`зек`), words with a Chechen look (`кунак`).
- **Russian speech is found unevenly**: best where it comes in passages, far less often for a single word far
  from other Russian (a title in quotes, an exclamation such as «Браво»).
- **Everyday old loans that the dictionaries miss are marked** as `other`: `къурӏан`, `хьаьким`, `ӏелам`, `султан`.
  Whether they should be is an open question for native speakers.
- **A spelling the dictionaries do not list is marked** even when the word is listed in another spelling.
- **Names:** 3.6% of name occurrences are marked. The model was not asked to handle names either way.
- **Register:** trained on fiction, folklore and essays. News text has not been tested.
- **Labels:** made by a large model. Its two passes agree with each other for 98.9% of words, which measures
  steadiness, not correctness.

## Out of scope

- Deciding whether a text is Chechen at all, or detecting any language other than "Chechen / not Chechen".
- Chechen in Latin script.
- Spell checking: a misspelt Chechen word is not what the model looks for, though an unlisted spelling can get marked.
- Judging how established a loan is. The model follows the dictionaries, and they are incomplete.

## Sources inside the file

| Source | What the file holds |
| --- | --- |
| Bukhia corpus | counts of 67 000 different words, character statistics; no text |
| One book of short prose | counts for 2 310 of its words; no text |
| 12 dictionary titles | 455 000 word forms, without definitions |
| Leipzig Corpora Collection, Russian | counts of 386 000 words, character statistics |
| Gemini 4 Hydrogen | the labels the weights were fitted to |

Leipzig Corpora Collection: D. Goldhahn, T. Eckart, U. Quasthoff, *Building Large Monolingual Dictionaries at the
Leipzig Corpora Collection: From 100 to 200 Languages*, LREC 2012. Corpora used: `rus_news_2022`,
`rus_wikipedia_2021`, `rus-ru_web-public_2019`, `rus_newscrawl-public_2018`.

## Versions

| Version | Date | Change |
| --- | --- | --- |
| 1 | 2026-11-26 | Russian speech only; every loan stayed. Not released. |
| 2 | 2026-11-28 | Rule of 2026-11-26: unattested loans are marked, kind `ru` / `other`; dictionary test knows forms of listed words. Not released. |
| 3 | 2026-11-28 | Version 2 plus 2 366 words of one more book, judged through the package's origin check. |
