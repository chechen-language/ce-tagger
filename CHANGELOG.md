# Changelog

## 0.3.0 (2026-12-07)

- `--keep-other` and `TagResult.cleaned(keep_other=True)`: the cleaned text keeps marked words of kind `other`
  (`валлахӏ`, `къурӏан`) and loses only Russian.
- `--keep-formations`, `TagResult.cleaned(keep_formations=True)` and `Token.formation`: the cleaned text keeps
  Chechen formations on a Russian root (`бандиташ`).
- `--keep-list FILE` and `TagResult.cleaned(keep_words=...)`: the cleaned text keeps every occurrence of listed words;
  the summary names entries that matched no marked word.
- `words.tsv` has a `kept` column, the occurrences left in the cleaned text; the summary names how many words and
  occurrences each keep option left in.

## 0.2.0 (2026-12-04)

- `--words`: one row per different marked word with single and passage counts, the count in the Russian reference
  and an example; `Token.in_passage` and `Tagger.ru_reference` behind it.

## 0.1.0 (2026-11-29)

First beta.

- `Tagger`: marks Russian speech and loans the dictionaries do not attest in Chechen text; standard library only.
- Bundled model `ce_ru_tagger` version 3.
- `ce-tagger` command: cleaned text, list of marked words, list of words for review, list of unknown words.
- Optional origin check of unknown words through a Gemini-protocol endpoint (`pip install 'ce-tagger[ai]'`,
  `--ai`): off by default, answers kept in a file and reused.
