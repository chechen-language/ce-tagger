# Changelog

## 0.1.0 (2026-11-29)

First beta.

- `Tagger`: marks Russian speech and loans the dictionaries do not attest in Chechen text; standard library only.
- Bundled model `ce_ru_tagger` version 3.
- `ce-tagger` command: cleaned text, list of marked words, list of words for review, list of unknown words.
- Optional origin check of unknown words through a Gemini-protocol endpoint (`pip install 'ce-tagger[ai]'`,
  `--ai`): off by default, answers kept in a file and reused.
