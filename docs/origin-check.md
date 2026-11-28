# Origin check of unknown words

The local model knows a word in one of two ways: a dictionary attests it, or the training corpus contains it. A word
it knows neither way is judged by its letters and its neighbours. That works for most Russian loans and badly for
loans from Arabic or a Turkic language, which look like Chechen words (see [MODEL_CARD.md](../MODEL_CARD.md)).

The origin check hands exactly these words to a large model. It is off unless you turn it on, it needs the optional
dependencies, and it sends parts of your text to the endpoint you configure.

```bash
pip install 'ce-tagger[ai]'
export GEMINI_API_KEY=...            # the key is read from the environment only
ce-tagger corpus.json.gz --ai --ai-model MODEL_NAME -o cleaned.json.gz --marked marked.tsv
```

```python
import os

from ce_tagger import Tagger
from ce_tagger.ai import GeminiOriginChecker

with GeminiOriginChecker(
    api_key=os.environ["GEMINI_API_KEY"],
    model=os.environ["GEMINI_MODEL"],
    base_url=os.environ.get("GEMINI_BASE_URL") or None,
) as checker:
    tagger = Tagger(answers="answers.jsonl", checker=checker)
    results = tagger.tag_many(texts)
```

The library reads no environment variable itself; the example and the command line do.

## What is sent

- Only words that the dictionaries do not attest and the training corpus does not contain. A word of this kind that
  stands inside Russian speech (a marked word next to another marked word) is not sent: the local model has already
  decided that place.
- Each word goes with up to three examples: the word in `[[brackets]]` with 14 tokens of text on each side, taken
  from different texts when the word occurs in several.
- `ce-tagger INPUT --unknown unknown.tsv` (without `--ai`) writes these words and examples to a file and sends
  nothing. `Tagger.unknown_words(texts)` returns the same list.

## What comes back and how it is used

The check asks two questions, each in two passes whose requests are composed differently.

1. **Origin.** 20 words per request. The answer is one of: native (for a Chechen formation on a borrowed root the
   root is named), from or through Russian, from another language, a name, not a word, depends on the example.
2. The two passes are combined by "in doubt, mark": from Russian if either pass says so (a Chechen formation on a
   Russian root counts as Russian), otherwise from another language if either pass says so, otherwise the answer of
   the first pass.
3. **Initial form.** For a word that came out as a loan, the model names its initial form. If the dictionaries
   attest the form named in both passes, the word is a form of a listed word and stays Chechen. A form found in one
   pass only keeps the mark.

The verdict then replaces the local model's decision for every occurrence of the word outside Russian speech:

| Verdict | Result | `decided_by` |
| --- | --- | --- |
| from Russian, from another language | marked, `kind` = `ru` / `other` | `ai` |
| native, a name, a form of a listed word | not marked | `ai` |
| not a word, depends on the example | the local model's decision stays | `model` |

The questions are the ones the training labels of the bundled model were made with (`origin-v1`, `lemma-v1`). They
are in Russian and ship in `src/ce_tagger/data/`.

## The answer file

Every answer is appended to a JSON Lines file, one line per word, question and pass:

```json
{"word": "урканаш", "question": "origin", "pass": 1, "answer": "ru", "root": "", "note": "", "prompt": "origin-v1", "model": "...", "date": "2026-11-28"}
{"word": "урканаш", "question": "lemma", "pass": 1, "lemma": "урка", "base": "", "prompt": "lemma-v1", "model": "...", "date": "2026-11-28"}
```

- The file holds words and answers, never the examples or any other part of the text.
- A word answered once is not asked again. A second run of the same command sends nothing and gives the same result.
- The file works without the check: `ce-tagger INPUT --answers answers.jsonl` or `Tagger(answers="answers.jsonl")`
  applies the stored answers and makes no network call. No optional dependency is needed for that.
- An answer never overrides a word the model knows from a dictionary or from training.
- Answers written for another version of a question are ignored.
- With `--ai` and no `--answers`, the file is `ce-tagger-answers.jsonl` in the current directory.

A large model does not answer the same way every time. The file is what makes a result repeatable: keep it with the
cleaned corpus.

## Cost

Measured on a book of 72 000 words with Gemini 4 Hydrogen at the endpoint's default reasoning: 2 693 unknown words,
308 requests (270 for origin, 38 for initial forms), 2.57 million tokens, 24 minutes with six requests in parallel.
That is about 950 tokens per unknown word. Without the check the same book takes 8 seconds.

The share of unknown words falls as the bundled model learns more text; in that book it was 18% of the different
words and 5.5% of the running words.

## Configuration

| Parameter | Command line | Default | Meaning |
| --- | --- | --- | --- |
| `api_key` | `GEMINI_API_KEY` variable | required | Service API key. |
| `model` | `--ai-model`, `GEMINI_MODEL` | required | Model name available on the service. |
| `base_url` | `--ai-base-url`, `GEMINI_BASE_URL` | `None` | Gemini service root; `None` selects Google's API. |
| `thinking_level` | `--ai-thinking`, `GEMINI_THINKING_LEVEL` | `None` | Endpoint default; otherwise `minimal`, `low`, `medium`, `high` or `xhigh`. |
| `workers` | `--ai-workers` | `4` | Requests sent in parallel. |
| `timeout` | | `300` | Seconds for each attempt of a request. |

No temperature and no reasoning level are sent unless you set `thinking_level`.

### Gemini-compatible gateways

For a gateway such as CLIProxyAPI, set `base_url` to its HTTP(S) service root. The endpoint must implement Gemini's
`generateContent` protocol under `/v1beta`. Do not append `/v1beta`, `/v1` or `/openai` to the root, or include
credentials, query parameters or fragments in the URL. There is no client for OpenAI-compatible APIs.

## Errors and interrupted runs

| Error | When |
| --- | --- |
| `MissingAIDependencyError` | `ce-tagger[ai]` is not installed. |
| `CheckAuthError` | The endpoint rejected the key (401, 403). |
| `CheckAPIError` | A request failed. `status_code` and, for a rate limit, `retry_after` are set. |
| `CheckResponseError` | A reply was blocked, cut off, or did not answer every word of the request after three attempts. |

Transport failures, 408, 429 and 5xx are retried up to three attempts, waiting as `Retry-After` says. A wait longer
than a minute is not taken: the run stops and reports it. Requests under way are finished and stored, no new one is
started. Run the same command again to continue; only the missing answers are asked. Error messages never contain
the text.

`checker.check_connection()` asks the endpoint for the configured model before a long run. The command line does it
for you. `checker.usage` counts requests and tokens.

## Does the packaged check reproduce the labels the model was trained on?

The training labels were made with the same questions and the same model through another protocol. On 100 corpus
words with a known verdict (40 native, 25 from Russian, 15 from another language, 10 names, 10 forms of listed
words) the packaged check gave the same verdict for 99. The one difference is a word on which the two original
passes had disagreed.

## Live check

The offline tests run the real SDK against a local HTTP server and need no key. One opt-in test sends four words to
your endpoint:

```bash
GEMINI_API_KEY=... GEMINI_MODEL=... pytest tests/test_live_gemini.py --run-live -s
```

## Before you turn it on

- Examples from your text leave the machine. Check the provider's data-handling terms before processing private
  texts.
- Requests consume the quota of your key. Every user of the check needs their own key.
- The verdicts are a large model's judgement, checked against a native speaker on a sample of 84 words only (all
  84 agreed). They are not a gold standard.
