# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
make dev                 # pytest, ruff and the lightweight demo runtime
make test
make lint
```

The full training/audio stack is optional:

```bash
make install             # requirements-v2.txt (torch, transformers, ASR, TTS)
```

`data/raw/` and `models/` are **not** committed. Without them the service runs
in degraded mode (simulated flights, one approved RAG document, regex/classical
NLU, template answers); every change must keep that mode working.

## Before opening a pull request

- `make lint` and `make test` pass.
- New behaviour has a test. API changes go through `tests/test_v2_api.py` or a
  new `tests/test_v2_<area>.py` file.
- No secret, API key, model weight, raw corpus or generated report is committed.
- The README is updated when commands, routes, data locations or results change.

## Commit style

Use short imperative subjects with a scope, for example:

```text
fix(api): fall back to rules+templates when the LLM is unavailable
docs: correct the RAG cache location
test: cover the two-turn clarification flow
```

Keep commits atomic: one behaviour change or one documentation/CI change per
commit, with the test that proves it.

## Adding an intent or a dialogue action

1. Add the intent to `INTENT_ACTIONS` in `src/v2/dialogue.py` (and to
   `ACTION_SLOTS` / `SLOT_KEYS` in `src/v2/prepare.py` if it needs slots).
2. Add a grounded branch in `template_response` (`src/v2/nlg.py`).
3. Regenerate the sub-datasets with `python -m src.v2.prepare` if the corpus
   annotations changed.
4. Add a unit test in `tests/test_v2_dialogue.py` and, if routing changed, an
   API test.

## Evaluation discipline

Hyperparameters are chosen on `validation`; the `test` split is evaluated once.
Do not tune on test results. Report the exact command and the JSON file under
`reports/v2/` that produced each number.

## Data and model licences

The repository does not redistribute the corpora or the model weights. Check
the upstream licences (SLURP-TN, Tunisair document, Hugging Face models) before
adding data or redistributing outputs.
