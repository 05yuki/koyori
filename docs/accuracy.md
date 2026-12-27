# Accuracy checks

Run the weight round-trip tests first. For model comparisons keep the checkpoint, tokenizer, prompt, KV dtype and speculative decoding settings fixed.

## Paired NLL

[`nll_eval.py`](../tools/repro/nll_eval.py) reports two differences:

- `delta_nll` subtracts the two total negative log likelihoods after dividing each by its own token count.
- `piece_mean_delta` averages the paired differences with equal weight per passage.
  The standard error and z score refer to the passage-level statistic.
  A small z score does not establish equivalence.

Run the first command against the reference server. Restart with the candidate settings before running the next two commands.
Use the same checkpoint and tokenizer for both runs.

```bash
python3 tools/repro/nll_eval.py score --out reference.json
```

```bash
python3 tools/repro/nll_eval.py score --out candidate.json
python3 tools/repro/nll_eval.py compare reference.json candidate.json
```

## Long-context retrieval

Use `python3 tools/repro/ruler_eval.py --url http://127.0.0.1:8000 --lengths 16K,64K` with a server supporting both lengths. Inspect the actual token counts and cache hits. Missing cache counters cannot establish a cold run.
