# Evaluation Results

17 questions (12 answerable, 5 unanswerable) over 5 NDT PDFs.
Config: chunk 800, overlap 150, top-k 5, hybrid on, min score 0.40, LLM `llama3.1:8b`.

## Main metrics

| Metric | Result |
|---|---|
| Answer correctness | 100% (12/12) |
| Retrieval hit rate (file + page in top-5) | 100% (12/12) |
| Correct decline rate | 100% (5/5) |
| Answerable questions wrongly declined | 0% (0/12) |
| Answered questions labelled Supported | 75% (9/12) |

## Retrieval score gap

| Question type | Top score range |
|---|---|
| Answerable | 0.628 to 0.878 |
| Unanswerable | 0.477 to 0.743 |

The ranges overlap, so no threshold separates them. I keep the threshold at 0.40 and let the LLM's `NOT_FOUND` reply and the verifier decline the rest.

## Chunk size x top-k (retrieval hit rate)

| chunk_size \ top_k | 3 | 5 | 8 |
|---|---|---|---|
| 500 | 100% | 100% | 100% |
| 800 | 100% | 100% | 100% |
| 1200 | 100% | 100% | 100% |

## Notes

- All settings score 100%, so the test set is too easy to separate them. I chose chunk 800 and top-5 as a middle setting.
- The 75% Supported rate means 3 correct answers were flagged Not fully supported, because the verifier requires every claim to pass.
- Correctness comes from an LLM judge and was not yet checked by hand.
- The test set is small. Harder questions would give more reliable results.
