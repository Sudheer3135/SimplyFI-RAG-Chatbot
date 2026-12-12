## Test history: what failed first and what was changed

The results above are from **run 3**. Earlier runs used the same questions and are kept in
`evaluation/results/answer_eval_run1.json` and `evaluation/results/answer_eval_run2.json`.

**Why run 3:** improving uploaded-dataset accuracy changed the prompt for every dataset.
The user message now says how much of the dataset the context holds, and prompt rule 9
asks the model to say so when a question that needs every record (a count of matching
records, a complete list, "the most …") is answered from only some of them. Because this
also reaches the built-in dataset, the full test was run again on both models: 24/24 each,
as in run 2, with the same refusal stages. 23 answers were worded differently, so each was
reviewed again by hand against its cited records (verdicts and notes are in the table).

| | Factual | Paraphrased | Out-of-dataset | Overall |
|---|---|---|---|---|
| Run 1 — `openai/gpt-oss-120b` | 4/8 | 8/8 | 8/8 | 20/24 |
| Run 1 — `openai/gpt-oss-20b` | 6/8 | 8/8 | 8/8 | 22/24 |

Run 1 failures and their causes:

1. **F3, F5, F6 (120b): checker false negatives.** The answers were correct, but the model wrote
   narrow no-break spaces (U+202F) inside facts such as `20 minutes` and `85 %`, so the string
   match failed. **Fix:** the pipeline now converts typographic spaces and hyphens to plain
   characters (`normalize_answer` in `rag/llm.py`), and the checker ignores spacing differences.
2. **F2 (both models): test criterion too strict.** The question asks only *how many* garages.
   Both models answered "three" with a citation of the correct record, but the criterion also
   required the garage names. **Fix:** the criterion now requires the count only. The
   question and expected answer are unchanged.
3. **Citation format (found before run 1).** gpt-oss sometimes writes citations as `【S1】`.
   They are now rewritten as `[S1]` so they can be linked to sources.

The manual review of run 1 also found an issue that the automatic check had passed:

4. **P7 (120b): small overstatement.** The answer said you must "maintain that presence …
   through the census date". Record 116 only says continued presence *may lend support* to a
   claim. **Fix:** a general prompt rule was added: keep the records' qualifiers
   ("may", "usually", "encouraged", "up to") and do not turn supporting information into
   requirements. In runs 2 and 3 the P7 answer states only the 12-month requirement.

No test was removed, and the questions and expected answers did not change between runs.
The test questions do not appear anywhere in the chatbot code or prompt.

## Observations

- **Retrieval-stage refusals:** only O1 ("capital of France") was refused by the similarity
  floor. The other seven out-of-dataset questions retrieved related records (top cosine
  similarity 0.41–0.80) and were refused by the LLM, which shows the grounding prompt working.
- **Hardest case:** O6. The top record scored 0.80 ("What are your office hours?"), but its
  answer is only the link text "Current Office Hours >". Record 68 lists housing-lot
  enforcement hours. Both models correctly refused instead of presenting those as office hours.
- **General knowledge suppressed:** O2 (university president) and O3 (founding year) are
  facts the LLM probably knows; both models still refused.

## Limitations of this evaluation

- 24 questions is a small sample; a perfect score here does not guarantee perfect behaviour
  on every possible question.
- Expected answers and required facts were written by the developer from the dataset. The
  automatic check uses keyword matching, which is why every answer was also reviewed manually.
- LLM outputs can vary slightly between runs even at temperature 0.
