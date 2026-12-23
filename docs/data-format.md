# Data format

| File | Used for | Required | Format |
|---|---|---|---|
| `train.jsonl` | Stage 1 and stage 2 training | Yes | One `{"user", "assistant"}` object per line |
| `corpus.txt` | Extra stage 1 pretraining text | No | Plain text, paragraphs separated by a blank line |
| `preferences.jsonl` | Preference experiment | No | One `{"prompt", "chosen", "rejected"}` object per line |

Ready-made samples are in [`data/examples/`](../data/examples). Files are UTF-8.

## train.jsonl
```json
{"user":"Give exactly three bullet points about Python Lists. Keep the wording direct.","assistant":"- A Python list keeps its elements in a defined order.\n- The same value may appear more than once.\n- Methods such as append and pop can change the collection."}
{"user":"Please write a short Python function named dictionary_value whose job is to read a key with a fallback; include a return statement. [topic: Python Dictionaries]","assistant":"def dictionary_value(mapping, key, fallback=None):\n    return mapping.get(key, fallback)"}
{"user":"What does a keyword argument improve? [topic: Python Functions]","assistant":"It identifies a parameter by name, making calls clearer and allowing arguments to be supplied in a different order."}
```
Use `\n` for line breaks inside a value. Other accepted key pairs: `prompt/response`, `instruction/output`, `input/completion`.

## corpus.txt
```text
Python lists are ordered, mutable sequences that store references to objects. They allow duplicate values and can contain elements of different types, although consistent element types often make programs easier to reason about. Indexing retrieves an element by position, while slicing creates a new list containing a selected range. Lists are useful for collections whose membership or order changes during a task.

A Python list is commonly implemented as a dynamic array, so indexing by position is efficient while inserting near the beginning may require shifting later elements. The append operation is usually amortized constant time because the underlying array allocates extra capacity. Iterating over a list visits elements in order and works naturally with comprehensions. A tuple is a better choice when a fixed, immutable sequence is desired.
```
Set `HYPERARC_PRETRAIN_TEXT_PATH` to use it. It has no default location.

## preferences.jsonl
```json
{"prompt":"What is 29 + 8? [topic: Python Lists] Reply with the number only.","chosen":"37","rejected":"The calculation gives a number, but I have not worked it out exactly."}
{"prompt":"Give exactly three bullet points about Python Lists. Keep the wording direct.","chosen":"- A list preserves the order of its elements.\n- Lists can grow or shrink after creation.\n- Duplicate values are allowed.","rejected":"- It is useful.\n- It has features."}
```
Set `HYPERARC_PREFERENCE_DATA_PATH` (default: `preferences.jsonl` in the working folder, or `/content/` on Colab). At least four different prompts are needed.

**By default this trains a separate candidate and reports the result; it does not change your final model.**
Promotion is controlled by `PROMOTE_PREFERENCE_CANDIDATE_IF_HELDOUT_IMPROVES` in `s02_settings.py`.

## Check before training
```bash
python scripts/validate_data.py data/train.jsonl
```
Only use data you have the right to use, and remove personal data and secrets.
