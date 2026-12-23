# Jupyter single-file version

For people who work in Jupyter or Colab. You don't need to install the package.

| File | What it is |
|---|---|
| `HyperArc_v1_Instruct.ipynb` | Guided notebook. It writes the trainer and runs it, all from this one file. |
| `hyperarc_v1_instruct.py` | The same trainer as one Python script. |

## Notebook
Download `HyperArc_v1_Instruct.ipynb`, open it on a GPU runtime, and *Run all*.
Keep `train.jsonl` (and optionally `corpus.txt`, `preferences.jsonl`) in the working folder, or upload them when Colab asks.

## Script inside your own notebook
```python
%pip install tokenizers ipywidgets matplotlib
%run hyperarc_v1_instruct.py
```
By default it reads `train.jsonl` from the working folder (`/content/` on Colab).

Both files are generated from `src/`. Contributors: edit there, then run `python scripts/sync.py`.
