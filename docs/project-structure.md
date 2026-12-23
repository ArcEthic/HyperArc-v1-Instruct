# Project structure

The stage files under `src/hyperarc/pipeline/` are the source of truth.

```text
stages --assemble--> jupyter-single-file/hyperarc_v1_instruct.py
                 --> jupyter-single-file/HyperArc_v1_Instruct.ipynb (source cells)
                 --> <run>/_build/hyperarc_v1_instruct.py (what the CLI runs)
```

The stages share one namespace and are not importable modules. Turning them into independent modules is possible
future work and should be checked against a GPU baseline run.
