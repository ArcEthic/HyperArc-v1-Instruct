# Pipeline stages

These 19 files are **ordered parts of one program**, not independent modules. They share one namespace, so do not import them.
`hyperarc build` joins them, in the order listed in `../assembly.py`, into a single runnable script.

Why: the trainer reassigns settings as it runs (for example data-aware model sizing), and the export step reads
class source from the running file. Joining the parts keeps that behaviour exactly.

After editing a stage, run `python scripts/sync.py` to update the single file and the notebook.
