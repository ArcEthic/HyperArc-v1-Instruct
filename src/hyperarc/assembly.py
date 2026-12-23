"""Join the pipeline stages into the single trainer script."""
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent / "pipeline"
SCRIPT_NAME = "hyperarc_v1_instruct.py"
STAGES = (
    "core/s01_environment.py",
    "core/s02_settings.py",
    "core/s03_utilities.py",
    "core/s04_runtime.py",
    "data/s05_dataset.py",
    "data/s06_corpus_tokenizers.py",
    "model/s07_architecture.py",
    "model/s08_examples_resume.py",
    "model/s09_sizing.py",
    "model/s10_self_tests.py",
    "training/s11_microbatch.py",
    "training/s12_optimizer_eval.py",
    "training/s13_stage1_pretraining.py",
    "training/s14_stage2_instruction.py",
    "release/s15_export_bundle.py",
    "release/s16_release_gate.py",
    "release/s17_report.py",
    "release/s18_post_tests.py",
    "release/s19_chat.py",
)


def assemble() -> str:
    """Return the complete trainer source, stage by stage."""
    return "".join((PIPELINE_DIR / stage).read_text(encoding="utf-8") for stage in STAGES)


def build(output: Path) -> Path:
    """Write the trainer script to ``output`` and return its path."""
    source = assemble()
    compile(source, str(output), "exec")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(source, encoding="utf-8", newline="\n")
    return output
