from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SYNTH_DIR = DATA / "synthetic"
REAL_DIR = DATA / "real"

CHIBIPOP = Path("/mnt/e/projects/chibipop")
CORPUS_DIR = CHIBIPOP / "crates/chibipop-linux/tests/fixtures/ocr-corpus"
CORPUS_HTML = CHIBIPOP / "docs/fixtures/ocr-corpus.html"

CELL = 32
