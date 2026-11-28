"""Transform cases shared by the torchsample reference generator and its test."""
from pathlib import Path

# Non-square, multi-channel input so that row/column or channel mix-ups show up.
INPUT_SHAPE = (2, 20, 24)

# (name, kind, parameter) for every transform the experiments construct,
# plus a few non-round values.
CASES = [
    ("rotate_60", "rotate", 60.0),
    ("rotate_-60", "rotate", -60.0),
    ("rotate_45", "rotate", 45.0),
    ("rotate_-45", "rotate", -45.0),
    ("rotate_37.5", "rotate", 37.5),
    ("translate_0.2_0", "translate", (0.2, 0.0)),
    ("translate_-0.2_0", "translate", (-0.2, 0.0)),
    ("translate_0_0.2", "translate", (0.0, 0.2)),
    ("translate_0_-0.2", "translate", (0.0, -0.2)),
    ("translate_0.13_-0.27", "translate", (0.13, -0.27)),
    ("zoom_1.7", "zoom", 1.7),
    ("zoom_0.6", "zoom", 0.6),
]

REFERENCE_PATH = Path(__file__).parent / "data" / "torchsample_reference.npz"
