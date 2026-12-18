"""RB5 model loader."""

import mujoco as mj
import numpy as np

from ..paths import MODEL_PATH


def load_rb5(offset=None, d6=None):
    """Load the RB5 model, optionally adding a TCP site."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"RB5 model not found: {MODEL_PATH}")

    spec = mj.MjSpec.from_file(str(MODEL_PATH))

    if offset is not None and d6 is not None:
        spec.body("link6").add_site(
            name="tip",
            size=[0.016, 0, 0],
            pos=(np.array(offset) - [0, d6, 0]) / 1000,
            rgba=[1, 0.6, 0.1, 1],
        )

    model = spec.compile()
    data = mj.MjData(model)

    return model, data
