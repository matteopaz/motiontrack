import numpy as np
from stereo_server import predict_disparity


def test_learned_stereo_recovers_known_horizontal_shift():
    left = np.random.default_rng(19).integers(0, 256, size=(120, 160), dtype=np.uint8)
    right = np.roll(left, -8, axis=1)
    raw = predict_disparity(np.stack([left, right]).tobytes())
    disparity = np.frombuffer(raw, dtype="<f4").reshape(120, 160)
    assert abs(np.median(disparity[20:-20, 25:-25]) - 8) < 0.5
