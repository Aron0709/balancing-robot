import numpy as np
import pytest

from balbot.render import label_frame


def test_label_frame_shape():
    img = np.zeros((100, 160, 3), dtype=np.uint8)
    out = label_frame(img, "LQR", ["a", "b"], alert="PUSH!")
    assert out.shape == img.shape
    assert out[5, 5].tolist() != [0, 0, 0]


def test_offscreen_render_one_frame():
    import mujoco

    from balbot.model import load_model

    m = load_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    try:
        r = mujoco.Renderer(m, 64, 64)
    except Exception as e:  # pragma: no cover - depends on host GL
        pytest.skip(f"no GL context: {e}")
    r.update_scene(d, camera="iso")
    assert r.render().std() > 0
    r.close()
