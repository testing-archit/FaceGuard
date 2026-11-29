import numpy as np
import pytest

from core.flow_diagnostics import constraint_residual, demo_frame, gradients, moved_frame, window_flow


def test_spatial_and_temporal_gradients_on_linear_ramp():
    x, y = np.meshgrid(np.arange(40), np.arange(40))
    previous = (3 * x + 2 * y + 10).astype(np.uint8)
    current = moved_frame(previous, 2, 1)
    ix, iy, it = gradients(previous, current)
    # Stay away from reflected borders and inspect a linear region, where the
    # first-order equation is exact for the chosen translation.
    assert ix[10, 10] == pytest.approx(3)
    assert iy[10, 10] == pytest.approx(2)
    assert it[10, 10] == pytest.approx(-8)
    assert constraint_residual(ix, iy, it, 2, 1)[10, 10] == pytest.approx(0)


def test_texture_supports_two_component_motion_but_edge_does_not():
    texture = demo_frame("Texture")
    flow, values = window_flow(*gradients(texture, moved_frame(texture, 2, 1)), 96, 96)
    assert flow == pytest.approx((2, 1), abs=0.3)
    assert values[0] > 0

    edge = demo_frame("Edge")
    flow, values = window_flow(*gradients(edge, moved_frame(edge, 2, 1)), 96, 96)
    assert flow is None
    assert values[0] == pytest.approx(0)


def test_lighting_change_breaks_brightness_constancy():
    previous = demo_frame("Texture")
    same = moved_frame(previous, 0, 0)
    brighter = moved_frame(previous, 0, 0, 20)
    baseline = constraint_residual(*gradients(previous, same), 0, 0)
    changed = constraint_residual(*gradients(previous, brighter), 0, 0)
    assert np.median(np.abs(baseline)) == 0
    assert np.median(np.abs(changed)) > 10
