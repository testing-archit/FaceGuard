"""Interactive explanation of the optical-flow math used by FaceGuard."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.flow_diagnostics import (  # noqa: E402
    constraint_residual,
    demo_frame,
    gradients,
    moved_frame,
    window_flow,
)


def heatmap(values: np.ndarray, scale: float | None = None) -> np.ndarray:
    """Map a signed gradient or residual to a colour image with zero at green."""
    if scale is None:
        scale = float(np.percentile(np.abs(values), 95))
    scale = max(scale, 1.0)
    display = np.clip(values / scale * 100 + 128, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(display, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


st.set_page_config(page_title="Optical Flow Lab · FaceGuard", page_icon=":material/blur_on:", layout="wide")
st.title("Optical Flow Lab")
st.write("Explore the image gradients and brightness constancy constraint behind FaceGuard's Lucas–Kanade face tracker.")

controls = st.columns(4)
pattern = controls[0].selectbox("Image pattern", ("Texture", "Edge"),
                                 help="A straight edge has no vertical gradient, so its vertical motion is ambiguous.")
true_u = controls[1].slider("Horizontal movement (pixels/frame)", -4, 4, 2)
true_v = controls[2].slider("Vertical movement (pixels/frame)", -4, 4, 1)
brightness = controls[3].slider("Lighting change (intensity units)", -40, 40, 0)

previous = demo_frame(pattern)
current = moved_frame(previous, true_u, true_v, brightness)
ix, iy, it = gradients(previous, current)
residual = constraint_residual(ix, iy, it, true_u, true_v)

st.subheader("Two frames and their gradients")
st.caption("Colours in the gradient maps indicate signed change. Green is near zero; the scale is adjusted for each map.")
frames = st.columns(2)
frames[0].image(previous, caption="Frame t", width="stretch", clamp=True)
frames[1].image(current, caption="Frame t + 1", width="stretch", clamp=True)
maps = st.columns(4)
for column, values, label in zip(
    maps, (ix, iy, it, residual),
    ("Iₓ: change across x", "Iᵧ: change across y", "Iₜ: change at a fixed pixel", "Iₓu + Iᵧv + Iₜ"),
):
    column.image(heatmap(values), caption=label, width="stretch")

st.latex(r"I(x,y,t)=I(x+\Delta x,y+\Delta y,t+\Delta t)\quad\Longrightarrow\quad I_xu+I_yv+I_t\approx 0")
st.write("The equation follows by expanding the intensity of the *moving point* to first order, "
         "then dividing by the time between frames. Here u and v are pixels per frame.")

# Exclude the warp boundary, where reflected pixels are synthetic, and use a
# shared interior region for comparing settings. Even with constant brightness,
# discrete derivatives give an approximate rather than exactly zero residual.
interior = residual[12:-12, 12:-12]
median_residual = float(np.median(np.abs(interior)))
st.metric("Median absolute constraint residual", f"{median_residual:.2f} intensity units/frame")
st.caption("With lighting changes, occlusion or large movement, the residual tends to grow. "
           "It is a teaching diagnostic, not a guarantee that a track is correct.")

st.subheader("The aperture problem")
st.write("One pixel gives one equation for two unknowns. Lucas–Kanade assumes a small window moves together "
         "and solves its equations by least squares. The window needs gradients in two directions.")
flow, eigenvalues = window_flow(ix, iy, it, previous.shape[1] // 2, previous.shape[0] // 2)
if flow is None:
    st.warning("This window cannot determine both velocity components. Try **Texture** to add corners and two-directional gradients.")
else:
    st.success(f"Local least-squares estimate: u = {flow[0]:.2f}, v = {flow[1]:.2f} pixels/frame "
               f"(applied movement: u = {true_u}, v = {true_v}).")
st.caption(f"Window structure-tensor eigenvalues: {eigenvalues[0]:.1f} and {eigenvalues[1]:.1f}. "
           "A near-zero smaller eigenvalue signals the aperture problem.")

with st.expander("How this connects to FaceGuard"):
    st.write("The production tracker in `core/tracking.py` selects Shi–Tomasi corners within each face, "
             "then calls OpenCV's pyramidal Lucas–Kanade method to follow them. The pyramid helps with "
             "larger movement. A forward–backward check rejects points that do not return near their "
             "starting position; surviving point motions move the face box. This lab exposes the "
             "first-order equation that makes that estimate possible.")
