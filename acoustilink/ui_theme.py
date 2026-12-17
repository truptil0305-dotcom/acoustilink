"""Shared HEITEC / Industrial Grafana Dark Telemetry UI components for AcoustiLink dashboards."""

import io
from typing import Optional

import numpy as np
import plotly.graph_objects as go
from scipy.io import wavfile
from scipy.signal import spectrogram
import streamlit as st

from .config import SAMPLE_RATE
from .controller import DEFAULT_MODEL_PATH, AdaptiveMLController

# Industrial Dark SCADA Color Palette
BG_CANVAS = "#0b0f17"
BG_PANEL = "#111824"
BG_PLOT = "#0e141f"
BORDER_SUBTLE = "#1f2a3d"
TEXT_PRIMARY = "#e2e8f0"
TEXT_MUTED = "#94a3b8"
ACCENT_GREEN = "#22c55e"
ACCENT_CYAN = "#38bdf8"
ACCENT_AMBER = "#f59e0b"
ACCENT_RED = "#ef4444"
ACCENT_VIOLET = "#c084fc"

HEITEC_CSS = """
<style>
    .stApp { background-color: #0b0f17; color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #0e141f; border-right: 1px solid #1f2a3d; }
    .block-container { padding-top: 1.0rem; padding-bottom: 1.5rem; }
    .scada-topbar {
        display: flex; align-items: center; justify-content: space-between;
        background: linear-gradient(90deg, #111824 0%, #141e30 100%);
        border: 1px solid #1f2a3d; border-radius: 6px; padding: 10px 16px; margin-bottom: 10px;
    }
    .scada-brand { font-size: 1.15rem; font-weight: 800; letter-spacing: 0.14em; color: #f8fafc; }
    .scada-brand span { color: #38bdf8; font-weight: 500; font-size: 0.85rem; letter-spacing: 0.04em; margin-left: 10px; }
    .pill-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
    .scada-pill {
        display: inline-flex; align-items: center; background: #111824;
        border: 1px solid #1f2a3d; border-radius: 4px; font-size: 0.78rem; overflow: hidden;
    }
    .scada-pill .k { background: #182336; color: #38bdf8; font-weight: 700; padding: 4px 8px; letter-spacing: 0.05em; }
    .scada-pill .v { color: #e2e8f0; padding: 4px 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .scada-card {
        background: #111824; border: 1px solid #1f2a3d; border-radius: 6px;
        padding: 12px 14px; height: 118px; display: flex; flex-direction: column; justify-content: space-between;
    }
    .scada-card-tall {
        background: #111824; border: 1px solid #1f2a3d; border-radius: 6px;
        padding: 12px 14px; height: 155px; display: flex; flex-direction: column; justify-content: space-between;
    }
    .card-title {
        font-size: 0.75rem; color: #94a3b8; letter-spacing: 0.04em;
        text-transform: uppercase; display: flex; align-items: center; gap: 6px;
    }
    .dot-green  { width: 7px; height: 7px; border-radius: 50%; background: #22c55e; display: inline-block; }
    .dot-cyan   { width: 7px; height: 7px; border-radius: 50%; background: #38bdf8; display: inline-block; }
    .dot-amber  { width: 7px; height: 7px; border-radius: 50%; background: #f59e0b; display: inline-block; }
    .dot-red    { width: 7px; height: 7px; border-radius: 50%; background: #ef4444; display: inline-block; }
    .dot-violet { width: 7px; height: 7px; border-radius: 50%; background: #c084fc; display: inline-block; }
    .card-val { font-size: 1.85rem; font-weight: 700; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; line-height: 1.1; }
    .card-sub { font-size: 0.74rem; color: #64748b; }
    .val-green { color: #22c55e; } .val-cyan { color: #38bdf8; } .val-amber { color: #f59e0b; }
    .val-red   { color: #ef4444; } .val-white { color: #f8fafc; }
    .section-hdr {
        font-size: 0.80rem; color: #94a3b8; font-weight: 700; letter-spacing: 0.08em;
        text-transform: uppercase; margin: 10px 0 6px 2px;
    }
</style>
"""


def inject_theme() -> None:
    st.markdown(HEITEC_CSS, unsafe_allow_html=True)


def render_topbar(subtitle: str, status_text: str, pills: list[tuple[str, str]]) -> None:
    pill_html = "".join(
        f'<div class="scada-pill"><span class="k">{k}</span><span class="v">{v}</span></div>'
        for k, v in pills
    )
    st.markdown(
        f"""
        <div class="scada-topbar">
            <div class="scada-brand">ACOUSTILINK <span>{subtitle}</span></div>
            <div style="font-size:0.78rem; color:#22c55e; font-family:monospace;">{status_text}</div>
        </div>
        <div class="pill-row">{pill_html}</div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(title: str, value: str, sub: str, dot: str = "cyan", val_cls: str = "val-white", tall: bool = False) -> None:
    cls = "scada-card-tall" if tall else "scada-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="card-title"><span class="dot-{dot}"></span> {title}</div>
            <div class="card-val {val_cls}">{value}</div>
            <div class="card-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def audio_to_wav_bytes(audio: np.ndarray, fs: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    clipped = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    wavfile.write(buf, fs, (clipped * 32767.0).astype(np.int16))
    return buf.getvalue()


@st.cache_resource
def load_ml_controller() -> Optional[AdaptiveMLController]:
    if DEFAULT_MODEL_PATH.exists():
        return AdaptiveMLController.load(DEFAULT_MODEL_PATH)
    return None


def style_dark_fig(fig: go.Figure, height: int = 310, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=TEXT_PRIMARY), x=0.01),
        paper_bgcolor=BG_PANEL,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT_PRIMARY, size=11),
        height=height,
        margin=dict(l=42, r=18, t=36 if title else 14, b=36),
        xaxis=dict(gridcolor="#1a2436", zerolinecolor="#1f2a3d"),
        yaxis=dict(gridcolor="#1a2436", zerolinecolor="#1f2a3d"),
        legend=dict(bgcolor="rgba(17,24,36,0.75)", bordercolor=BORDER_SUBTLE, borderwidth=1),
    )
    return fig


def make_arc_gauge(
    title: str,
    value: float,
    vmin: float,
    vmax: float,
    unit: str,
    bar_color: str,
    danger_threshold: Optional[float] = None,
) -> go.Figure:
    steps = [{"range": [vmin, vmax], "color": "#1a2436"}]
    if danger_threshold is not None and danger_threshold < vmax:
        steps = [
            {"range": [vmin, danger_threshold], "color": "#1a2436"},
            {"range": [danger_threshold, vmax], "color": "rgba(239,68,68,0.22)"},
        ]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": f" {unit}", "font": {"size": 19, "color": TEXT_PRIMARY}},
            title={"text": title, "font": {"size": 12, "color": TEXT_MUTED}},
            gauge={
                "axis": {"range": [vmin, vmax], "visible": False},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "#1a2436",
                "borderwidth": 0,
                "steps": steps,
            },
        )
    )
    fig.update_layout(paper_bgcolor=BG_PANEL, plot_bgcolor=BG_PANEL, height=155, margin=dict(l=12, r=12, t=34, b=8))
    return fig


def make_sparkline(values: list[float], label: str) -> go.Figure:
    y = values if len(values) >= 2 else [18.0, 20.3, 19.8, 20.3, 17.1, 20.3]
    fig = go.Figure(
        go.Scatter(
            x=list(range(len(y))),
            y=y,
            mode="lines",
            line=dict(color=ACCENT_CYAN, width=2),
            fill="tozeroy",
            fillcolor="rgba(56,189,248,0.16)",
        )
    )
    fig.update_layout(
        paper_bgcolor=BG_PANEL,
        plot_bgcolor=BG_PANEL,
        height=118,
        margin=dict(l=8, r=8, t=26, b=8),
        title=dict(text=f"{label}: {y[-1]:.1f} bps", font=dict(size=12, color=TEXT_PRIMARY), x=0.04, y=0.92),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def plot_waveform_envelope(audio: np.ndarray, title: str, fs: int = SAMPLE_RATE) -> go.Figure:
    x = np.asarray(audio, dtype=np.float64)
    n_bins = 320
    step = max(1, len(x) // n_bins)
    env = np.sqrt(np.mean(x[: step * n_bins].reshape(-1, step) ** 2, axis=1))
    t_axis = np.arange(len(env)) * (step / fs)
    fig = go.Figure(
        go.Scatter(
            x=np.round(t_axis, 3),
            y=np.round(env, 4),
            mode="lines",
            line=dict(color="#f1f5f9", width=1.6, shape="hv"),
        )
    )
    style_dark_fig(
        fig,
        height=265,
        title=f"{title}  |  Mean: {np.mean(env):.3f}  Max: {np.max(env):.3f}  Last: {env[-1]:.3f}",
    )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Amplitude (RMS)")
    return fig


def plot_noise_psd(freqs: np.ndarray, psd_db: np.ndarray, title: str) -> go.Figure:
    mask = (freqs >= 250.0) & (freqs <= 8000.0)
    f_khz = np.round(freqs[mask] / 1000.0, 2)
    p_db = np.round(psd_db[mask], 1)
    fig = go.Figure(
        go.Scatter(
            x=f_khz,
            y=p_db,
            mode="lines",
            line=dict(color=ACCENT_VIOLET, width=2.0),
            fill="tozeroy",
            fillcolor="rgba(192,132,252,0.18)",
        )
    )
    style_dark_fig(
        fig,
        height=265,
        title=f"{title}  |  Mean: {np.mean(p_db):.1f} dB  Peak: {np.max(p_db):.1f} dB",
    )
    fig.update_xaxes(title_text="Frequency (kHz)")
    fig.update_yaxes(title_text="Noise PSD (dB/Hz)")
    return fig


def plot_spectrogram_dark(audio: np.ndarray, title: str, fs: int = SAMPLE_RATE) -> go.Figure:
    x = np.asarray(audio, dtype=np.float64)[: int(8.0 * fs)]
    f, t, sxx = spectrogram(x, fs=fs, nperseg=1024, noverlap=768)
    mask = f <= 8000.0
    sxx_db = 10.0 * np.log10(np.maximum(sxx[mask, :], 1e-12))
    fig = go.Figure(
        data=go.Heatmap(
            z=sxx_db,
            x=np.round(t, 3),
            y=np.round(f[mask] / 1000.0, 2),
            colorscale="Plasma",
            colorbar=dict(title="dB", tickfont=dict(color=TEXT_MUTED)),
        )
    )
    style_dark_fig(fig, height=270, title=title)
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Frequency (kHz)")
    return fig
