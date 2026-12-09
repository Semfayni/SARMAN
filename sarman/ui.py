from __future__ import annotations

import base64
import io
from html import escape

import numpy as np
from PIL import Image

from .config import CLASS_INFO, CLASSES

SERIES = ["#0e213d", "#a3263a", "#8a9bb3"]
GRID = "rgba(21,24,28,0.08)"
NAVY_SCALE = [[0, "#f4f5f7"], [0.5, "#8a9bb3"], [1, "#0e213d"]]

BASEMAPS = {
    "Esri World Imagery": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                           "Tiles © Esri — Source: Esri, Maxar, Earthstar Geographics"),
    "OpenStreetMap": ("OpenStreetMap", None),
}

PRESETS = {
    "kyiv": {"ua": "Київ", "en": "Kyiv", "bbox": (30.20, 50.30, 30.80, 50.60)},
    "kyiv_reservoir": {"ua": "Київське водосховище", "en": "Kyiv Reservoir", "bbox": (30.20, 50.62, 30.62, 51.02)},
    "chornobyl": {"ua": "Чорнобильська зона", "en": "Chornobyl zone", "bbox": (29.80, 51.22, 30.40, 51.50)},
    "irpin": {"ua": "Ірпінь – Буча – Гостомель", "en": "Irpin – Bucha – Hostomel", "bbox": (30.10, 50.48, 30.35, 50.62)},
    "kakhovka": {"ua": "Каховське водосховище (після 2023)", "en": "Kakhovka reservoir (after 2023)",
                 "bbox": (33.60, 47.00, 34.50, 47.55)},
    "kharkiv": {"ua": "Харків", "en": "Kharkiv", "bbox": (36.05, 49.88, 36.45, 50.10)},
    "odesa": {"ua": "Одеса", "en": "Odesa", "bbox": (30.55, 46.35, 30.85, 46.60)},
    "shatsk": {"ua": "Шацькі озера", "en": "Shatsk lakes", "bbox": (23.75, 51.43, 24.05, 51.60)},
}

CSS = """
<style>
[data-testid="stMainBlockContainer"], .block-container {padding-top: 2.4rem; padding-bottom: 4rem; max-width: 1280px;}
h1 {color: #0e213d; font-weight: 600 !important; letter-spacing: -0.01em;}
h2, h3 {color: #0e213d; font-weight: 600 !important;}
.sar-sub {color: #5b6168; font-size: 1.05rem; margin: -0.4rem 0 1.4rem; max-width: 52rem;}
.sar-row {display: grid; grid-template-columns: repeat(var(--n, 4), minmax(0, 1fr)); gap: 0 24px;
  border-top: 1px solid #e1e4e8; border-bottom: 1px solid #e1e4e8; margin: 6px 0 8px;}
.sar-row > div {padding: 12px 0;}
.sar-row .k {display: flex; align-items: center; gap: 8px; font-size: .9rem; color: #5b6168;}
.sar-row .k i {display: inline-block; width: 11px; height: 11px; border-radius: 2px; flex: none;}
.sar-row .v {font-family: "Source Serif", Georgia, serif; font-size: 1.9rem; font-weight: 600; color: #15181c; line-height: 1.25;}
.sar-row .v small {font-family: "Source Sans", sans-serif; font-size: .95rem; font-weight: 400; color: #5b6168; margin-left: 4px;}
.sar-row .s {font-size: .86rem; color: #5b6168; line-height: 1.4;}
.sar-steps {list-style: none; margin: 4px 0 8px; padding: 0; counter-reset: step; max-width: 52rem;}
.sar-steps li {counter-increment: step; display: grid; grid-template-columns: 40px 150px 1fr; gap: 12px; align-items: baseline;
  padding: 12px 0; border-top: 1px solid #e1e4e8; color: #2f343a;}
.sar-steps li:last-child {border-bottom: 1px solid #e1e4e8;}
.sar-steps li::before {content: counter(step); font-family: "Source Serif", Georgia, serif; font-size: 1.5rem; color: #a3263a;}
.sar-steps b {font-family: "Source Serif", Georgia, serif; font-size: 1.15rem; font-weight: 600; color: #0e213d;}
.sar-legend {display: flex; gap: 18px; flex-wrap: wrap; margin: 4px 0 6px; color: #2f343a; font-size: .92rem;}
.sar-legend span {display: inline-flex; align-items: center; gap: 6px;}
.sar-legend i {display: inline-block; width: 11px; height: 11px; border-radius: 2px;}
@media (max-width: 900px) {.sar-row {grid-template-columns: repeat(2, minmax(0, 1fr));}
  .sar-steps li {grid-template-columns: 32px 1fr;} .sar-steps li span {grid-column: 2;}}
</style>
"""


def inject_css():
    import streamlit as st

    st.markdown(CSS, unsafe_allow_html=True)


def preset_label(key: str, lang: str) -> str:
    return PRESETS[key][lang]


def sub_html(text: str) -> str:
    return f"<p class='sar-sub'>{escape(text)}</p>"


def row_html(items: list[dict]) -> str:
    """A ruled row of figures: label, big value, small note. No boxes."""
    out = []
    for it in items:
        dot = f"<i style='background:{it['color']}'></i>" if it.get("color") else ""
        unit = f"<small>{escape(it['unit'])}</small>" if it.get("unit") else ""
        note = f"<div class='s'>{escape(it['sub'])}</div>" if it.get("sub") else ""
        out.append(f"<div><div class='k'>{dot}{escape(it['label'])}</div>"
                   f"<div class='v'>{escape(str(it['value']))}{unit}</div>{note}</div>")
    return f"<div class='sar-row' style='--n:{len(items)}'>{''.join(out)}</div>"


def totals_html(stats: list[dict], lang: str) -> str:
    unit = "км²" if lang == "ua" else "km²"
    return row_html([{"label": CLASS_INFO[s["class"]][lang], "value": f"{s['area_km2']:,.1f}", "unit": unit,
                      "sub": f"{s['share'] * 100:.1f}%", "color": CLASS_INFO[s["class"]]["color"]} for s in stats])


def steps_html(steps: list[tuple[str, str]]) -> str:
    items = "".join(f"<li><b>{escape(h)}</b><span>{escape(txt)}</span></li>" for h, txt in steps)
    return f"<ol class='sar-steps'>{items}</ol>"


def legend_html(lang: str) -> str:
    items = "".join(f"<span><i style='background:{CLASS_INFO[c]['color']}'></i>{escape(CLASS_INFO[c][lang])}</span>"
                    for c in CLASSES)
    return f"<div class='sar-legend'>{items}</div>"


def png_data_url(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def png_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()


def upscale(img: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(img).resize((size, size), Image.NEAREST))


def base_map(center=(50.45, 30.52), zoom=9, basemap="Esri World Imagery"):
    import folium

    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True, prefer_canvas=True)
    for name, (url, attr) in BASEMAPS.items():
        folium.TileLayer(url, attr=attr, name=name, show=(name == basemap), overlay=False, control=True).add_to(m)
    return m


def add_image(m, img: np.ndarray, bounds, name: str, opacity: float = 1.0, show: bool = True):
    import folium

    folium.raster_layers.ImageOverlay(png_data_url(img), bounds=bounds, name=name, opacity=opacity,
                                      interactive=False, cross_origin=False, zindex=2, show=show).add_to(m)


def add_bbox(m, bbox, name="AOI", color="#ffffff"):
    import folium

    w, s, e, n = bbox
    folium.Rectangle([[s, w], [n, e]], color=color, weight=2, fill=False, dash_array="6 4", name=name).add_to(m)


def add_footprint(m, coords_lonlat, name, color="#ffffff", weight=2, tooltip=None):
    import folium

    folium.Polygon([(la, lo) for lo, la in coords_lonlat], color=color, weight=weight, fill=True, fill_opacity=0.05,
                   tooltip=tooltip, name=name).add_to(m)


def add_draw(m):
    from folium.plugins import Draw

    Draw(export=False, draw_options={"polyline": False, "polygon": False, "circle": False, "marker": False,
                                     "circlemarker": False, "rectangle": {"shapeOptions": {"color": "#ffffff"}}},
         edit_options={"edit": False}).add_to(m)


def add_legend(m, lang: str, title: str = ""):
    from branca.element import MacroElement, Template

    rows = "".join(
        f"<div style='display:flex;align-items:center;gap:8px;margin:2px 0'>"
        f"<span style='width:12px;height:12px;border-radius:2px;background:{CLASS_INFO[c]['color']}'></span>"
        f"{escape(CLASS_INFO[c][lang])}</div>" for c in CLASSES)
    head = f"<div style='font-weight:600;margin-bottom:4px'>{escape(title)}</div>" if title else ""
    html = ("{% macro html(this, kwargs) %}<div style='position:absolute;right:12px;bottom:30px;z-index:9999;"
            "background:rgba(255,255,255,.95);color:#15181c;padding:9px 13px;border-radius:2px;"
            "font:13px/1.45 -apple-system,'Segoe UI',Roboto,sans-serif;border:1px solid #e1e4e8'>"
            f"{head}{rows}</div>{{% endmacro %}}")
    legend = MacroElement()
    legend._template = Template(html)
    m.get_root().add_child(legend)


def drawn_bbox(state: dict | None):
    if not state:
        return None
    drawing = state.get("last_active_drawing") or (state.get("all_drawings") or [None])[-1]
    if not drawing:
        return None
    coords = np.array(drawing["geometry"]["coordinates"][0])
    return float(coords[:, 0].min()), float(coords[:, 1].min()), float(coords[:, 0].max()), float(coords[:, 1].max())


def _layout(fig, height=260, legend=True, **kw):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=30, b=8), showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def area_bars(stats: list[dict], lang: str):
    import plotly.graph_objects as go

    labels = [CLASS_INFO[s["class"]][lang] for s in stats]
    unit = "км²" if lang == "ua" else "km²"
    fig = go.Figure(go.Bar(
        x=[s["area_km2"] for s in stats], y=labels, orientation="h",
        marker=dict(color=[CLASS_INFO[s["class"]]["color"] for s in stats]),
        width=0.55, text=[f"{s['share'] * 100:.1f}%" for s in stats], textposition="outside",
        hovertemplate="%{y}: %{x:,.1f} " + unit + "<extra></extra>", cliponaxis=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max([s["area_km2"] for s in stats] + [1e-6]) * 1.3])
    return _layout(fig, height=240, legend=False, xaxis_title=unit)


def confidence_hist(conf: np.ndarray, lang: str):
    import plotly.graph_objects as go

    vals = conf[np.isfinite(conf)] * 100
    fig = go.Figure(go.Histogram(x=vals, xbins=dict(start=25, end=100, size=5),
                                 marker=dict(color=SERIES[0], line=dict(width=1, color="#ffffff")),
                                 hovertemplate="%{x}%: %{y}<extra></extra>"))
    fig.update_xaxes(ticksuffix="%", title="впевненість моделі" if lang == "ua" else "model confidence")
    fig.update_yaxes(title="клітинок" if lang == "ua" else "cells")
    return _layout(fig, height=240, legend=False)


def confusion_heatmap(cm, lang: str):
    import plotly.graph_objects as go

    from .i18n import t

    cm = np.asarray(cm, float)
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    names = [CLASS_INFO[c][lang] for c in CLASSES]
    text = [[f"{share[i, j] * 100:.0f}%" for j in range(len(CLASSES))] for i in range(len(CLASSES))]
    fig = go.Figure(go.Heatmap(
        z=share, x=names, y=names, text=text, texttemplate="%{text}", zmin=0, zmax=1,
        colorscale=NAVY_SCALE, showscale=False,
        customdata=cm, hovertemplate="%{y} → %{x}<br>%{customdata:.0f} patches (%{text})<extra></extra>",
        xgap=2, ygap=2))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height=330, legend=False, xaxis_title=t("pred_cls", lang), yaxis_title=t("true_cls", lang))


def transition_heatmap(mat, lang: str):
    import plotly.graph_objects as go

    from .i18n import t

    mat = np.asarray(mat, float)
    names = [CLASS_INFO[c][lang] for c in CLASSES]
    unit = "км²" if lang == "ua" else "km²"
    fig = go.Figure(go.Heatmap(
        z=np.log1p(mat), x=names, y=names, text=[[f"{v:,.1f}" for v in row] for row in mat], texttemplate="%{text}",
        colorscale=NAVY_SCALE, showscale=False, xgap=2, ygap=2,
        customdata=mat, hovertemplate="%{y} → %{x}: %{customdata:,.1f} " + unit + "<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height=300, legend=False, xaxis_title=t("after", lang), yaxis_title=t("before", lang))


def experiments_bars(rows: list[dict], series: list[tuple[str, str]]):
    import plotly.graph_objects as go

    fig = go.Figure()
    for k, (key, name) in enumerate(series):
        fig.add_trace(go.Bar(
            y=[r["label"] for r in rows], x=[(r.get(key) or 0) * 100 for r in rows], name=name, orientation="h",
            marker=dict(color=SERIES[k % len(SERIES)]),
            hovertemplate="%{y}<br>" + name + ": %{x:.1f}%<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    return _layout(fig, height=max(260, 70 * len(rows)))


def curves(history: dict, keys: list[tuple[str, str]]):
    import plotly.graph_objects as go

    fig = go.Figure()
    for k, (key, name) in enumerate(keys):
        if key in history:
            y = history[key]
            fig.add_trace(go.Scatter(x=list(range(1, len(y) + 1)), y=y, name=name, mode="lines",
                                     line=dict(width=2, color=SERIES[k % len(SERIES)])))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="epoch")
    return _layout(fig, height=260)


def prob_bars(probs: dict[str, np.ndarray], lang: str):
    import plotly.graph_objects as go

    names = [CLASS_INFO[c][lang] for c in CLASSES]
    fig = go.Figure()
    for k, (model, p) in enumerate(probs.items()):
        fig.add_trace(go.Bar(x=names, y=np.asarray(p) * 100, name=model,
                             marker=dict(color=SERIES[k % len(SERIES)]),
                             hovertemplate="%{x}: %{y:.1f}%<extra>" + model + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(range=[0, 100], ticksuffix="%")
    return _layout(fig, height=280, legend=len(probs) > 1)


def signature_scatter(vv_db, vh_db, labels, lang: str, max_points: int = 2500):
    import plotly.graph_objects as go

    rng = np.random.default_rng(0)
    fig = go.Figure()
    for k, c in enumerate(CLASSES):
        idx = np.flatnonzero(labels == k)
        if len(idx) > max_points // 4:
            idx = rng.choice(idx, max_points // 4, replace=False)
        fig.add_trace(go.Scattergl(
            x=vv_db[idx], y=vh_db[idx], mode="markers", name=CLASS_INFO[c][lang],
            marker=dict(size=7, color=CLASS_INFO[c]["color"], opacity=0.75, line=dict(width=1, color="#ffffff")),
            hovertemplate=CLASS_INFO[c][lang] + "<br>VV %{x:.1f} dB<br>VH %{y:.1f} dB<extra></extra>"))
    fig.update_xaxes(title="γ⁰ VV, dB")
    fig.update_yaxes(title="γ⁰ VH, dB")
    return _layout(fig, height=420)


def timeline(records, lang: str):
    import plotly.graph_objects as go

    from .i18n import t

    fig = go.Figure()
    for k, (d, name) in enumerate([("Ascending", t("dir_asc", lang)), ("Descending", t("dir_desc", lang))]):
        recs = [r for r in records if r.direction == d]
        if not recs:
            continue
        fig.add_trace(go.Scatter(
            x=[r.start for r in recs], y=[f"{r.platform[-2:]} T{r.track:03d}" for r in recs], mode="markers",
            name=name, marker=dict(size=10, color=SERIES[k], line=dict(width=2, color="#ffffff")),
            customdata=[r.name for r in recs], hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>%{customdata}<extra></extra>"))
    return _layout(fig, height=260)


def before_after_html(img_a: np.ndarray, img_b: np.ndarray, label_a: str, label_b: str, height: int = 520) -> str:
    a, b = png_data_url(img_a), png_data_url(img_b)
    h, w = img_a.shape[:2]
    return f"""
<div style="position:relative;width:100%;max-width:{int(height * w / h)}px;aspect-ratio:{w}/{h};margin:auto;
            font-family:-apple-system,'Segoe UI',Roboto,sans-serif;user-select:none;background:#f4f5f7;border-radius:2px;overflow:hidden">
  <img src="{a}" style="position:absolute;inset:0;width:100%;height:100%;image-rendering:pixelated">
  <div id="clip" style="position:absolute;inset:0;clip-path:inset(0 0 0 50%)">
    <img src="{b}" style="position:absolute;inset:0;width:100%;height:100%;image-rendering:pixelated">
  </div>
  <div id="bar" style="position:absolute;top:0;bottom:0;left:50%;width:2px;background:#fff"></div>
  <span style="position:absolute;left:10px;top:8px;color:#fff;background:rgba(14,33,61,.86);padding:3px 9px;border-radius:2px;font-size:14px">{escape(label_a)}</span>
  <span style="position:absolute;right:10px;top:8px;color:#fff;background:rgba(14,33,61,.86);padding:3px 9px;border-radius:2px;font-size:14px">{escape(label_b)}</span>
  <input type="range" min="0" max="100" value="50" aria-label="before / after"
         style="position:absolute;bottom:10px;left:5%;width:90%"
         oninput="document.getElementById('clip').style.clipPath='inset(0 0 0 '+this.value+'%)';document.getElementById('bar').style.left=this.value+'%'">
</div>"""
