from __future__ import annotations

import base64
import io
from html import escape

import numpy as np
from PIL import Image

from .config import CLASS_INFO, CLASSES

SERIES = ["#3987e5", "#d95926", "#199e70"]
GRID = "rgba(128,128,128,0.18)"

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
[data-testid="stMainBlockContainer"], .block-container {padding-top: 3.6rem; padding-bottom: 4rem; max-width: 1380px;}
h1, h2, h3 {letter-spacing: -0.015em;}
[data-testid="stSidebar"] {background: #0b0e14; border-right: 1px solid rgba(255,255,255,.06);}
[data-testid="stMetric"] {background: #141a24; border: 1px solid rgba(255,255,255,.08); border-radius: 14px;
  padding: 14px 18px 12px;}
[data-testid="stMetricLabel"] p {color: #aab6c6; font-size: .86rem;}
[data-testid="stMetricValue"] {font-weight: 700;}
div[data-testid="stExpander"] details {border-radius: 12px;}
button[data-baseweb="tab"] p {font-size: 0.98rem; font-weight: 600;}
.stButton button[kind="primary"], .stDownloadButton button {border-radius: 10px; font-weight: 600;}
.sar-hero {position: relative; overflow: hidden; border-radius: 22px; padding: 40px 44px 34px; margin-bottom: 20px;
  border: 1px solid rgba(255,255,255,.08);
  background: radial-gradient(900px 380px at 88% -25%, rgba(57,135,229,.50), transparent 62%),
              radial-gradient(700px 300px at 0% 130%, rgba(25,158,112,.35), transparent 60%),
              linear-gradient(135deg, #0f1b2d 0%, #0a101c 100%);}
.sar-hero .eyebrow {text-transform: uppercase; letter-spacing: .16em; font-size: .78rem; color: #8fb8ff;
  font-weight: 700; margin-bottom: 10px;}
.sar-hero .title {font-size: 3.4rem; line-height: 1.02; font-weight: 800; letter-spacing: -.025em; margin: 0 0 10px;
  background: linear-gradient(90deg, #ffffff 30%, #9cc7ff); -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent;}
.sar-hero .lead {font-size: 1.16rem; color: #c9d4e3; max-width: 820px; margin: 0 0 18px; line-height: 1.5;}
.sar-chips span {display: inline-block; margin: 0 8px 8px 0; padding: 5px 13px; border-radius: 999px; font-size: .86rem;
  background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.14); color: #e6edf6;}
.sar-page-title {margin: 0 0 4px; font-size: 2rem; font-weight: 750; letter-spacing: -.02em;}
.sar-page-sub {color: #9aa7b8; margin: 0 0 18px; font-size: 1.02rem;}
.sar-grid {display: grid; gap: 12px; margin: 4px 0 16px;}
.sar-grid.c4 {grid-template-columns: repeat(4, minmax(0, 1fr));}
.sar-grid.c5 {grid-template-columns: repeat(5, minmax(0, 1fr));}
.sar-grid.c2 {grid-template-columns: repeat(2, minmax(0, 1fr));}
.sar-card {position: relative; overflow: hidden; background: #141a24; border: 1px solid rgba(255,255,255,.08);
  border-radius: 14px; padding: 15px 18px 14px;}
.sar-card .bar {position: absolute; left: 0; top: 0; bottom: 0; width: 5px;}
.sar-card .label {color: #aab6c6; font-size: .88rem; margin-bottom: 4px;}
.sar-card .value {color: #f3f5f8; font-size: 1.7rem; font-weight: 700; line-height: 1.15;}
.sar-card .value small {font-size: .95rem; font-weight: 500; color: #aab6c6; margin-left: 3px;}
.sar-card .sub {color: #8d99aa; font-size: .86rem; margin-top: 2px;}
.sar-step .num {display: inline-flex; align-items: center; justify-content: center; width: 30px; height: 30px;
  border-radius: 9px; background: rgba(57,135,229,.18); color: #9cc7ff; font-weight: 700; margin-bottom: 10px;}
.sar-step .head {color: #f3f5f8; font-weight: 700; margin-bottom: 4px;}
.sar-step .text {color: #9aa7b8; font-size: .9rem; line-height: 1.45;}
.sar-info h4 {margin: 0 0 6px; font-size: 1.05rem; color: #f3f5f8;}
.sar-info p {margin: 0; color: #aab6c6; line-height: 1.55; font-size: .95rem;}
.sar-brand {font-size: 1.35rem; font-weight: 800; letter-spacing: -.01em; margin-bottom: 2px;}
.sar-brand span {color: #8fb8ff;}
@media (max-width: 900px) {.sar-grid.c4, .sar-grid.c5 {grid-template-columns: repeat(2, minmax(0, 1fr));}
  .sar-hero .title {font-size: 2.4rem;}}
</style>
"""


def inject_css():
    import streamlit as st

    st.markdown(CSS, unsafe_allow_html=True)


def preset_label(key: str, lang: str) -> str:
    return PRESETS[key][lang]


def hero_html(eyebrow: str, title: str, lead: str, chips: list[str]) -> str:
    chips_html = "".join(f"<span>{escape(c)}</span>" for c in chips)
    return (f"<div class='sar-hero'><div class='eyebrow'>{escape(eyebrow)}</div><div class='title'>{escape(title)}</div>"
            f"<p class='lead'>{escape(lead)}</p><div class='sar-chips'>{chips_html}</div></div>")


def page_title_html(title: str, subtitle: str = "") -> str:
    sub = f"<p class='sar-page-sub'>{escape(subtitle)}</p>" if subtitle else ""
    return f"<div class='sar-page-title'>{escape(title)}</div>{sub}"


def cards_html(cards: list[dict], cols: int = 4) -> str:
    out = []
    for c in cards:
        bar = f"<div class='bar' style='background:{c['color']}'></div>" if c.get("color") else ""
        unit = f"<small>{escape(c['unit'])}</small>" if c.get("unit") else ""
        sub = f"<div class='sub'>{escape(c['sub'])}</div>" if c.get("sub") else ""
        out.append(f"<div class='sar-card'>{bar}<div class='label'>{escape(c['label'])}</div>"
                   f"<div class='value'>{escape(str(c['value']))}{unit}</div>{sub}</div>")
    return f"<div class='sar-grid c{cols}'>{''.join(out)}</div>"


def class_cards_html(stats: list[dict], lang: str) -> str:
    unit = "км²" if lang == "ua" else "km²"
    return cards_html([{"label": CLASS_INFO[s["class"]][lang], "value": f"{s['area_km2']:,.1f}", "unit": unit,
                        "sub": f"{s['share'] * 100:.1f}%", "color": CLASS_INFO[s["class"]]["color"]} for s in stats])


def steps_html(steps: list[tuple[str, str]]) -> str:
    out = [f"<div class='sar-card sar-step'><div class='num'>{i}</div><div class='head'>{escape(h)}</div>"
           f"<div class='text'>{escape(txt)}</div></div>" for i, (h, txt) in enumerate(steps, start=1)]
    return f"<div class='sar-grid c{len(steps)}'>{''.join(out)}</div>"


def info_cards_html(items: list[tuple[str, str]]) -> str:
    out = [f"<div class='sar-card sar-info'><h4>{escape(h)}</h4><p>{escape(txt)}</p></div>" for h, txt in items]
    return f"<div class='sar-grid c2'>{''.join(out)}</div>"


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
        f"<span style='width:12px;height:12px;border-radius:3px;background:{CLASS_INFO[c]['color']}'></span>"
        f"{escape(CLASS_INFO[c][lang])}</div>" for c in CLASSES)
    head = f"<div style='font-weight:700;margin-bottom:4px'>{escape(title)}</div>" if title else ""
    html = ("{% macro html(this, kwargs) %}<div style='position:absolute;right:12px;bottom:30px;z-index:9999;"
            "background:rgba(14,17,23,.86);color:#f0efec;padding:9px 13px;border-radius:10px;"
            "font:13px/1.45 -apple-system,Segoe UI,sans-serif;border:1px solid rgba(255,255,255,.12)'>"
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
        marker=dict(color=[CLASS_INFO[s["class"]]["color"] for s in stats], cornerradius=4),
        width=0.55, text=[f"{s['share'] * 100:.1f}%" for s in stats], textposition="outside",
        hovertemplate="%{y}: %{x:,.1f} " + unit + "<extra></extra>", cliponaxis=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max([s["area_km2"] for s in stats] + [1e-6]) * 1.3])
    return _layout(fig, height=240, legend=False, xaxis_title=unit)


def confidence_hist(conf: np.ndarray, lang: str):
    import plotly.graph_objects as go

    vals = conf[np.isfinite(conf)] * 100
    fig = go.Figure(go.Histogram(x=vals, xbins=dict(start=25, end=100, size=5),
                                 marker=dict(color=SERIES[0], line=dict(width=1, color="rgba(14,17,23,0.9)")),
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
        colorscale=[[0, "#cde2fb"], [0.5, "#3987e5"], [1, "#0d366b"]], showscale=False,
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
        colorscale=[[0, "#cde2fb"], [0.5, "#3987e5"], [1, "#0d366b"]], showscale=False, xgap=2, ygap=2,
        customdata=mat, hovertemplate="%{y} → %{x}: %{customdata:,.1f} " + unit + "<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height=300, legend=False, xaxis_title=t("after", lang), yaxis_title=t("before", lang))


def experiments_bars(rows: list[dict], series: list[tuple[str, str]]):
    import plotly.graph_objects as go

    fig = go.Figure()
    for k, (key, name) in enumerate(series):
        fig.add_trace(go.Bar(
            y=[r["label"] for r in rows], x=[(r.get(key) or 0) * 100 for r in rows], name=name, orientation="h",
            marker=dict(color=SERIES[k % len(SERIES)], cornerradius=4),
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
                             marker=dict(color=SERIES[k % len(SERIES)], cornerradius=4),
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
            marker=dict(size=7, color=CLASS_INFO[c]["color"], opacity=0.75, line=dict(width=1, color="rgba(14,17,23,0.9)")),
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
            x=[r.start for r in recs], y=[f"{r.platform[-2:]} · T{r.track:03d}" for r in recs], mode="markers",
            name=name, marker=dict(size=10, color=SERIES[k], line=dict(width=2, color="rgba(14,17,23,0.9)")),
            customdata=[r.name for r in recs], hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>%{customdata}<extra></extra>"))
    return _layout(fig, height=260)


def before_after_html(img_a: np.ndarray, img_b: np.ndarray, label_a: str, label_b: str, height: int = 520) -> str:
    a, b = png_data_url(img_a), png_data_url(img_b)
    h, w = img_a.shape[:2]
    return f"""
<div style="position:relative;width:100%;max-width:{int(height * w / h)}px;aspect-ratio:{w}/{h};margin:auto;
            font-family:sans-serif;user-select:none;background:#111;border-radius:12px;overflow:hidden">
  <img src="{a}" style="position:absolute;inset:0;width:100%;height:100%;image-rendering:pixelated">
  <div id="clip" style="position:absolute;inset:0;clip-path:inset(0 0 0 50%)">
    <img src="{b}" style="position:absolute;inset:0;width:100%;height:100%;image-rendering:pixelated">
  </div>
  <div id="bar" style="position:absolute;top:0;bottom:0;left:50%;width:2px;background:#fff;box-shadow:0 0 4px #000"></div>
  <span style="position:absolute;left:10px;top:8px;color:#fff;background:rgba(0,0,0,.55);padding:2px 8px;border-radius:4px">{escape(label_a)}</span>
  <span style="position:absolute;right:10px;top:8px;color:#fff;background:rgba(0,0,0,.55);padding:2px 8px;border-radius:4px">{escape(label_b)}</span>
  <input type="range" min="0" max="100" value="50" aria-label="before / after"
         style="position:absolute;bottom:10px;left:5%;width:90%"
         oninput="document.getElementById('clip').style.clipPath='inset(0 0 0 '+this.value+'%)';document.getElementById('bar').style.left=this.value+'%'">
</div>"""
