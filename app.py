from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SARMAN", layout="wide")

import folium  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from sarman import __version__, asf_client, ui  # noqa: E402
from sarman import worldcover as wc  # noqa: E402
from sarman.change import common_grid, compare, comparison_issues, diverging_rgba, sample_on_grid  # noqa: E402
from sarman.classifier import SARClassifier, colorize, list_models, read_thumbnail, window_bbox  # noqa: E402
from sarman.config import CLASS_INFO, CLASSES, DATA_DIR, MODELS_DIR, PATCH, ROOT, SCENES_DIR  # noqa: E402
from sarman.export import class_map_geotiff, stats_csv  # noqa: E402
from sarman.i18n import t  # noqa: E402
from sarman.preprocess import composite_from_dn, composite_rgb, lin_to_db  # noqa: E402
from sarman.store import find_result, list_scenes, open_scene, save_result  # noqa: E402

IMG_DIR = ROOT / "docs" / "img"


def lang() -> str:
    return st.session_state.get("lang", "ua")


def T(key: str, **kw) -> str:
    return t(key, lang(), **kw)


def num(n) -> str:
    s = f"{int(n):,}"
    return s.replace(",", "\u202f") if lang() == "ua" else s


def km2() -> str:
    return "км²" if lang() == "ua" else "km²"


def cname(c: str) -> str:
    return CLASS_INFO[c][lang()]


def html(markup: str):
    st.markdown(markup, unsafe_allow_html=True)


def desc_key(desc: dict) -> str:
    return json.dumps(desc, default=str, sort_keys=True)


@st.cache_resource(show_spinner=False)
def get_scene(key: str):
    return open_scene(json.loads(key))


@st.cache_resource(show_spinner=False)
def get_classifier(path: str):
    card = next(c for c in list_models() if c["path"] == path)
    return SARClassifier(card)


def models() -> list[dict]:
    return list_models()


def model_label(card: dict) -> str:
    return card["name"]


def scene_label(d: dict) -> str:
    """Language-neutral on purpose: Streamlit keeps the old option text if format_func output changes."""
    name = d["name"]
    when = d["date"].strftime("%Y-%m-%d %H:%M UTC") if d.get("date") else name[:44]
    if name.startswith("S1") and "GRD" in name:
        what = f"{name[:3]} GRD"
    elif name.startswith("OPERA"):
        track = re.search(r"_T(\d{3})_", name)
        what = "OPERA RTC" + (f" T{track.group(1)}" if track else "")
    else:
        what = d.get("label") or name[:32]
    return f"{when}, {what}"


def lkey(name: str) -> str:
    """Widget key for options whose text is translated, so a language switch builds a fresh widget."""
    return f"{name}@{lang()}"


def ago(dt: datetime) -> str:
    hours = (datetime.now(timezone.utc) - dt).total_seconds() / 3600
    return T("hours_ago", h=int(hours)) if hours < 48 else T("days_ago", d=int(hours // 24))


def dir_label(direction: str) -> str:
    return {"Ascending": T("dir_asc"), "Descending": T("dir_desc")}.get(direction, direction)


def page_head(title: str, sub: str = ""):
    left, right = st.columns([6, 1], vertical_alignment="bottom")
    left.title(title)
    with right:
        choice = st.segmented_control(T("language"), ["UA", "EN"], default=lang().upper(), key="lang_ctrl",
                                      label_visibility="collapsed")
    if choice and choice.lower() != lang():
        st.session_state["lang"] = choice.lower()
        st.rerun()
    if sub:
        html(ui.sub_html(sub))


def asf_session():
    if st.session_state.get("asf_session") is not None:
        return st.session_state["asf_session"]
    creds = st.session_state.get("edl_creds")
    if creds or asf_client.has_netrc_login():
        try:
            st.session_state["asf_session"] = asf_client.make_session(**(creds or {}))
        except Exception as e:
            st.error(f"Earthdata: {e}")
            return None
        return st.session_state["asf_session"]
    return None


def progress_cb(bar):
    return lambda f, m="": bar.progress(float(min(max(f, 0.0), 1.0)), text=m)


def aoi_picker(key: str, allow_whole: bool = True, default: str | None = None):
    opts = ["whole"] if allow_whole else []
    if st.session_state.get("aoi"):
        opts.append("search")
    opts += list(ui.PRESETS) + ["custom"]

    def fmt(o):
        if o == "whole":
            return T("whole_scene")
        if o == "search":
            return T("aoi_search")
        if o == "custom":
            return T("custom_bbox")
        return ui.preset_label(o, lang())

    idx = opts.index(default) if default in opts else 0
    sel = st.selectbox(T("area"), opts, index=idx, format_func=fmt, key=lkey(f"{key}_aoi"))
    if sel == "whole":
        return None
    if sel == "search":
        return tuple(st.session_state["aoi"])
    if sel == "custom":
        prev = st.session_state.get(f"{key}_custom", (30.3, 50.35, 30.7, 50.55))
        c1, c2 = st.columns(2)
        w = c1.number_input(T("west"), value=prev[0], format="%.4f", key=f"{key}_w")
        e = c2.number_input(T("east"), value=prev[2], format="%.4f", key=f"{key}_e")
        s = c1.number_input(T("south"), value=prev[1], format="%.4f", key=f"{key}_s")
        n = c2.number_input(T("north"), value=prev[3], format="%.4f", key=f"{key}_n")
        st.session_state[f"{key}_custom"] = (w, s, e, n)
        return (min(w, e), min(s, n), max(w, e), max(s, n))
    return ui.PRESETS[sel]["bbox"]


@st.cache_data(ttl=900, show_spinner=False)
def latest_over_kyiv():
    try:
        recs = asf_client.search("POINT(30.52 50.45)", datetime.now(timezone.utc) - timedelta(days=14), product="GRD")
    except Exception:
        return None
    return [(r.name, r.start, r.platform, r.direction, r.track) for r in recs]


@st.cache_data(show_spinner=False)
def map_evaluation() -> dict:
    p = MODELS_DIR / "map_evaluation.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data(show_spinner=False, max_entries=8)
def worldcover_grid(bbox, shape):
    LON, LAT, _, _ = common_grid(bbox, max(shape))
    span = bbox[2] - bbox[0]
    dec = int(np.clip(round(span * 12000 / LON.shape[1] / 2), 1, 32))
    codes, tr = wc.read_mosaic(bbox, decimation=dec)
    return wc.to_sarman(wc.sample_mosaic(codes, tr, LON, LAT))


def wc_cell_fractions(scene, res, samples: int = 8):
    h, w = res.labels.shape
    off = (np.arange(samples) + 0.5) * res.cell / samples
    rr = res.window.row_off + np.arange(h)[:, None] * res.cell + off[None, :]
    cc = res.window.col_off + np.arange(w)[:, None] * res.cell + off[None, :]
    R = np.broadcast_to(rr[:, None, :, None], (h, w, samples, samples))
    C = np.broadcast_to(cc[None, :, None, :], (h, w, samples, samples))
    lon, lat = scene.to_lonlat(R.ravel(), C.ravel())
    bbox = (float(np.nanmin(lon)), float(np.nanmin(lat)), float(np.nanmax(lon)), float(np.nanmax(lat)))
    dec = 2 if (bbox[2] - bbox[0]) < 1.0 else 4
    codes, tr = wc.read_mosaic(bbox, decimation=dec)
    k = wc.to_sarman(wc.sample_mosaic(codes, tr, lon, lat)).reshape(h, w, samples * samples)
    return np.stack([(k == c).mean(-1) for c in range(len(CLASSES))], -1)


@st.cache_data(show_spinner=False, max_entries=6)
def scene_thumbnail(key: str, window_tuple, max_px: int = 1400):
    from rasterio.windows import Window

    scene = get_scene(key)
    vv, vh, f, rad = read_thumbnail(scene, Window(*window_tuple), max_px)
    comp = composite_rgb(vv, vh) if rad == "gamma0" else composite_from_dn(vv, vh)
    return vv, vh, f, comp


def run_classification(desc: dict, bbox, card: dict, stride: int):
    scene = get_scene(desc_key(desc))
    window = scene.full_window() if bbox is None else scene.window_from_bbox(bbox)
    if window is None:
        st.error(T("no_overlap"))
        return None
    res = find_result(desc, card["name"], window, stride)
    if res is None:
        clf = get_classifier(card["path"])
        bar = st.progress(0.0, text=T("cls_running"))
        try:
            res = clf.classify(scene, window, stride=stride, progress=progress_cb(bar))
        except ValueError as e:
            bar.empty()
            st.error(str(e))
            return None
        bar.empty()
        save_result(res, desc)
    return scene, res


def prepare_state(desc, scene, res, bbox):
    win = res.window
    vv, vh, f, comp = scene_thumbnail(desc_key(desc), (win.col_off, win.row_off, win.width, win.height))
    view = window_bbox(scene, win)
    LON, LAT, bounds, _ = common_grid(view, 1000)
    labels_geo = sample_on_grid(scene, res.labels, win, res.cell, LON, LAT, fill=-1)
    conf_geo = sample_on_grid(scene, res.confidence, win, res.cell, LON, LAT)
    comp_rgba = np.dstack([comp, np.where(np.isnan(vv), 0, 255).astype(np.uint8)])
    comp_geo = sample_on_grid(scene, comp_rgba, win, f, LON, LAT)
    st.session_state["cls"] = {
        "desc": desc, "scene": scene, "res": res, "bbox": bbox, "bbox_view": view, "bounds": bounds,
        "center": ((view[1] + view[3]) / 2, (view[0] + view[2]) / 2), "labels_geo": labels_geo.astype(np.int16),
        "conf_geo": conf_geo, "comp_geo": comp_geo, "wc_geo": None, "wc_frac": None,
    }


def earthdata_login():
    with st.expander(T("edl_title")):
        if st.session_state.get("edl_creds"):
            st.success(T("edl_session_ok"))
        elif asf_client.has_netrc_login():
            st.success(T("edl_netrc_ok"))
        else:
            st.caption(T("edl_missing"))
        with st.form("edl"):
            u = st.text_input(T("edl_user"))
            p = st.text_input(T("edl_pass"), type="password")
            tok = st.text_input(T("edl_token"), type="password")
            if st.form_submit_button(T("edl_login")):
                st.session_state["edl_creds"] = {"token": tok} if tok else {"username": u, "password": p}
                st.session_state["asf_session"] = None
                if asf_session() is not None:
                    st.rerun()
        st.link_button(T("edl_register"), "https://urs.earthdata.nasa.gov/users/new")


def page_scenes():
    page_head(T("data_title"), T("data_sub"))
    left, right = st.columns([1, 2], gap="large")
    with left:
        preset = st.selectbox(T("preset"), list(ui.PRESETS), format_func=lambda k: ui.preset_label(k, lang()),
                              key=lkey("data_preset"))
        st.caption(T("draw_hint"))
        today = date.today()
        d1, d2 = st.columns(2)
        start = d1.date_input(T("date_from"), today - timedelta(days=30), key="data_start")
        end = d2.date_input(T("date_to"), today, key="data_end")
        product = st.radio(T("product"), ["GRD", "OPERA"], key=lkey("data_product"),
                           format_func=lambda p: T("product_grd") if p == "GRD" else T("product_opera"))
        direction = st.segmented_control(T("direction"), ["any", "ASCENDING", "DESCENDING"], default="any",
                                         key=lkey("data_dir"), format_func=lambda d: {"any": T("dir_any"),
                                                                                "ASCENDING": T("dir_asc"),
                                                                                "DESCENDING": T("dir_desc")}[d])
        direction = direction or "any"
        go = st.button(T("search"), type="primary", width="stretch")
        earthdata_login()

    drawn = st.session_state.get("data_drawn")
    bbox = tuple(drawn) if drawn else ui.PRESETS[preset]["bbox"]
    if st.session_state.get("_last_preset") != preset:
        st.session_state["_last_preset"] = preset
        st.session_state["data_drawn"] = None
        bbox = ui.PRESETS[preset]["bbox"]

    if go:
        with st.spinner("NASA ASF…"):
            try:
                recs = asf_client.search(asf_client.bbox_to_wkt(bbox),
                                         datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc),
                                         datetime.combine(end, datetime.max.time(), tzinfo=timezone.utc),
                                         product=product, direction=None if direction == "any" else direction)
            except Exception as e:
                st.error(f"ASF: {e}")
                recs = []
        st.session_state["search"] = {"records": recs, "bbox": bbox, "product": product}
        st.session_state["aoi"] = bbox

    res = st.session_state.get("search")
    with right:
        m = ui.base_map(center=((bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2), zoom=9)
        ui.add_bbox(m, bbox)
        sel_rec = st.session_state.get("data_selected")
        if res and res["records"]:
            for r in res["records"][:60]:
                color = ui.SERIES[0] if r.direction == "Ascending" else ui.SERIES[1]
                ui.add_footprint(m, r.footprint["coordinates"][0], r.name, color=color, weight=1,
                                 tooltip=f"{r.start:%Y-%m-%d %H:%M}, {r.platform}, track {r.track}")
            if sel_rec is not None and sel_rec < len(res["records"]):
                r = res["records"][sel_rec]
                ui.add_footprint(m, r.footprint["coordinates"][0], "selected", color="#ffffff", weight=3)
        ui.add_draw(m)
        m.fit_bounds([[bbox[1], bbox[0]], [bbox[3], bbox[2]]])
        state = st_folium(m, height=520, use_container_width=True, key="data_map",
                          returned_objects=["last_active_drawing"])
        new_box = ui.drawn_bbox(state)
        if new_box and new_box != st.session_state.get("data_drawn"):
            st.session_state["data_drawn"] = new_box
            st.session_state["aoi"] = new_box
            st.rerun()

    if not res:
        return
    recs = res["records"]
    if not recs:
        st.warning(T("found") + ": 0")
        return
    passes = asf_client.predict_next_passes(recs)
    c1, c2, c3 = st.columns(3)
    c1.metric(T("found"), len(recs) if res["product"] == "GRD" else
              f"{len(asf_client.group_acquisitions(recs))} ({len(recs)} bursts)")
    c2.metric(T("latest"), ago(recs[0].start), help=recs[0].name)
    if passes:
        nxt = passes[0]
        c3.metric(T("next_pass"), f"{nxt['next']:%d.%m %H:%M} UTC",
                  help=f"track {nxt['track']}, {dir_label(nxt['direction'])}, every {nxt['interval_days']:.0f} d")

    tab_scenes, tab_time, tab_mon = st.tabs([T("tab_scenes"), T("tab_timeline"), T("tab_monitor")])
    with tab_scenes:
        if res["product"] == "GRD":
            df = pd.DataFrame([{"UTC": r.start.strftime("%Y-%m-%d %H:%M"), "Sat": r.platform,
                                T("direction"): dir_label(r.direction), "Track": r.track, "MB": r.size_mb,
                                "Scene": r.name} for r in recs])
            st.caption(T("select_row"))
            ev = st.dataframe(df, on_select="rerun", selection_mode="single-row", hide_index=True,
                              width="stretch", key="data_table")
            rows = ev.selection.rows if ev and ev.selection else []
            if rows:
                st.session_state["data_selected"] = rows[0]
                scene_details(recs[rows[0]])
        else:
            groups = asf_client.group_acquisitions(recs)
            df = pd.DataFrame([{"UTC": g["start"].strftime("%Y-%m-%d %H:%M"), "Sat": g["platform"],
                                T("direction"): dir_label(g["direction"]), "Track": g["track"],
                                "Bursts": len(g["records"])} for g in groups])
            st.caption(T("select_row"))
            ev = st.dataframe(df, on_select="rerun", selection_mode="single-row", hide_index=True,
                              width="stretch", key="opera_table")
            rows = ev.selection.rows if ev and ev.selection else []
            if rows:
                opera_details(groups[rows[0]], res["bbox"])
    with tab_time:
        st.plotly_chart(ui.timeline(recs, lang()), width="stretch")
    with tab_mon:
        monitor_panel(res["bbox"], res["product"])


def scene_details(rec):
    with st.container(border=True):
        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            st.markdown(f"**{rec.name}**")
            st.write(f"{rec.start:%Y-%m-%d %H:%M:%S} UTC, {rec.platform}, {dir_label(rec.direction)}, "
                     f"track {rec.track}, {rec.polarization}, {rec.size_mb:,.0f} MB")
            if (SCENES_DIR / f"{rec.name}.SAFE" / ".complete").exists():
                st.success(T("dl_done"))
            elif st.button(T("dl_grd"), type="primary"):
                session = asf_session()
                if session is None:
                    st.warning(T("need_login"))
                else:
                    bar = st.progress(0.0, text="…")
                    try:
                        asf_client.download_grd(rec, SCENES_DIR, session, progress_cb(bar))
                        st.success(T("dl_done"))
                    except Exception as e:
                        st.error(f"Download failed: {e}")
        with c2:
            img = asf_client.fetch_quicklook(rec)
            if img:
                st.image(img, caption=T("quicklook"), width="stretch")


def opera_details(group, bbox):
    with st.container(border=True):
        st.markdown(f"**{group['platform']}, track {group['track']}, {group['start']:%Y-%m-%d %H:%M} UTC**")
        st.caption(", ".join(r.name.split("_")[3] for r in group["records"]))
        if st.button(T("dl_opera"), type="primary"):
            session = asf_session()
            if session is None:
                st.warning(T("need_login"))
                return
            bar = st.progress(0.0, text="…")
            try:
                asf_client.fetch_opera_aoi(group["records"], bbox, SCENES_DIR / "opera", session,
                                           progress=progress_cb(bar))
                st.success(T("dl_done"))
            except Exception as e:
                st.error(f"OPERA: {e}")


def monitor_panel(bbox, product):
    c1, c2 = st.columns([2, 1])
    enabled = c1.toggle(T("monitor_on"), key="monitor_on")
    minutes = c2.number_input(T("monitor_every"), 1, 240, 15, key="monitor_every")
    st.caption(T("monitor_cli"))

    def check():
        now = datetime.now(timezone.utc)
        try:
            recs = asf_client.search(asf_client.bbox_to_wkt(bbox), now - timedelta(days=3), product=product)
        except Exception as e:
            st.warning(f"ASF: {e}")
            return
        seen = st.session_state.setdefault("monitor_seen", set())
        new = [r for r in recs if r.name not in seen]
        first_run = not seen
        seen.update(r.name for r in recs)
        if new and not first_run:
            st.toast(f"{T('monitor_new')}: {new[0].start:%d.%m %H:%M} UTC")
            st.session_state.setdefault("monitor_events", []).insert(0, (now, new[0].name))
        st.write(f"{T('monitor_last')}: {now:%H:%M:%S} UTC. "
                 + (f"{T('latest')}: {recs[0].start:%Y-%m-%d %H:%M} UTC ({ago(recs[0].start)})" if recs
                    else T("monitor_none")))
        events = st.session_state.get("monitor_events", [])[:5]
        if events:
            st.markdown("\n".join(f"- {when:%H:%M} {name}" for when, name in events))

    if enabled:
        st.fragment(run_every=f"{int(minutes)}m")(check)()


def show_result_map(state: dict, key: str, height: int = 600, clickable: bool = False):
    m = ui.base_map(center=state["center"], zoom=10)
    ui.add_image(m, state["comp_geo"], state["bounds"], T("layer_sar"))
    alpha = int(255 * st.session_state.get("cls_opacity", 0.75))
    rgba = colorize(state["labels_geo"], alpha, state["conf_geo"], st.session_state.get("min_conf", 0.0))
    ui.add_image(m, rgba, state["bounds"], T("layer_cls"))
    if state.get("wc_geo") is not None:
        ui.add_image(m, colorize(state["wc_geo"], alpha), state["bounds"], T("layer_wc"), show=False)
    ui.add_legend(m, lang())
    folium.LayerControl(collapsed=True).add_to(m)
    m.fit_bounds(state["bounds"])
    out = st_folium(m, height=height, use_container_width=True, key=key,
                    returned_objects=["last_clicked"] if clickable else [], pixelated=True)
    return (out or {}).get("last_clicked") if clickable else None


def page_map():
    page_head(T("map_title"), T("map_sub"))
    scenes = list_scenes()
    cards = models()
    if not scenes or not cards:
        st.info(T("no_scenes"))
        st.page_link(PAGES["scenes"], label=T("go_scenes"))
        return
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([2.8, 1.8, 2.5, 1.4, 1.5], vertical_alignment="bottom")
        default = next((i for i, d in enumerate(scenes) if d.get("label") == "bundled"), 0)
        sidx = c1.selectbox(T("scene"), range(len(scenes)), index=default,
                            format_func=lambda i: scene_label(scenes[i]), key="cls_scene")
        with c2:
            bbox = aoi_picker("cls", default="kyiv")
        midx = c3.selectbox(T("model"), range(len(cards)), format_func=lambda i: model_label(cards[i]), key="cls_model")
        stride = c4.selectbox(T("detail"), [PATCH, PATCH // 2], key=lkey("cls_stride"),
                              format_func=lambda s: T("detail_fast") if s == PATCH else T("detail_fine"))
        run = c5.button(T("classify"), type="primary", width="stretch", key="cls_run")

    desc = scenes[sidx]
    first_visit = "cls" not in st.session_state and not st.session_state.get("first_map_done")
    if run or first_visit:
        st.session_state["first_map_done"] = True
        out = run_classification(desc, bbox, cards[midx], stride)
        if out:
            prepare_state(desc, out[0], out[1], bbox)
            st.session_state.pop("patch_pt", None)

    state = st.session_state.get("cls")
    if not state:
        return
    res, scene = state["res"], state["scene"]
    stats = res.stats()
    html(ui.totals_html(stats, lang()))
    st.caption(T("time_stats", n=num(res.n_patches), s=res.seconds) + f". {res.model_name}")

    left, right = st.columns([1.75, 1], gap="large")
    with left:
        s1, s2 = st.columns(2)
        s1.slider(T("opacity"), 0.0, 1.0, 0.75, 0.05, key="cls_opacity")
        s2.slider(T("low_conf"), 0.0, 0.9, 0.0, 0.05, key="min_conf")
        click = show_result_map(state, key="cls_map", height=560, clickable=True)
        if click and (click["lat"], click["lng"]) != st.session_state.get("cls_last_click"):
            st.session_state["cls_last_click"] = (click["lat"], click["lng"])
            st.session_state["patch_pt"] = (click["lat"], click["lng"])
    with right:
        st.subheader(T("inspect_title"))
        pt = st.session_state.get("patch_pt")
        if pt:
            patch_panel(scene, cards, pt)
        else:
            st.caption(T("inspect_hint"))

    tab_stats, tab_check, tab_patch, tab_exp = st.tabs(
        [T("tab_stats"), T("tab_check"), T("tab_patches"), T("tab_export")])
    with tab_stats:
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown(f"**{T('areas')}**")
            st.plotly_chart(ui.area_bars(stats, lang()), width="stretch", key="area_bars")
        with b:
            conf = res.confidence
            st.markdown(f"**{T('conf_title')}**. {T('conf_mean')}: {np.nanmean(conf) * 100:.1f}%")
            st.plotly_chart(ui.confidence_hist(conf, lang()), width="stretch", key="conf_hist")
    with tab_check:
        st.caption(T("wc_intro"))
        if st.button(T("wc_button"), key="wc_button"):
            with st.spinner("ESA WorldCover…"):
                state["wc_frac"] = wc_cell_fractions(scene, res)
                state["wc_geo"] = worldcover_grid(tuple(state["bbox_view"]), state["labels_geo"].shape)
        if state.get("wc_frac") is not None:
            wc_summary(state["wc_frac"], res)
    with tab_patch:
        st.caption(T("patches_intro"))
        patch_gallery(scene, res)
    with tab_exp:
        st.caption(T("export_intro"))
        e1, e2, e3, _ = st.columns([1, 1, 1, 2])
        e1.download_button("GeoTIFF", class_map_geotiff(scene, res, state["bbox_view"]),
                           file_name=f"sarman_{res.source_name[:40]}.tif", mime="image/tiff", width="stretch")
        e2.download_button("PNG", ui.png_bytes(colorize(state["labels_geo"], 255)),
                           file_name=f"sarman_{res.source_name[:40]}.png", mime="image/png", width="stretch")
        e3.download_button("CSV", stats_csv(res), file_name="sarman_stats.csv", mime="text/csv",
                           width="stretch")


def wc_summary(frac, res):
    pure = (frac.max(-1) >= 0.75) & res.valid
    major = frac.argmax(-1)
    lab = res.labels
    agree = (lab == major)[pure]
    c1, c2 = st.columns([1, 2], gap="large")
    c1.metric(T("wc_compare"), f"{agree.mean() * 100:.1f}%" if agree.size else "–", help=T("wc_compare_help"))
    rows = []
    for k, c in enumerate(CLASSES):
        m_ref, m_pred = pure & (major == k), pure & (lab == k)
        rows.append({T("class"): cname(c),
                     "Recall": f"{(lab[m_ref] == k).mean() * 100:.0f}%" if m_ref.any() else "–",
                     "Precision": f"{(major[m_pred] == k).mean() * 100:.0f}%" if m_pred.any() else "–",
                     "n": int(m_ref.sum())})
    c2.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def patch_gallery(scene, res, n: int = 18):
    from rasterio.windows import Window

    if st.button(T("patches_more"), key="gallery_reroll"):
        st.session_state["gallery_seed"] = int(st.session_state.get("gallery_seed", 0)) + 1
    rng = np.random.default_rng(int(st.session_state.get("gallery_seed", 0)))
    cells = np.argwhere(res.valid)
    if len(cells) == 0:
        return
    pick = cells[rng.choice(len(cells), min(n, len(cells)), replace=False)]
    cols = st.columns(6)
    for k, (i, j) in enumerate(pick):
        win = Window(int(res.window.col_off + j * res.cell), int(res.window.row_off + i * res.cell), PATCH, PATCH)
        if getattr(scene, "calibrated", False):
            vv, vh = scene.read(win, "gamma0")
            img = composite_rgb(vv, vh)
        else:
            vv, vh = scene.read_dn(win)
            img = composite_from_dn(vv, vh)
        c = CLASSES[res.labels[i, j]]
        cols[k % 6].image(ui.upscale(img, 160), caption=f"{cname(c)}, {res.confidence[i, j] * 100:.0f}%")


def page_change():
    page_head(T("chg_title"), T("chg_sub"))
    scenes = list_scenes()
    cards = models()
    if len(scenes) < 2:
        st.info(T("need_two"))
        return
    with st.container(border=True):
        c1, c2 = st.columns(2)
        ia = c1.selectbox(T("before"), range(len(scenes)), index=min(1, len(scenes) - 1),
                          format_func=lambda i: scene_label(scenes[i]), key="chg_a")
        ib = c2.selectbox(T("after"), range(len(scenes)), index=0, format_func=lambda i: scene_label(scenes[i]),
                          key="chg_b")
        c3, c4, c5 = st.columns([2, 2, 1], vertical_alignment="bottom")
        with c3:
            bbox = aoi_picker("chg", allow_whole=False, default="search" if st.session_state.get("aoi") else "kyiv")
        midx = c4.selectbox(T("model"), range(len(cards)), format_func=lambda i: model_label(cards[i]), key="chg_model")
        run = c5.button(T("compare"), type="primary", width="stretch", key="chg_run")
        st.caption(T("chg_note"))

    if run:
        if ia == ib:
            st.warning(T("same_scene"))
            return
        st.session_state.pop("chg", None)
        sa, sb = get_scene(desc_key(scenes[ia])), get_scene(desc_key(scenes[ib]))
        issues = comparison_issues(sa, sb)
        if issues:
            st.warning(T("chg_incompatible") + " " + ", ".join(T("incompatible_" + i) for i in issues))
            return
        da, db = scenes[ia].get("date"), scenes[ib].get("date")
        if da and db and da >= db:
            st.warning(T("chg_date_order"))
            return
        outs, thumbs = [], []
        for i in (ia, ib):
            out = run_classification(scenes[i], bbox, cards[midx], PATCH)
            if not out:
                return
            scene, res = out
            w = res.window
            vv, vh, f, comp = scene_thumbnail(desc_key(scenes[i]), (w.col_off, w.row_off, w.width, w.height))
            outs.append((scene, res, comp, f))
            thumbs.append((vv, f))
        (sa, ra, ca, fa), (sb, rb, cb, fb) = outs
        try:
            chg = compare(ra, sa, rb, sb, bbox, max_px=900, thumbs=thumbs)
        except ValueError as e:
            st.warning(str(e))
            return
        LON, LAT, _, _ = common_grid(bbox, 900)
        st.session_state["chg"] = {"chg": chg, "bbox": bbox,
                                   "comp_a": sample_on_grid(sa, ca, ra.window, fa, LON, LAT),
                                   "comp_b": sample_on_grid(sb, cb, rb.window, fb, LON, LAT),
                                   "dates": (scenes[ia].get("date"), scenes[ib].get("date"))}

    state = st.session_state.get("chg")
    if not state:
        return
    chg = state["chg"]
    summ = chg.summary()
    da, db = state["dates"]
    html(ui.row_html([
        {"label": T("changed_area"), "value": f"{summ['changed_km2']:,.1f}", "unit": km2()},
        {"label": T("changed_share"), "value": f"{summ['changed_share'] * 100:.1f}%"},
        {"label": T("days_between"), "value": f"{abs((db - da).days)}" if da and db else "–",
         "unit": T("days_unit") if da and db else ""},
    ]))

    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown(f"**{T('slider_title')}**")
        mode = st.segmented_control(T("slider_title"), ["SAR", T("layer_cls")], default="SAR", key="chg_slider_mode",
                                    label_visibility="collapsed")
        if mode == "SAR":
            a, b = state["comp_a"][..., :3], state["comp_b"][..., :3]
        else:
            a, b = colorize(chg.before, 255)[..., :3], colorize(chg.after, 255)[..., :3]
        st.components.v1.html(ui.before_after_html(a, b, da.strftime("%Y-%m-%d") if da else T("before"),
                                                   db.strftime("%Y-%m-%d") if db else T("after"), height=480),
                              height=500)
    with right:
        st.markdown(f"**{T('transitions')}**")
        mat = chg.transitions()
        names = [cname(c) for c in CLASSES]
        st.plotly_chart(ui.transition_heatmap(mat, lang()), width="stretch", key="chg_matrix")
        st.markdown(f"**{T('top_changes')}**")
        pairs = [(mat[i, j], i, j) for i in range(4) for j in range(4) if i != j and mat[i, j] > 0]
        top = sorted(pairs, reverse=True)[:5]
        if top:
            st.markdown("\n".join(f"- {names[i]} → {names[j]}: **{v:,.1f} {km2()}**" for v, i, j in top))

    bbox = state["bbox"]
    m = ui.base_map(center=((bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2), zoom=10)
    ui.add_image(m, state["comp_b"], chg.bounds, T("layer_sar"), show=False)
    ui.add_image(m, colorize(np.where(chg.changed, chg.after, -1), 220), chg.bounds, T("changed_layer"))
    if chg.db_diff is not None:
        ui.add_image(m, diverging_rgba(chg.db_diff), chg.bounds, T("db_layer"), show=False)
    ui.add_legend(m, lang(), T("changed_layer"))
    folium.LayerControl(collapsed=True).add_to(m)
    m.fit_bounds(chg.bounds)
    st_folium(m, height=520, use_container_width=True, key="chg_map", returned_objects=[], pixelated=True)


def patch_panel(scene, cards, pt):
    from rasterio.windows import Window

    r, c = scene.to_rowcol(np.array([pt[1]]), np.array([pt[0]]))
    if not np.isfinite(r[0]):
        st.warning(T("outside"))
        return
    r0, c0 = int(r[0]) - PATCH // 2, int(c[0]) - PATCH // 2
    win = Window(c0, r0, PATCH, PATCH)
    if getattr(scene, "calibrated", False):
        pvv, pvh = scene.read(win, "gamma0")
        img = composite_rgb(pvv, pvh)
    else:
        pvv, pvh = scene.read_dn(win)
        img = composite_from_dn(pvv, pvh)
    ground_m = PATCH * scene.pixel_size_m()
    a, b = st.columns([1, 1.2], gap="medium")
    a.image(ui.upscale(img, 256), width="stretch")
    with b:
        st.markdown(f"**{pt[0]:.4f}° N, {pt[1]:.4f}° E**")
        st.caption(f"64 × 64 px = {ground_m:.0f} × {ground_m:.0f} m")
        if getattr(scene, "calibrated", False):
            mv, mh = lin_to_db(np.nanmean(pvv)), lin_to_db(np.nanmean(pvh))
            st.markdown(f"{T('patch_values')}:  \nVV **{mv:.1f} dB**  \nVH **{mh:.1f} dB**  \nVH/VV **{mh - mv:.1f} dB**")
    shown = [cards[0]] + [cd for cd in cards[1:] if cd["input"]["features"] == "legacy"][:1]
    probs = {}
    for card in shown:
        clf = get_classifier(card["path"])
        x, _ = clf.features_for_strip(scene, win, [(0, 0)])
        probs[card["name"].replace("SARMAN-CNN ", "")] = clf.predict(x)[0]
    best = CLASSES[int(np.argmax(next(iter(probs.values()))))]
    st.markdown(f"**{T('probs')}**: {cname(best)}")
    st.plotly_chart(ui.prob_bars(probs, lang()), width="stretch", key="patch_probs")
    try:
        gr = (np.arange(8) + 0.5) * 8
        R, C = np.meshgrid(r0 + gr, c0 + gr, indexing="ij")
        lon, lat = scene.to_lonlat(R.ravel(), C.ravel())
        names = pd.Series([wc.WC_NAMES.get(int(x), str(x)) for x in wc.sample_points(lon, lat)]).value_counts(normalize=True)
        st.caption(f"{T('wc_patch')}: " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in names.items()))
    except Exception:
        pass


def load_experiments():
    p = MODELS_DIR / "experiments.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


@st.cache_data(show_spinner=False)
def dataset_summary():
    p = MODELS_DIR / "dataset_summary.npz"
    return dict(np.load(p)) if p.exists() else None


def experiment_label(r: dict) -> str:
    ua = lang() == "ua"
    labels = {"manual": "ручні мітки" if ua else "hand labels", "auto": "мітки WorldCover" if ua else "WorldCover labels"}
    feats = {"legacy": "8-біт JPEG" if ua else "8-bit JPEG", "db3": "калібрований γ⁰" if ua else "calibrated γ⁰"}
    if r["model"].startswith("Original"):
        return "Початкова модель v2" if ua else "Initial model v2"
    if r["model"].startswith("Random Forest"):
        return f"Random Forest, {labels.get(r['labels'], r['labels'])}"
    name = "CNN v2" if r["model"] == "CNN v2" else "CNN v3"
    res = ", 10+30 м" if r.get("multires") and ua else (", 10+30 m" if r.get("multires") else "")
    default = f" ({T('default_model')})" if r.get("multires") else ""
    return f"{name}, {feats.get(r['features'], r['features'])}, {labels.get(r['labels'], r['labels'])}{res}{default}"


def page_model():
    page_head(T("model_title"), T("model_sub"))
    cards = models()
    if not cards:
        st.warning("models/ is empty")
        return
    midx = st.selectbox(T("model"), range(len(cards)), format_func=lambda i: cards[i]["name"], key="model_sel")
    card = cards[midx]
    mt = card.get("metrics", {})
    test = mt.get("test", {})
    main = test.get("auto") or test.get("manual") or {}

    def pct(key):
        v = test.get(key, {}).get("accuracy")
        return f"{v * 100:.1f}%" if v is not None else "–"

    def n(key):
        return num(test.get(key, {}).get("n", 0))

    figs = [{"label": T("fig_auto"), "value": pct("auto"), "sub": T("fig_n", n=n("auto"))}]
    if "auto_30m" in test:
        figs.append({"label": T("fig_30m"), "value": pct("auto_30m"), "sub": T("fig_n", n=n("auto_30m"))})
    if "map" in test:
        figs.append({"label": T("fig_map"), "value": pct("map"), "sub": T("fig_cells", n=n("map"))})
    if "manual" in test:
        sub = T("fig_n", n=n("manual"))
        if "consensus" in test:
            sub = T("fig_manual_sub", n=n("manual"), k=n("consensus"), c=pct("consensus"))
        figs.append({"label": T("fig_manual"), "value": pct("manual"), "sub": sub})
    html(ui.row_html(figs))
    st.caption(T("fig_note"))

    if main:
        left, right = st.columns([1.1, 1], gap="large")
        with left:
            st.markdown(f"**{T('cm')}**")
            st.plotly_chart(ui.confusion_heatmap(main["confusion_matrix"], lang()), width="stretch")
        with right:
            st.markdown(f"**{T('per_class')}**")
            rows = [{T("class"): cname(c), "Precision": f"{v['precision'] * 100:.1f}%",
                     "Recall": f"{v['recall'] * 100:.1f}%", "F1": f"{v['f1']:.3f}", "n": v["support"]}
                    for c, v in main["per_class"].items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            hist = card.get("training", {}).get("history")
            if hist:
                st.markdown(f"**{T('curves')}**")
                st.plotly_chart(ui.curves(hist, [("loss", "train"), ("val_loss", "validation")]),
                                width="stretch")

    st.subheader(T("method_title"))
    m1, m2 = st.columns(2, gap="large")
    for col, key in zip([m1, m2, m1, m2], ["split", "labels", "phys", "res"]):
        col.markdown(f"**{T(f'method_{key}_t')}**  \n{T(f'method_{key}')}")

    exps = load_experiments()
    if exps:
        st.subheader(T("experiments"))
        rows = [{"label": experiment_label(r), "auto": r["test"].get("auto", {}).get("accuracy"),
                 "consensus": r["test"].get("consensus", {}).get("accuracy"),
                 "map": r["test"].get("map", {}).get("accuracy")} for r in exps]
        series = [("auto", T("exp_auto")), ("consensus", T("exp_consensus"))]
        if any(r["map"] for r in rows):
            series.append(("map", T("exp_map")))
        st.plotly_chart(ui.experiments_bars(rows, series), width="stretch")
        st.caption(T("exp_help"))

    ds = dataset_summary()
    if ds is not None:
        import plotly.graph_objects as go

        st.subheader(T("split_map"))
        fig = go.Figure()
        for k, name in enumerate(["train", "validation", "test"]):
            m = ds["split"] == k
            fig.add_trace(go.Scattergl(x=ds["lon"][m], y=ds["lat"][m], mode="markers", name=name,
                                       marker=dict(size=4, color=ui.SERIES[k])))
        fig.update_yaxes(scaleanchor="x", scaleratio=1 / np.cos(np.radians(50.6)), title="lat")
        fig.update_xaxes(title="lon")
        st.plotly_chart(ui._layout(fig, height=440), width="stretch")


def page_about():
    ua = lang() == "ua"
    page_head(T("about_title"), T("tagline"))
    cards = models()
    stem = Path(cards[0].get("path", "x")).stem if cards else "x"
    sar_img, map_img = IMG_DIR / "kyiv_sar.png", IMG_DIR / f"kyiv_{stem}.png"
    if sar_img.exists() and map_img.exists():
        a, b = st.columns(2, gap="medium")
        a.image(str(sar_img), width="stretch", caption=T("home_radar_cap"))
        b.image(str(map_img), width="stretch", caption=T("home_map_cap"))
        html(ui.legend_html(lang()))
    st.subheader(T("home_how"))
    html(ui.steps_html([(T(f"step{i}_t"), T(f"step{i}")) for i in range(1, 6)]))
    st.markdown(ABOUT_UA if ua else ABOUT_EN)
    ds = dataset_summary()
    if ds is not None:
        st.subheader("Радарні «відбитки» класів" if ua else "Radar fingerprints of the classes")
        st.caption("Середні γ⁰ VV і VH для однорідних патчів Київщини (листопад 2025). Вода темна в обох каналах, "
                   "ліс має сильне об’ємне розсіювання у VH, забудова найяскравіша через подвійне відбиття."
                   if ua else
                   "Mean γ⁰ VV and VH of homogeneous patches in the Kyiv region (November 2025). Water is dark in both "
                   "channels, forest has strong volume scattering in VH, built-up areas are brightest (double bounce).")
        st.plotly_chart(ui.signature_scatter(ds["vv_db"], ds["vh_db"], ds["y"], lang()), width="stretch")
    st.markdown(CREDITS)
    try:
        shown = DATA_DIR.relative_to(ROOT)
    except ValueError:
        shown = DATA_DIR
    st.caption(f"{T('version')} {__version__}. {T('data_folder')}: {shown}")


ABOUT_UA = """
**SARMAN** автоматично визначає тип земної поверхні (**забудова, поля та луки, ліс, вода**) за радарними
знімками супутників **Sentinel-1** (C-діапазон, 5,4 ГГц). Радар із синтезованою апертурою сам «освітлює»
Землю мікрохвилями, тому бачить крізь хмари й дим і працює вночі.

**Чому два канали?**
* **VV** (передача й прийом вертикально) чутливий до шорсткості поверхні: гладка вода дзеркально відбиває
  сигнал убік і виглядає темною, міста яскраві через подвійне відбиття «стіна + земля».
* **VH** (перехресна поляризація) виникає при багаторазовому розсіюванні в об’ємі, наприклад у кронах дерев.
  Тому відношення **VH/VV** є природним індикатором рослинності й подається в третій канал нейромережі.

**Можливості версії 3**
1. Пряме підключення до **Alaska Satellite Facility**: пошук свіжих прольотів над будь-якою областю, прогноз
   наступного прольоту, завантаження лише потрібних каналів, моніторинг у реальному часі.
2. **Радіометричне калібрування** (DN → γ⁰) і видалення теплового шуму за метаданими знімка.
3. **Просторова перевірка точності** на ділянках ~10×10 км, яких модель не бачила.
4. **Напівавтоматична розмітка** за ESA WorldCover і компактна CNN з аугментацією для даних 10 і 30 м.
5. Інтерфейс: карта на мапі світу, площі класів, порівняння дат, експорт GeoTIFF, PNG і CSV.
"""

ABOUT_EN = """
**SARMAN** automatically maps the land surface (**built-up, fields & grassland, forest, water**) from
**Sentinel-1** radar images (C-band, 5.4 GHz). A synthetic aperture radar illuminates the Earth with its own
microwaves, so it sees through clouds and smoke and works at night.

**Why two channels?**
* **VV** (vertical transmit and receive) is sensitive to surface roughness: smooth water reflects the pulse away and
  looks dark, cities are bright because of the wall–ground double bounce.
* **VH** (cross-polarisation) comes from multiple scattering inside a volume such as tree crowns, so the **VH/VV**
  ratio is a natural vegetation indicator and is fed to the network's third channel.

**Version 3 features**
1. Direct link to the **Alaska Satellite Facility**: fresh passes over any area, next-pass forecast, download of only
   the needed bands, real-time monitoring.
2. **Radiometric calibration** (DN → γ⁰) and thermal-noise removal from the product metadata.
3. **Spatial accuracy assessment** on ~10×10 km blocks the model never saw.
4. **Semi-automatic labels** from ESA WorldCover and a compact CNN with augmentation for 10 and 30 m data.
5. Interface: results on a world map, class areas, date comparison, GeoTIFF, PNG and CSV export.
"""

CREDITS = """
---
**Дані / Data:** Copernicus Sentinel-1 (ESA), via ASF DAAC and NASA Earthdata. OPERA RTC-S1 (NASA JPL).
ESA WorldCover 2021 (CC BY 4.0). Basemaps © Esri, © OpenStreetMap contributors.

**Автор / Author:** Пугач Всеволод, Політехнічний ліцей НТУУ «КПІ». [GitHub](https://github.com/Semfayni/SARMAN)
"""


PAGES = {
    "map": st.Page(page_map, title=T("nav_map"), default=True),
    "change": st.Page(page_change, title=T("nav_change"), url_path="change"),
    "scenes": st.Page(page_scenes, title=T("nav_scenes"), url_path="scenes"),
    "model": st.Page(page_model, title=T("nav_model"), url_path="model"),
    "about": st.Page(page_about, title=T("nav_about"), url_path="about"),
}

ui.inject_css()
_test_page = os.environ.get("SARMAN_TEST_PAGE")
if _test_page:
    {"map": page_map, "change": page_change, "scenes": page_scenes, "model": page_model,
     "about": page_about}[_test_page]()
else:
    st.navigation(list(PAGES.values()), position="top").run()
