from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import asf_client
from .config import CLASSES, LOCAL_SCENE, RESULTS_DIR, SCENES_DIR


def _bbox(args):
    from .ui import PRESETS

    if args.bbox:
        return tuple(args.bbox)
    if args.preset:
        return PRESETS[args.preset]["bbox"]
    return None


def _print_records(recs, limit=20):
    for r in recs[:limit]:
        print(f"{r.start:%Y-%m-%d %H:%M} UTC  {r.platform:12s} {r.direction:10s} T{r.track:03d}  "
              f"{r.size_mb:8.0f} MB  {r.name}")


def cmd_search(args):
    bbox = _bbox(args) or (30.2, 50.3, 30.8, 50.6)
    recs = asf_client.search(asf_client.bbox_to_wkt(bbox), datetime.now(timezone.utc) - timedelta(days=args.days),
                             product=args.product)
    print(f"{len(recs)} {args.product} products over {bbox} in the last {args.days} days\n")
    _print_records(recs, args.limit)
    print("\nNext expected passes:")
    for p in asf_client.predict_next_passes(recs)[:6]:
        print(f"  track {p['track']:3d} {p['direction']:10s} last {p['last']:%m-%d %H:%M}  "
              f"next ≈ {p['next']:%Y-%m-%d %H:%M} UTC (every {p['interval_days']:.0f} d)")


def cmd_download(args):
    record = asf_client.find_grd(args.scene)
    if record is None:
        sys.exit(f"GRD-HD product not found: {args.scene}")
    session = asf_client.make_session()
    path = asf_client.download_grd(record, SCENES_DIR, session,
                                   lambda f, m: print(f"\r{f * 100:5.1f}%  {m}      ", end="", flush=True))
    print(f"\nsaved {path}")


def _open(scene_arg: str):
    from .s1_safe import GRDScene
    from .sources import GeoTiffPair

    if scene_arg == "local":
        return GRDScene(LOCAL_SCENE["vv"], LOCAL_SCENE["vh"], LOCAL_SCENE["meta"], LOCAL_SCENE["name"])
    p = Path(scene_arg)
    if not p.exists():
        p = SCENES_DIR / (scene_arg if scene_arg.endswith(".SAFE") else scene_arg + ".SAFE")
    if p.suffix.upper() == ".SAFE":
        return GRDScene.from_safe(p)
    if p.name.endswith("_VV.tif"):
        return GeoTiffPair(p, p.with_name(p.name.replace("_VV.tif", "_VH.tif")))
    sys.exit(f"Cannot open scene {scene_arg}")


def _model(path: str | None):
    from .classifier import SARClassifier, list_models

    cards = list_models()
    if path:
        cards = [c for c in cards if Path(c["path"]).stem == Path(path).stem]
        if not cards:
            raise ValueError(f"Model not found: {path}")
    if not cards:
        raise ValueError("No model files found")
    return SARClassifier(cards[0])


def classify_and_save(source, bbox, clf, stride=64, out: Path | None = None):
    from .classifier import colorize, geocode
    from .export import class_map_geotiff, stats_csv
    from PIL import Image

    window = source.full_window() if bbox is None else source.window_from_bbox(bbox)
    if window is None:
        raise ValueError("area does not overlap the scene")
    res = clf.classify(source, window, stride=stride,
                       progress=lambda f, m: print(f"\r{f * 100:5.1f}%  {m}      ", end="", flush=True))
    print()
    out = out or RESULTS_DIR / f"{source.name}_{datetime.now():%Y%m%d%H%M%S}.tif"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(class_map_geotiff(source, res, bbox))
    img, _ = geocode(source, colorize(res.labels), window, res.cell, 1200, bbox)
    Image.fromarray(img).save(out.with_suffix(".png"))
    out.with_suffix(".csv").write_bytes(stats_csv(res))
    return res, out


def cmd_classify(args):
    source = _open(args.scene)
    clf = _model(args.model)
    res, out = classify_and_save(source, _bbox(args), clf, args.stride, Path(args.out) if args.out else None)
    print(f"{res.model_name} · {res.n_patches} patches · {res.seconds:.1f} s")
    for s in res.stats():
        print(f"  {s['class']:10s} {s['area_km2']:10.1f} km²  {s['share'] * 100:5.1f}%  conf {s['mean_conf']:.2f}")
    print(f"saved {out} (+ .png, .csv)")


def cmd_watch(args):
    bbox = _bbox(args) or (30.2, 50.3, 30.8, 50.6)
    wkt = asf_client.bbox_to_wkt(bbox)
    log = RESULTS_DIR / "monitor_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    clf = _model(args.model) if args.auto else None
    session = asf_client.make_session() if args.auto else None
    print(f"Watching {bbox} for new Sentinel-1 {args.product} passes every {args.interval} min. Ctrl+C to stop.")
    first = True
    while True:
        try:
            recs = asf_client.search(wkt, datetime.now(timezone.utc) - timedelta(days=args.days), product=args.product)
        except Exception as e:
            print(f"[{datetime.now():%H:%M}] ASF error: {e}")
            time.sleep(60)
            continue
        groups = asf_client.group_acquisitions(recs)
        new = [g for g in groups if g["records"][0].name not in seen]
        for g in groups:
            seen.add(g["records"][0].name)
        stamp = f"[{datetime.now():%Y-%m-%d %H:%M}]"
        if first and not args.process_existing:
            print(f"{stamp} {len(groups)} passes already available; latest {groups[0]['start']:%Y-%m-%d %H:%M} UTC"
                  if groups else f"{stamp} no passes yet")
            new = []
        first = False
        for g in reversed(new):
            print(f"{stamp} NEW pass {g['platform']} track {g['track']} {g['start']:%Y-%m-%d %H:%M} UTC")
            event = {"time": datetime.now(timezone.utc).isoformat(), "pass": g["start"].isoformat(),
                     "platform": g["platform"], "track": g["track"], "products": [r.name for r in g["records"]]}
            if args.auto:
                try:
                    if args.product == "OPERA":
                        vv, vh = asf_client.fetch_opera_aoi(g["records"], bbox, SCENES_DIR / "opera", session)
                        source = _open(str(vv))
                    else:
                        safe = asf_client.download_grd(g["records"][0], SCENES_DIR, session,
                                                       lambda f, m: print(f"\r  download {f * 100:5.1f}% {m}   ",
                                                                          end="", flush=True))
                        print()
                        source = _open(str(safe))
                    res, out = classify_and_save(source, bbox, clf)
                    event["result"] = str(out)
                    event["areas_km2"] = {s["class"]: round(s["area_km2"], 2) for s in res.stats()}
                    print("  " + ", ".join(f"{c}: {event['areas_km2'][c]} km²" for c in CLASSES))
                except Exception as e:
                    event["error"] = str(e)
                    print(f"  processing failed: {e}")
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        if not new:
            print(f"{stamp} no new passes", flush=True)
        time.sleep(args.interval * 60)


def main(argv=None):
    from .ui import PRESETS

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(prog="python -m sarman", description="SARMAN — Sentinel-1 land-cover classification")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def area(p):
        p.add_argument("--preset", choices=list(PRESETS))
        p.add_argument("--bbox", type=float, nargs=4, metavar=("W", "S", "E", "N"))

    p = sub.add_parser("search", help="find Sentinel-1 acquisitions at ASF")
    area(p)
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--product", choices=["GRD", "OPERA"], default="GRD")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("download", help="download VV/VH + metadata of a GRD-HD scene")
    p.add_argument("scene")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("classify", help="classify a scene or an area of it")
    p.add_argument("--scene", default="local", help="'local', a .SAFE folder/name or an *_VV.tif file")
    area(p)
    p.add_argument("--model", default=None)
    p.add_argument("--stride", type=int, default=64, choices=[64, 32, 16])
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_classify)

    p = sub.add_parser("watch", help="real-time monitoring of an area")
    area(p)
    p.add_argument("--product", choices=["GRD", "OPERA"], default="OPERA")
    p.add_argument("--interval", type=int, default=30, help="minutes between checks")
    p.add_argument("--days", type=int, default=3)
    p.add_argument("--auto", action="store_true", help="download and classify every new pass")
    p.add_argument("--process-existing", action="store_true", help="also process passes found on the first check")
    p.add_argument("--model", default=None)
    p.set_defaults(func=cmd_watch)

    args = ap.parse_args(argv)
    if hasattr(args, "interval") and args.interval <= 0:
        ap.error("--interval must be positive")
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
