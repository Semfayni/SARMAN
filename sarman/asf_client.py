from __future__ import annotations

import netrc
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

EDL_HOST = "urs.earthdata.nasa.gov"
Progress = Callable[[float, str], None]


def _noop(_: float, __: str = "") -> None:
    pass


def netrc_path() -> Path:
    return Path(os.environ.get("NETRC", Path.home() / ".netrc"))


def has_netrc_login() -> bool:
    p = netrc_path()
    if not p.exists():
        return False
    try:
        return netrc.netrc(str(p)).authenticators(EDL_HOST) is not None
    except (netrc.NetrcParseError, OSError):
        return False


def make_session(username: str | None = None, password: str | None = None, token: str | None = None):
    import asf_search as asf

    session = asf.ASFSession()
    if token:
        session.auth_with_token(token)
    elif username and password:
        session.auth_with_creds(username, password)
    elif has_netrc_login():
        login, _, pwd = netrc.netrc(str(netrc_path())).authenticators(EDL_HOST)
        session.auth_with_creds(login, pwd)
    return session


@dataclass
class SceneRecord:
    name: str
    start: datetime
    platform: str
    direction: str
    track: int
    frame: int | None
    size_mb: float
    browse: str | None
    url: str
    footprint: dict
    product_type: str
    polarization: str
    product: object

    @property
    def age_hours(self) -> float:
        return (datetime.now(timezone.utc) - self.start).total_seconds() / 3600


def bbox_to_wkt(bbox: tuple[float, float, float, float]) -> str:
    w, s, e, n = bbox
    return f"POLYGON(({w} {s},{e} {s},{e} {n},{w} {n},{w} {s}))"


def _parse_time(t: str) -> datetime:
    return datetime.fromisoformat(t.replace("Z", "+00:00")).astimezone(timezone.utc)


def _to_record(p, product: str) -> SceneRecord:
    pr = p.properties
    size = pr.get("bytes")
    if isinstance(size, dict):
        size = sum(v.get("bytes", 0) for v in size.values())
    browse = pr.get("browse")
    if isinstance(browse, list):
        browse = browse[0] if browse else None
    pol = pr.get("polarization")
    return SceneRecord(
        name=pr.get("sceneName") or pr.get("fileID"),
        start=_parse_time(pr["startTime"]),
        platform=pr.get("platform", ""),
        direction=(pr.get("flightDirection") or "").title(),
        track=int(pr.get("pathNumber") or 0),
        frame=pr.get("frameNumber"),
        size_mb=round((size or 0) / 1e6, 1),
        browse=browse,
        url=pr.get("url", ""),
        footprint=p.geometry,
        product_type=product,
        polarization="+".join(pol) if isinstance(pol, list) else str(pol),
        product=p,
    )


def find_grd(scene_name: str) -> SceneRecord | None:
    import asf_search as asf

    hits = [p for p in asf.granule_search([scene_name]) if p.properties.get("processingLevel") == "GRD_HD"]
    return _to_record(hits[0], "GRD") if hits else None


def search(aoi_wkt: str, start: datetime, end: datetime | None = None, product: str = "GRD",
           direction: str | None = None, max_results: int = 250) -> list[SceneRecord]:
    import asf_search as asf

    asf.constants.INTERNAL.CMR_TIMEOUT = 90
    opts = dict(intersectsWith=aoi_wkt, start=start, end=end or datetime.now(timezone.utc), maxResults=max_results)
    if direction:
        opts["flightDirection"] = direction.upper()
    if product == "GRD":
        res = asf.search(platform=[asf.PLATFORM.SENTINEL1], processingLevel=[asf.PRODUCT_TYPE.GRD_HD],
                         beamMode=["IW"], **opts)
    elif product == "OPERA":
        res = asf.search(dataset=[asf.DATASET.OPERA_S1], processingLevel=["RTC"], **opts)
    else:
        raise ValueError(product)
    out = [_to_record(p, product) for p in res]
    out.sort(key=lambda r: r.start, reverse=True)
    return out


def group_acquisitions(records: Iterable[SceneRecord]) -> list[dict]:
    groups: dict[tuple, list[SceneRecord]] = defaultdict(list)
    for r in records:
        key = (r.platform, r.track, r.start.strftime("%Y-%m-%dT%H"))
        groups[key].append(r)
    out = []
    for (platform, track, _), recs in groups.items():
        recs.sort(key=lambda r: r.start)
        out.append({"platform": platform, "track": track, "direction": recs[0].direction,
                    "start": recs[0].start, "records": recs, "size_mb": sum(r.size_mb for r in recs)})
    out.sort(key=lambda g: g["start"], reverse=True)
    return out


def predict_next_passes(records: Iterable[SceneRecord], now: datetime | None = None) -> list[dict]:
    now = now or datetime.now(timezone.utc)
    by_track: dict[tuple, list[datetime]] = defaultdict(list)
    for r in records:
        by_track[(r.track, r.direction)].append(r.start)
    out = []
    for (track, direction), times in by_track.items():
        uniq: dict[str, datetime] = {}
        for tm in sorted(times):
            uniq.setdefault(tm.strftime("%Y%m%d%H"), tm)
        days = sorted(uniq.values())
        if not days:
            continue
        gaps = [(b - a).total_seconds() / 86400 for a, b in zip(days, days[1:]) if (b - a).days >= 1]
        interval = float(np.median(gaps)) if gaps else 12.0
        interval = min([6.0, 12.0], key=lambda v: abs(v - interval)) if 4 < interval < 14 else interval
        nxt = days[-1]
        while nxt <= now:
            nxt += timedelta(days=interval)
        out.append({"track": track, "direction": direction, "last": days[-1], "next": nxt,
                    "interval_days": interval, "n_obs": len(days)})
    out.sort(key=lambda d: d["next"])
    return out


GRD_MEMBERS = ("measurement/", "annotation/", "manifest.safe", "preview/quick-look.png")


def download_grd(record: SceneRecord, dest: Path, session, progress: Progress = _noop) -> Path:
    dest = Path(dest)
    safe_dir = dest / f"{record.name}.SAFE"
    done_flag = safe_dir / ".complete"
    if done_flag.exists():
        progress(1.0, "cached")
        return safe_dir
    progress(0.0, "connecting to ASF")
    z = record.product.remotezip(session=session)
    members = [i for i in z.infolist()
               if i.file_size and any(k in i.filename for k in GRD_MEMBERS) and "/rfi/" not in i.filename]
    total = sum(i.file_size for i in members)
    done, t0 = 0, time.time()
    for info in members:
        rel = info.filename.split(".SAFE/", 1)[-1]
        target = safe_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        with z.open(info) as src, open(tmp, "wb") as dst:
            while True:
                chunk = src.read(4 << 20)
                if not chunk:
                    break
                dst.write(chunk)
                done += len(chunk)
                speed = done / max(time.time() - t0, 1e-3) / 1e6
                progress(done / total, f"{done / 1e6:,.0f} / {total / 1e6:,.0f} MB  ({speed:.1f} MB/s)")
        tmp.replace(target)
    done_flag.write_text(datetime.now(timezone.utc).isoformat())
    progress(1.0, "done")
    return safe_dir


def fetch_quicklook(record: SceneRecord, session=None) -> bytes | None:
    import requests

    if not record.browse:
        return None
    try:
        r = (session or requests).get(record.browse, timeout=30)
        if r.ok and r.headers.get("content-type", "").startswith("image"):
            return r.content
    except Exception:
        return None
    return None


def _signed_url(session, url: str) -> str:
    r = session.get(url, stream=True, timeout=60)
    r.raise_for_status()
    final = r.url
    r.close()
    return final


def opera_urls(record: SceneRecord) -> dict[str, str]:
    urls = [record.url] + list(record.product.properties.get("additionalUrls", []))
    out = {}
    for u in urls:
        if u.endswith("_VV.tif"):
            out["vv"] = u
        elif u.endswith("_VH.tif"):
            out["vh"] = u
    return out


def fetch_opera_aoi(records: list[SceneRecord], bbox: tuple[float, float, float, float], dest: Path, session,
                    resolution: float = 10.0, progress: Progress = _noop) -> tuple[Path, Path]:
    import rasterio
    import hashlib
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, transform_bounds

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if not records or resolution <= 0:
        raise ValueError("records and positive pixel spacing are required")
    if any((r.track, r.platform, r.direction) != (records[0].track, records[0].platform, records[0].direction)
           or abs((r.start - records[0].start).total_seconds()) > 600 for r in records):
        raise ValueError("OPERA mosaic must contain bursts from one satellite pass")
    signature = repr((tuple(bbox), resolution, sorted(r.name for r in records)))
    digest = hashlib.sha256(signature.encode()).hexdigest()[:10]
    tag = f"{records[0].platform}_T{records[0].track:03d}_{records[0].start:%Y%m%dT%H%M}_{digest}"
    out_vv, out_vh = dest / f"OPERA_{tag}_VV.tif", dest / f"OPERA_{tag}_VH.tif"
    key = "_".join(f"{v:.4f}" for v in bbox)
    meta_file = dest / f"OPERA_{tag}.bbox"
    if out_vv.exists() and out_vh.exists() and meta_file.exists() and meta_file.read_text() == key:
        progress(1.0, "cached")
        return out_vv, out_vh

    lon_c, lat_c = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    epsg = (32600 if lat_c >= 0 else 32700) + int((lon_c + 180) // 6) + 1
    crs = CRS.from_epsg(epsg)
    w, s, e, n = transform_bounds("EPSG:4326", crs, *bbox)
    width, height = int((e - w) // resolution), int((n - s) // resolution)
    transform = from_origin(w, n, resolution, resolution)
    mos = {"vv": np.full((height, width), np.nan, np.float32), "vh": np.full((height, width), np.nan, np.float32)}
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
               GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
               GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_VERSION="2", VSI_CACHE="TRUE")
    jobs = [(rec, pol, url) for rec in records for pol, url in opera_urls(rec).items()]

    def fetch(job):
        rec, pol, url = job
        signed = _signed_url(session, url)
        tmp = np.full((height, width), np.nan, np.float32)
        with rasterio.Env(**env), rasterio.open(signed) as src:
            reproject(rasterio.band(src, 1), tmp, src_nodata=src.nodata if src.nodata is not None else np.nan,
                      dst_transform=transform, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
        return pol, tmp

    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch, j) for j in jobs]
        for k, fut in enumerate(as_completed(futures), start=1):
            pol, tmp = fut.result()
            fill = np.isnan(mos[pol]) & ~np.isnan(tmp)
            mos[pol][fill] = tmp[fill]
            progress(k / len(jobs), f"{k}/{len(jobs)} files")
    profile = dict(driver="GTiff", width=width, height=height, count=1, dtype="float32", crs=crs,
                   transform=transform, nodata=np.nan, compress="deflate", tiled=True)
    for pol, path in (("vv", out_vv), ("vh", out_vh)):
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(mos[pol], 1)
            dst.update_tags(units="linear_gamma0", source="OPERA_L2_RTC-S1", native_spacing_m="30",
                            track=str(records[0].track), direction=records[0].direction,
                            passes=";".join(r.name for r in records))
    meta_file.write_text(key)
    progress(1.0, "done")
    return out_vv, out_vh
