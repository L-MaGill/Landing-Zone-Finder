"""REAL-DATA adapters (not exercised in the offline sandbox - test on your machine).

- NAIP imagery: USGS/USDA ImageServer export (4-band RGB+NIR, includes capture dates).
- Elevation: USGS 3DEP ImageServer.
- Wind: NWS api.weather.gov latest observation. Any failure -> None (safe default upstream).
Verify endpoint URLs/params against current docs before relying on them.
"""
import httpx
from datetime import datetime, timezone

NAIP = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
DEM = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
UA = {"User-Agent": "landing-zone-finder-hackathon (contact: set-your-email)"}


def export_image(url, bbox, size=600, fmt="tiff", extra=None):
    p = {"bbox": ",".join(map(str, bbox)), "bboxSR": 4326, "imageSR": 4326,
         "size": f"{size},{size}", "format": fmt, "f": "image"}
    p.update(extra or {})
    r = httpx.get(url, params=p, headers=UA, timeout=30)
    r.raise_for_status()
    return r.content


def latest_wind(lat, lon):
    """Returns dict(speed_kt, from_deg, observed_at) or None. Stale (>90 min) -> None."""
    try:
        pt = httpx.get(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}", headers=UA, timeout=10).json()
        stations = httpx.get(pt["properties"]["observationStations"], headers=UA, timeout=10).json()
        sid = stations["features"][0]["properties"]["stationIdentifier"]
        o = httpx.get(f"https://api.weather.gov/stations/{sid}/observations/latest", headers=UA, timeout=10).json()["properties"]
        ts = datetime.fromisoformat(o["timestamp"].replace("Z", "+00:00"))
        if (datetime.now(timezone.utc) - ts).total_seconds() > 5400:
            return None
        spd, d = o["windSpeed"]["value"], o["windDirection"]["value"]
        if spd is None or d is None:
            return None
        return {"speed_kt": spd / 1.852, "from_deg": d, "observed_at": o["timestamp"]}  # km/h -> kt
    except Exception:
        return None
