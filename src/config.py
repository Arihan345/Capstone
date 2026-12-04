"""Project-wide constants. Everything is processed in one projected CRS on one grid."""
BBOX_WGS84 = (76.15, 32.05, 76.45, 32.35)  # minx, miny, maxx, maxy (Dharamshala)
CRS = "EPSG:32643"
RES = 30.0  # metres
from pathlib import Path
RAW, INTERIM, PROCESSED = Path("data/raw"), Path("data/interim"), Path("data/processed")
