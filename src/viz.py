"""Folium map: susceptibility overlay + ranked alignments."""
import folium, numpy as np
from rasterio.warp import transform_bounds
from matplotlib import cm
from .config import CRS

def lsm_overlay(m, lsm, transform):
    h, w = lsm.shape
    b = transform_bounds(CRS, "EPSG:4326", transform.c, transform.f + transform.e * h, transform.c + transform.a * w, transform.f)
    rgba = cm.YlOrRd(np.nan_to_num(lsm)); rgba[..., 3] = 0.55
    folium.raster_layers.ImageOverlay(rgba, bounds=[[b[1], b[0]], [b[3], b[2]]], name="Landslide susceptibility").add_to(m)

def add_alignment(m, xy_utm, name, color, popup=""):
    from pyproj import Transformer
    t = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    ll = [t.transform(x, y)[::-1] for x, y in xy_utm]
    folium.PolyLine(ll, color=color, weight=4, tooltip=name, popup=popup).add_to(m)

def base_map():
    return folium.Map(location=[32.2, 76.3], zoom_start=11, tiles="OpenStreetMap")
