# Run inside QGIS: Plugins > Python Console, then paste:
#   exec(open('/Users/arihan/dev/Capstone/qgis/load_in_qgis.py').read())
# Loads the capstone layers with styling, zooms to the data. Prints whether each layer is valid.
import os
from qgis.core import (QgsProject, QgsVectorLayer, QgsRasterLayer, QgsSymbol, QgsRendererCategory, QgsCategorizedSymbolRenderer, QgsSingleSymbolRenderer,
                       QgsColorRampShader, QgsRasterShader, QgsSingleBandPseudoColorRenderer, QgsCoordinateReferenceSystem, QgsMarkerSymbol, QgsFillSymbol, QgsLineSymbol)
from qgis.PyQt.QtGui import QColor
B = os.path.expanduser('~/dev/Capstone/qgis/layers/')
proj = QgsProject.instance(); proj.clear(); proj.setCrs(QgsCoordinateReferenceSystem('EPSG:4326')); root = proj.layerTreeRoot()
def add(lyr, visible=True):
    print(('OK   ' if lyr.isValid() else 'FAIL '), lyr.name())
    if lyr.isValid():
        proj.addMapLayer(lyr, False); node = root.addLayer(lyr); node.setItemVisibilityChecked(visible)
    return lyr
def ramp(lyr, items, lo, hi, opacity):
    f = QgsColorRampShader(lo, hi); f.setColorRampType(QgsColorRampShader.Interpolated)
    f.setColorRampItemList([QgsColorRampShader.ColorRampItem(v, QColor(*c), l) for v, c, l in items]); s = QgsRasterShader(); s.setRasterShaderFunction(f)
    r = QgsSingleBandPseudoColorRenderer(lyr.dataProvider(), 1, s); r.setClassificationMin(lo); r.setClassificationMax(hi); r.setOpacity(opacity); lyr.setRenderer(r)
gp = B + 'capstone_routes.gpkg|layername='
sc = add(QgsVectorLayer(gp + 'sentinel_scars_2021_2025', 'Sentinel scars 2021-2025', 'ogr'))
if sc.isValid(): sc.setRenderer(QgsSingleSymbolRenderer(QgsFillSymbol.createSimple({'color': '214,39,40,200', 'outline_color': 'black', 'outline_width': '0.4'})))
iv = add(QgsVectorLayer(gp + 'landslide_inventory', 'Recorded landslides', 'ogr'))
if iv.isValid(): iv.setRenderer(QgsSingleSymbolRenderer(QgsMarkerSymbol.createSimple({'color': '30,30,30', 'size': '1.6', 'outline_color': 'white'})))
ex = add(QgsVectorLayer(gp + 'existing_road', 'Existing road (OSRM)', 'ogr'))
if ex.isValid(): ex.setRenderer(QgsSingleSymbolRenderer(QgsLineSymbol.createSimple({'color': 'black', 'width': '1.2'})))
rt = add(QgsVectorLayer(gp + 'routes_108', 'Routes (108, by method)', 'ogr'))
COL = {'Real road': '#111111', 'Shortest': '#e8590c', 'Hand-set': '#868e96', 'Learned (A1)': '#1c7ed6', 'Risk-averse': '#c92a2a', 'Environment-first': '#2f9e44', 'Access-first': '#f08c00', 'Flood-averse': '#0c8599', 'Bypass settlements': '#7048e8'}
if rt.isValid():
    cats = []
    for k, c in COL.items():
        s = QgsSymbol.defaultSymbol(rt.geometryType()); s.setColor(QColor(c)); s.setWidth(0.7); cats.append(QgsRendererCategory(k, s, k))
    rt.setRenderer(QgsCategorizedSymbolRenderer('route', cats))
hz = add(QgsRasterLayer(B + 'hazard_susceptibility.tif', 'Landslide susceptibility (0-100)'))
if hz.isValid(): ramp(hz, [(0, (255, 255, 255, 0), 'no data'), (5, (255, 255, 178, 255), 'low'), (30, (254, 204, 92, 255), ''), (60, (253, 141, 60, 255), ''), (100, (189, 0, 38, 255), 'high')], 0, 100, 0.6)
sl = add(QgsRasterLayer(B + 'slope_deg.tif', 'Slope (degrees)'), False)
if sl.isValid(): ramp(sl, [(0, (255, 255, 204, 255), '0'), (10, (254, 217, 118, 255), '10'), (20, (253, 141, 60, 255), '20'), (30, (227, 26, 28, 255), '30'), (45, (128, 0, 38, 255), '45')], 0, 45, 0.6)
add(QgsRasterLayer(B + 'hillshade.tif', 'Hillshade'))
dm = add(QgsRasterLayer(B + 'dem_m.tif', 'Elevation (m)'), False)
if dm.isValid(): ramp(dm, [(300, (43, 140, 74, 255), '300'), (1500, (217, 211, 140, 255), '1500'), (3000, (164, 124, 82, 255), '3000'), (5500, (255, 255, 255, 255), '5500')], 300, 5500, 1.0)
c = iface.mapCanvas(); c.setDestinationCrs(QgsCoordinateReferenceSystem('EPSG:4326')); c.setExtent(rt.extent()); c.refresh()
print('Done. If a layer says FAIL, tell Claude which one.')
