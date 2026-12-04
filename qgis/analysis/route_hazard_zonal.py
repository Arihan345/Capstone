"""Zonal statistics along each route: how much of the susceptibility surface (the layer shown in QGIS) each routing method crosses.
Samples the 0-100 susceptibility raster every 30 m along each of the 108 routes (routes_108 layer of the GeoPackage), then compares each method with the
real road of the same pair. Writes analysis/route_hazard_zonal.csv (per route), analysis/route_hazard_by_method.csv (per method) and adds the new fields
to routes_108 in the GeoPackage so QGIS can label or symbolise on them. Run: python3 qgis/analysis/route_hazard_zonal.py"""
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from pyproj import Transformer
from shapely.geometry import LineString
L='qgis/layers/'
r=gpd.read_file(L+'capstone_routes.gpkg',layer='routes_108')
src=rasterio.open(L+'hazard_susceptibility.tif'); a=src.read(1)
to_utm=Transformer.from_crs(4326,32643,always_xy=True); to_ll=Transformer.from_crs(32643,4326,always_xy=True)
rows=[]
for i,g in enumerate(r.geometry):
    gm=g.geoms[0] if g.geom_type=='MultiLineString' and len(g.geoms)==1 else g
    xy=np.array([to_utm.transform(x,y) for x,y in np.asarray(gm.coords)[:,:2]]) if gm.geom_type=='LineString' else None
    if xy is None:
        xy=np.vstack([np.array([to_utm.transform(x,y) for x,y in np.asarray(p.coords)[:,:2]]) for p in gm.geoms])
    ls=LineString(xy); n=max(int(ls.length//30),2)
    pts=np.array([ls.interpolate(d).coords[0] for d in np.linspace(0,ls.length,n)])
    lon,lat=to_ll.transform(pts[:,0],pts[:,1])
    lon=np.asarray(lon); lat=np.asarray(lat); T=src.transform; cc=np.floor((lon-T.c)/T.a).astype(int); rr=np.floor((lat-T.f)/T.e).astype(int)
    ok=(rr>=0)&(rr<a.shape[0])&(cc>=0)&(cc<a.shape[1]); v=a[rr[ok],cc[ok]].astype(float)
    rows.append(dict(idx=i,n=int(ok.sum()),zero_share=float((v==0).mean()),haz_mean=v.mean(),haz_p90=np.percentile(v,90),haz_max=v.max(),share_ge50=float((v>=50).mean()),share_ge70=float((v>=70).mean()),km_ge50=float((v>=50).mean()*ls.length/1000)))
z=pd.DataFrame(rows); r2=pd.concat([r.drop(columns='geometry').reset_index(drop=True),z],axis=1)
print('samples per route min/median',z.n.min(),z.n.median(),'| share of samples exactly 0 (raster nodata value):',round(z.zero_share.mean(),3))
r2.to_csv('qgis/analysis/route_hazard_zonal.csv',index=False)
# per method, relative to the real road of the same pair
key=['quad','pair']; real=r2[r2.route=='Real road'].set_index(key)
r2['d_mean_vs_real']=r2.apply(lambda q:q.haz_mean-real.loc[(q.quad,q.pair),'haz_mean'],axis=1)
r2['d_ge50_vs_real']=r2.apply(lambda q:q.share_ge50-real.loc[(q.quad,q.pair),'share_ge50'],axis=1)
order=['Real road','Shortest','Hand-set','Learned (A1)','Risk-averse','Environment-first','Access-first','Flood-averse','Bypass settlements']
m=r2.groupby('route').agg(n=('pair','count'),length_km=('length_km','mean'),haz_mean=('haz_mean','mean'),share_ge50=('share_ge50','mean'),share_ge70=('share_ge70','mean'),d_mean_vs_real=('d_mean_vs_real','mean'),d_ge50_vs_real=('d_ge50_vs_real','mean')).loc[order]
# paired sign counts vs the real road (how many of the 12 pairs have lower mean susceptibility than the real road)
m['pairs_lower_than_real']=[int((r2[r2.route==k].d_mean_vs_real<0).sum()) for k in order]
m.round(3).to_csv('qgis/analysis/route_hazard_by_method.csv'); print(m.round(3).to_string())
c=np.corrcoef(r2.haz_mean,r2.mean_landslide_p)[0,1]; print('corr(raster mean, stored mean_landslide_p) =',round(c,3))
# write back to the GeoPackage so QGIS can use the fields
r['haz_mean']=r2.haz_mean.round(1).values; r['haz_p90']=r2.haz_p90.round(1).values; r['share_ge50']=r2.share_ge50.round(3).values; r['km_ge50']=r2.km_ge50.round(2).values
r.to_file(L+'capstone_routes.gpkg',layer='routes_108',driver='GPKG'); print('gpkg updated')
