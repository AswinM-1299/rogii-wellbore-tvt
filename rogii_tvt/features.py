import numpy as np, pandas as pd
from .data import C
def well_features(w, a, t, pf, hm, hmA=None, spatial=None, is_train=True):
    """Row-level features for the eval section of one well (target = TVT - last known TVT)."""
    ti=a[:,C['TVT_input']]; z=a[:,C['Z']]; md=a[:,C['MD']]; gr=a[:,C['GR']]
    evi=np.flatnonzero(np.isnan(ti)); kn=np.flatnonzero(~np.isnan(ti)); last=kn[-1]; T0=ti[last]
    n=len(evi); f={}
    f['id']=[f'{w}_{i}' for i in evi]; f['well']=[w]*n
    f['last_tvt']=np.full(n,T0)
    for k in ['scale_3','scale_5','scale_8','scale_12','mean']: f['pf_'+k]=pf[k]-T0
    f['pf_disp']=pf['scale_3']-pf['mean']
    hs=np.where(np.isfinite(hm['smooth']),hm['smooth'],hm['filt']); f['hm_filt']=hm['filt']-T0; f['hm_smooth']=hs-T0; f['hm_std']=hm['std']
    f['hm_fs']=hm['filt']-hs; f['hm_pf']=hm['filt']-pf['scale_5']
    if hmA is not None:
        f['hmA_filt']=hmA['filt']-T0; f['hmA_smooth']=hmA['smooth']-T0
    if spatial is not None:
        f['sp']=spatial-T0; f['sp_pf']=spatial-pf['scale_5']
    ms=md[evi]-md[last]; f['md_since']=ms; f['frac']=ms/max(ms[-1],1); f['eval_len']=np.full(n,n); f['known_len']=np.full(n,len(kn))
    f['dz']=z[evi]-z[last]
    tail=kn[-200:]; f['pre_slope']=np.full(n,np.polyfit(md[tail],ti[tail],1)[0] if len(tail)>5 else 0)
    f['pre_uslope']=np.full(n,np.polyfit(md[tail],ti[tail]+z[tail],1)[0] if len(tail)>5 else 0)
    f['slope_extrap']=f['pre_slope']*ms
    dzdmd=np.gradient(z,md); f['dzdmd']=dzdmd[evi]
    o=np.argsort(t[:,0]); tt=t[o,0]; tg=t[o,1]
    g=pd.Series(gr).interpolate(limit_direction='both').values
    f['gr']=g[evi]; f['gr_m21']=pd.Series(g).rolling(21,center=True,min_periods=1).mean().values[evi]
    f['gr_nan']=np.isnan(gr[evi]).astype(float)
    m=np.isfinite(gr[kn]); f['gs']=np.full(n,np.std(gr[kn][m]-np.interp(ti[kn][m],tt,tg)) if m.sum()>10 else 30)
    for nm,v in [('pf',pf['scale_5']),('hm',hm['filt'])]:
        f[f'grres_{nm}']=pd.Series(g[evi]-np.interp(v,tt,tg)).rolling(51,center=True,min_periods=1).mean().values
    f['tw_span_above']=np.full(n,tt.max()-T0); f['tw_span_below']=np.full(n,T0-tt.min())
    df=pd.DataFrame(f)
    if is_train and np.isfinite(a[evi,C['TVT']]).all(): df['target']=a[evi,C['TVT']]-T0
    return df
