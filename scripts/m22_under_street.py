import sys,json,glob,csv;sys.path[:0]=['src','scripts']
import numpy as np
import m22_e1_walk as E, m20_devlook as DL; from m20_towns import load_town
from scipy.ndimage import map_coordinates
def wq(v,w,q):
    o=np.argsort(v);v=v[o];c=np.cumsum(w[o]);return float(np.interp(q*c[-1],c,v))
def meas(r):
    g=r['vehicular']['unit_native'];t=r['terrain32']
    E_=np.asarray(t['elev'],float);S=np.asarray(t['slope_pct'],float)
    def samp(A,x,y):
        return map_coordinates(A,[(t['y1']-y)/t['res']-0.5,(x-t['x0'])/t['res']-0.5],order=1,mode='nearest')
    a=g.nodes[g.edges[:,0]];b=g.nodes[g.edges[:,1]];L=np.linalg.norm(b-a,axis=1);m=L>1
    a,b,L=a[m],b[m],L[m]
    gr=np.abs(samp(E_,b[:,0],b[:,1])-samp(E_,a[:,0],a[:,1]))/L*100
    # terrain slope under street: sample at 8 m spacing
    xs=[];ws=[]
    for f in np.linspace(0.05,0.95,6):
        p=a+(b-a)*f;xs.append(samp(S,p[:,0],p[:,1]));ws.append(L/6)
    sl=np.concatenate(xs);sw=np.concatenate(ws)
    ln=np.nan_to_num(np.asarray(t['land'],float)).astype(bool)&np.nan_to_num(np.asarray(t['unit'],float)).astype(bool)
    return dict(grade_med=wq(gr,L,.5),grade_p75=wq(gr,L,.75),share_gt8=float(L[gr>8].sum()/L.sum()*100),
                terr_under=wq(sl,sw,.5),outline_med=float(np.median(S[ln])),km=float(L.sum()/1e3))
rows=[]
for f in sorted(glob.glob('data/processed/m22/walk/e1/results/*.json')):
    a=json.load(open(f))
    if a.get('outcome')!='accepted':continue
    try: rows.append(dict(set='E1',id=a['id'],iso3=a['iso3'],kind=a['kind'],built=a['built_m2'],ms=a['median_slope'],**meas(load_town(a['id'],E.P22()))))
    except BaseException as e: print('fail',a['id'],e)
for name,fn in [('M20H','train_accepted.csv'),('M20F','train_flat_accepted.csv')]:
    for a in csv.DictReader(open('data/processed/m20/walk/'+fn)):
        try: rows.append(dict(set=name,id=a['id'],iso3=a['iso3'],kind=a['kind'],built=float(a['built_m2']),ms=float(a['median_slope']),**meas(load_town(a['id'],DL.paths('train')))))
        except BaseException as e: print('fail',name,a['id'],repr(e)[:100])
import pandas as pd;d=pd.DataFrame(rows);d.to_csv(sys.argv[1],index=False)
print(d.groupby('set')[['ms','outline_med','terr_under','grade_med','grade_p75','share_gt8']].describe(percentiles=[.1,.5,.9]).T.round(1).to_string())
from scipy.stats import spearmanr
for s in d.set.unique():
    x=d[d.set==s];print(s,len(x),'spearman ms~terr_under',round(spearmanr(x.ms,x.terr_under)[0],2),'ms~grade',round(spearmanr(x.ms,x.grade_med)[0],2))
print(d[d.id.isin(['DUC_7754','DUC_18984'])].to_string())
for s in ['E1','M20H']:
    x=d[d.set==s];print(s,'grade_med bands',pd.cut(x.grade_med,[0,3,5,8,12,100]).value_counts().sort_index().to_dict())
    print(s,'terr_under bands',pd.cut(x.terr_under,[0,5,10,15,20,100]).value_counts().sort_index().to_dict())
x=d[d.set=='E1'];x=x.assign(od=x.km/(x.built/1e6))
print('E1 km/builtkm2 quintiles x grade', pd.crosstab(pd.qcut(x.km*1e6/x.built,3),pd.cut(x.grade_med,[0,4,7,100])).to_string())
print('country share top', (x.iso3.value_counts()/len(x)*100).round(1).head(5).to_dict())
