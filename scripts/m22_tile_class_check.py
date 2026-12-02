"""M22 feasibility check (exploratory, < 1 min, no training): does the base network itself over-produce the
pedestrian-type class ("minor", class 3), or only the whole-town sampler?

Plain ancestral sampling of TNg_s0 in tile mode (512 m, TerrainPolicy mode "none", no SMC, no potentials, no junction
reuse), sample seed 0, on the 4 densest kept 512 m windows (GLO-30 4 m tiles from real.pkl) of 6 train-H towns
(UC_1376, UC_3370, DUC_18136, UC_4729, DUC_14050, UC_9013; chosen as a spread of regions before running). Reports
street-length shares by class, generated and real on the same windows. Train-H only.

    python scripts/m22_tile_class_check.py   -> outputs/m22/tile_class_check.json
"""
import sys, pickle, numpy as np, time
sys.path[:0]=['src','scripts']
import torch; torch.set_num_threads(2)
from urbanmorph.experiments.backbones import load_backbone
from urbanmorph.graphs.terrain_generate import TerrainPolicy
from urbanmorph.graphs.generate import sample_graphs
from urbanmorph.terrain.road_feasibility import Thresholds
m, names, norm, cfg = load_backbone('TNg_s0','cpu')
tiles=[]; real_cls=np.zeros(4)
for sid in ['UC_1376','UC_3370','DUC_18136','UC_4729','DUC_14050','UC_9013']:
    r=pickle.loads(open(f'data/processed/m20/towns/{sid}/real.pkl','rb').read())
    ws=[w for w in r['windows'] if w['keep']]
    ws=sorted(ws,key=lambda w:-w.get('street_km',0))[:4]
    for w in ws:
        z=dict(np.load(w['tile_npz'])); tiles.append(z)
        g=w['graph']; L=np.hypot(*(g.nodes[g.edges[:,0]]-g.nodes[g.edges[:,1]]).T); real_cls+=np.bincount(g.classes(),weights=L,minlength=4)
t=time.time()
pol=TerrainPolicy(tiles,names,norm,mode='none',th=Thresholds.load('configs/m12_feasibility.json'))
gs=sample_graphs(m,len(tiles),device='cpu',seed=0,temperature=1.0,terrain=pol)
s=np.zeros(4); km=[]
for g in gs:
    L=np.hypot(*(g.nodes[g.edges[:,0]]-g.nodes[g.edges[:,1]]).T); s+=np.bincount(g.classes(),weights=L,minlength=4); km.append(L.sum()/1000)
print('tiles',len(tiles),'sec',round(time.time()-t))
print('plain tile-mode TNg_s0 class length shares', np.round(s/s.sum(),3), 'median km/tile', np.median(km))
print('real same windows', np.round(real_cls/real_cls.sum(),3), 'km/tile', real_cls.sum()/1000/len(tiles))
import json, platform
json.dump({'gen_class_share':(s/s.sum()).round(4).tolist(),'real_class_share':(real_cls/real_cls.sum()).round(4).tolist(),'classes':['major','mid','local','minor'],'gen_median_km_per_tile':float(np.median(km)),'real_km_per_tile':float(real_cls.sum()/1000/len(tiles)),'tiles':len(tiles),'machine':platform.node()},open('outputs/m22/tile_class_check.json','w'),indent=1)
