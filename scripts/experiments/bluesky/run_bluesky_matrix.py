"""Checkpointed Bluesky full-model and like-inclusive robustness matrices."""
from __future__ import annotations
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd

MAIN_CLASSIC = ("VTFF", "DW", "HK", "HN", "KB")

def validated_workers(n):
    if int(n) < 1: raise ValueError("workers must be positive")
    return min(int(n), 16)

def main_jobs():
    jobs=[]
    for m in MAIN_CLASSIC:
        jobs += [(m,s,"main") for s in range(20)]
    jobs += [("FJ",0,"main"),("Baumann",0,"main")]
    jobs += [("Sasahara",s,"main") for s in range(20)]
    jobs += [("Sasahara+field",s,"main") for s in range(20)]
    return jobs

def robustness_jobs():
    return [(m,s,"like") for m in ("VTFF","Sasahara") for s in range(10)]

def _load(data_dir):
    nodes=pd.read_csv(Path(data_dir)/"nodes.csv"); edges=pd.read_csv(Path(data_dir)/"edges.csv")
    ids={str(n):i for i,n in enumerate(nodes.node.astype(str))}; g=nx.Graph(); g.add_nodes_from(range(len(nodes)))
    for s,t,w in zip(edges.source.astype(str),edges.target.astype(str),edges.weight):
        if s in ids and t in ids and ids[s]!=ids[t]: g.add_edge(ids[s],ids[t],weight=float(w))
    return nodes,edges,g,nodes.x0.to_numpy(float),nodes.S.to_numpy(float),nodes.Omega.to_numpy(float)

def _worker(payload):
    model,seed,variant,core,data_dir,tmp_root,gamma=payload
    started=time.perf_counter(); core=Path(core)
    sys.path.insert(0,str(core)); sys.path.insert(0,str(core/"scripts"/"experiments")); sys.path.insert(0,str(core/"scripts"/"experiments"/"extended_baselines")); sys.path.insert(0,str(core/"scripts"/"experiments"/"bluesky"))
    import metrics as mx
    from dip_patch import dip_metrics
    nodes,edges,g,x0,S,Om=_load(data_dir)
    cfg={}; t0=np.nan; rew=np.nan
    if model in MAIN_CLASSIC:
        import run_experiment_matrix as rem
        rem.DATASET_PATHS["bluesky2024"]={"nodes":Path(data_dir)/"nodes.csv","edges":Path(data_dir)/"edges.csv"}
        rem.VTFF_PARAMS_BY_DATASET["bluesky2024"]={"gamma":gamma,"sigma_th":0.07,"lambda_tanh":5.0,"p_media":0.4,"tau_struct":10,"G_signal":[0.1,0.9]}
        rem.OUTPUT_DIR=Path(tmp_root)/variant/model
        rem.OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
        obj=rem.create_vtff_model("bluesky2024",nodes,edges,seed,"kmeans") if model=="VTFF" else rem.create_classical_model(model,nodes,edges,seed)
        for _ in range(500):
            if model=="VTFF": obj.step(gamma=gamma,p_media=0.4,G_signal=[0.1,0.9],sigma_th=0.07,lambda_tanh=5.0)
            else: obj.step()
        term=np.asarray(obj.opinions,float); graph=obj.G; cfg={"gamma":gamma} if model=="VTFF" else rem.CLASSICAL_MODEL_PARAMS[model]
    elif model=="FJ":
        from friedkin_johnsen import run_friedkin_johnsen
        res=run_friedkin_johnsen(g,x0,S,max_steps=500); term=res.opinions; graph=g
    elif model=="Baumann":
        from run_extended_baselines import _run_baumann_chunked
        term_native,_=_run_baumann_chunked(g,2*x0-1,0.05,1.0); term=term_native; graph=g; cfg={"alpha":0.05,"coupling":1.0}
    else:
        from sasahara import SasaharaModel
        obj=SasaharaModel(g,2*x0-1,epsilon=0.3,q=0.1,mode="random",mu=0.5,seed=seed)
        rng=np.random.default_rng(seed+777)
        for _ in range(500):
            obj.step()
            if model=="Sasahara+field":
                u=(obj.opinions+1)/2; exposed=rng.random(len(u))<0.4; signal=np.where(rng.random(len(u))<.5,.1,.9); d=np.abs(u-signal)
                u=np.clip(u+np.where(exposed,gamma*(signal-u)*(1-S)*np.tanh(5*(Om-d)),0),0,1); obj.opinions=2*u-1
        term=(np.clip(obj.opinions,-1,1)+1)/2; graph=obj.graph; t0=obj.t0_five_percent; rew=obj.cumulative_rewires
        cfg={"epsilon":0.3,"q":0.1,"mode":"random","field":model.endswith("+field")}
    row={"model":model,"dataset":"bluesky2024","seed":seed,"variant":variant,"config":json.dumps(cfg,sort_keys=True),"status":"ok","runtime_s":round(time.perf_counter()-started,3),"t0_rewire_5pct":t0,"cumulative_rewires":rew}
    if model=="Baumann": row.update(mx.terminal_metrics(graph,x_native=term))
    else: row.update(mx.terminal_metrics(graph,x_unit=term))
    row.update(mx.initial_metrics(g,x0)); row.update(dip_metrics(term)); return row

def _keys(path):
    if not path.exists(): return set()
    d=pd.read_csv(path); return set(zip(d.model,d.seed.astype(int),d.variant))

def run(jobs,core,main_dir,like_dir,out_csv,workers):
    done=_keys(out_csv); payload=[]
    for m,s,v in jobs:
        dd=main_dir if v=="main" else like_dir
        gamma=5.585100619195046 if v=="main" else 10.08452066842568
        if (m,s,v) not in done: payload.append((m,s,v,str(core),str(dd),str(Path(out_csv).parent/"checkpoints"/"tmp"),gamma))
    Path(out_csv).parent.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=validated_workers(workers)) as pool:
        for item in payload:
            pass
        for job,result in zip(payload,pool.map(_safe_worker,payload,chunksize=1)):
            pd.DataFrame([result]).to_csv(out_csv,mode="a",header=not Path(out_csv).exists(),index=False)
            print(result["model"],result["seed"],result["variant"],result["status"],result.get("runtime_s"),flush=True)
    return pd.read_csv(out_csv)

def _safe_worker(payload):
    try: return _worker(payload)
    except Exception as exc:
        m,s,v=payload[:3]; return {"model":m,"dataset":"bluesky2024","seed":s,"variant":v,"config":"{}","status":"error","error":repr(exc),"runtime_s":np.nan}

def aggregate(df):
    ok=df[df.status.eq("ok")].copy(); rows=[]
    cols=["gl_ratio_components","gl_ratio_meso","global_variance","local_variance_components","local_variance_meso","louvain_modularity","n_communities","n_meso_communities","centrist_mass_025_075","centrist_mass_040_060","centrist_mass_relative","sarle_bimodality","kde_n_peaks","opinion_assortativity","cross_opinion_edge_fraction","t0_rewire_5pct","cumulative_rewires","dip_statistic","dip_pvalue"]
    for (model,dataset,config),grp in ok.groupby(["model","dataset","config"]):
        row={"model":model,"dataset":dataset,"config":config,"n_seeds":len(grp)}
        for c in cols:
            if c in grp:
                row[c+"_mean"]=float(grp[c].mean()); row[c+"_sd"]=float(grp[c].std(ddof=1)) if len(grp)>1 else 0.0
        row["bimodal_rate"]=float(((grp.kde_n_peaks>=2)&(grp.sarle_bimodality>.555)).mean())
        for c in ("init_centrist_mass_040_060","init_centrist_mass_relative","init_global_variance"):
            row[c]=float(grp[c].mean())
        rows.append(row)
    return pd.DataFrame(rows)

def main():
    default_root=Path(__file__).resolve().parents[3]
    ap=argparse.ArgumentParser(); ap.add_argument("--core-root",type=Path,default=default_root); ap.add_argument("--repo-root",type=Path,default=default_root); ap.add_argument("--phase",choices=["main","robust","all"],default="all"); ap.add_argument("--workers",type=int,default=16); a=ap.parse_args()
    out=a.repo_root/"outputs"/"bluesky"; main_dir=a.repo_root/"data"/"processed"/"bluesky2024"; like_dir=a.repo_root/"data"/"processed"/"bluesky2024_like"
    if a.phase in ("main","all"):
        d=run(main_jobs(),a.core_root,main_dir,like_dir,out/"runs_bluesky.csv",a.workers); aggregate(d).to_csv(out/"bluesky_matrix.csv",index=False)
    if a.phase in ("robust","all"):
        d=run(robustness_jobs(),a.core_root,main_dir,like_dir,out/"runs_bluesky_like.csv",a.workers); aggregate(d).to_csv(out/"bluesky_like_robustness.csv",index=False)
if __name__=="__main__": main()
