"""Prepare every annotated FlyWire v783 neuron and every recorded positive edge.

CPU-only. This is a whole-brain connectome preparation, not the old MB subset.
Root IDs are parsed as int64 without floating point conversion. Duplicate
pre/post records across neuropils are aggregated before normalization.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        while block:=f.read(4*1024*1024): h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)


def prepare(raw_dir,output_dir):
    started=time.perf_counter()
    raw=Path(raw_dir).resolve(); out=Path(output_dir).resolve()
    out.mkdir(parents=True,exist_ok=True)
    ann=raw/"annotations_v783_v2.1.0.tsv"
    feather=raw/"proofread_connections_783.feather"
    manifest_path = Path(__file__).resolve().parent / "configs" / "flywire_inputs.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    source_checks=[]
    for path in (ann,feather):
        actual=sha256(path)
        expected=next((f["sha256"] for f in manifest["files"] if f["name"]==path.name),None)
        if expected is None or actual!=expected:
            raise ValueError(f"Raw source hash mismatch or missing provenance: {path}")
        source_checks.append({"path":str(path),"bytes":path.stat().st_size,"sha256":actual})
    if manifest.get("materialization")!=783:
        raise ValueError("Expected FlyWire materialization 783")
    a=pd.read_csv(ann,sep="\t",dtype=str).fillna("")
    if a.root_id.duplicated().any(): raise ValueError("Duplicate annotation root IDs")
    roots=a.root_id.to_numpy(dtype=np.int64)
    n=len(roots)
    sort_order=np.argsort(roots)
    sorted_roots=roots[sort_order]
    group_text=a.cell_class.where(a.cell_class.ne(""),a.super_class)
    group_text=group_text.where(group_text.ne(""),"UNKNOWN")
    group_names=np.asarray(sorted(group_text.unique()),dtype=str)
    group_ids=np.searchsorted(group_names,group_text.to_numpy()).astype(np.int64)
    input_ids=np.flatnonzero(a.super_class.isin(["sensory","visual_projection","ascending"])).astype(np.int64)
    if not len(input_ids): raise ValueError("No input neurons from explicit superclass rule")
    # A fixed receptor-context simplification, not measured biological synaptic signs.
    nt=a.top_nt.str.lower().str.strip()
    sign=np.ones(n,dtype=np.float32)
    sign[nt.isin(["gaba","glutamate"]).to_numpy()]=-1
    direct=nt.isin(["acetylcholine","gaba","glutamate"]).to_numpy()
    unknown_or_modulatory=~direct

    dataset=ds.dataset(str(feather),format="ipc")
    names=dataset.schema.names
    required=["pre_pt_root_id","post_pt_root_id","syn_count"]
    if not all(x in names for x in required):raise ValueError(f"Unexpected schema: {names}")
    keys,weights=[],[]
    raw_rows=0; contact_sum=0; unmapped=0; nonpositive=0
    missing_examples=[]
    for k,batch in enumerate(dataset.scanner(columns=required,batch_size=500_000).to_batches()):
        pre=batch.column(0).to_numpy(zero_copy_only=False)
        post=batch.column(1).to_numpy(zero_copy_only=False)
        count=batch.column(2).to_numpy(zero_copy_only=False)
        if any(batch.column(j).null_count for j in range(3)):
            raise ValueError("Null root ID or synapse count in raw connection table")
        p=np.searchsorted(sorted_roots,pre); q=np.searchsorted(sorted_roots,post)
        valid=(p<n)&(q<n)
        valid &= sorted_roots[np.minimum(p,n-1)]==pre
        valid &= sorted_roots[np.minimum(q,n-1)]==post
        unmapped+=int((~valid).sum())
        if not np.all(valid):
            bad=np.flatnonzero(~valid)[:max(0,10-len(missing_examples))]
            missing_examples += [[int(pre[i]),int(post[i])] for i in bad]
        nonpositive+=int(np.sum(count<=0))
        raw_rows+=len(pre);contact_sum+=int(count.sum(dtype=np.int64))
        if np.all(valid) and np.all(count>0):
            src=sort_order[p];dst=sort_order[q]
            keys.append(dst*np.int64(n)+src)
            weights.append(np.array(count,dtype=np.int64,copy=True))
        else:
            # Never silently drop data in the whole-brain preparation.
            write_json(out/"preparation-failure.json",{"unmapped_rows":unmapped,"unmapped_examples":missing_examples,"nonpositive_count_rows":nonpositive})
            raise ValueError("Unmapped endpoints or nonpositive counts; see preparation-failure.json")
        if k%8==0:print(f"Scanned {raw_rows:,} connection rows",flush=True)
    del batch,pre,post,count,p,q,valid,src,dst
    packed=np.concatenate(keys);counts=np.concatenate(weights)
    del keys,weights,dataset;gc.collect()
    print(f"Aggregating {len(packed):,} neuropil rows",flush=True)
    order=np.argsort(packed,kind="quicksort")
    packed=packed[order];counts=counts[order]
    del order;gc.collect()
    starts=np.r_[0,np.flatnonzero(packed[1:]!=packed[:-1])+1]
    unique=packed[starts]
    counts=np.add.reduceat(counts,starts).astype(np.int64,copy=False)
    del packed,starts;gc.collect()
    src=(unique % n).astype(np.int64)
    dst=(unique // n).astype(np.int64)
    del unique;gc.collect()
    if int(counts.sum(dtype=np.int64))!=contact_sum:
        raise ValueError("Aggregation changed total synaptic contacts")
    if np.any(counts<1):raise ValueError("Unexpected nonpositive aggregated counts")
    e=len(src)
    indegree=np.bincount(dst,minlength=n)
    outdegree=np.bincount(src,minlength=n)
    incoming_contacts=np.bincount(dst,weights=counts,minlength=n)
    rowptr=np.r_[0,np.cumsum(indegree)].astype(np.int64)
    values=(counts.astype(np.float64)/incoming_contacts[dst]*sign[src]).astype(np.float32)
    print(f"Building transpose for N={n:,}, E={e:,}",flush=True)
    tperm=np.argsort(src,kind="stable").astype(np.int64,copy=False)
    trowptr=np.r_[0,np.cumsum(outdegree)].astype(np.int64)
    tcol=dst[tperm]
    tvalues=values[tperm]
    assert rowptr[-1]==trowptr[-1]==e
    assert np.all(dst[1:]>=dst[:-1])
    assert np.array_equal(src[tperm],np.repeat(np.arange(n,dtype=np.int64),outdegree))
    abs_row_sum=np.bincount(dst,weights=np.abs(values),minlength=n)
    if not np.allclose(abs_row_sum[indegree>0],1.0,atol=2e-6):
        raise ValueError("Incoming absolute row normalization failed")

    arrays={"root_ids":roots,"src":src,"dst":dst,"counts":counts,
            "rowptr":rowptr,"col":src,"values":values,
            "trowptr":trowptr,"tcol":tcol,"tperm":tperm,"tvalues":tvalues,
            "group_ids":group_ids,"group_names":group_names,"input_ids":input_ids,
            "presynaptic_sign":sign,"incoming_contacts":incoming_contacts.astype(np.int64),
            "indegree":indegree.astype(np.int64),"outdegree":outdegree.astype(np.int64)}
    graph_path=out/"graph.npz"
    np.savez_compressed(graph_path,**arrays)
    nodes=a.copy()
    nodes.insert(0,"node_index",np.arange(n,dtype=np.int64))
    nodes["resource_group"]=group_text
    nodes["resource_group_id"]=group_ids
    nodes["resource_input"]=np.isin(np.arange(n),input_ids)
    nodes["resource_presynaptic_sign"]=sign
    nodes.to_csv(out/"nodes.csv",index=False,encoding="utf-8")
    fallback_edges=unknown_or_modulatory[src]
    meta={"kind":"flywire_v783_whole_brain","annotation_release":"v2.1.0",
          "N":n,"E":e,"raw_neuropil_rows":raw_rows,"synaptic_contacts":contact_sum,
          "aggregation":"sum syn_count for identical directed pre/post across neuropils",
          "edge_threshold":1,"all_annotation_neurons_preserved":True,
          "unmapped_endpoint_rows":unmapped,"unmapped_endpoint_examples":missing_examples,
          "nonpositive_count_rows":nonpositive,"self_edges":int(np.sum(src==dst)),
          "zero_indegree_neurons":int(np.sum(indegree==0)),"zero_outdegree_neurons":int(np.sum(outdegree==0)),
          "isolated_neurons":int(np.sum((indegree+outdegree)==0)),
          "superclasses":{str(k):int(v) for k,v in a.super_class.value_counts().items()},
          "groups":{str(k):int(v) for k,v in group_text.value_counts().items()},
          "group_rule":"cell_class, fallback super_class, fallback UNKNOWN",
          "group_count":len(group_names),"input_neurons":len(input_ids),
          "input_rule":"super_class in sensory, visual_projection, ascending; preserves annotation order",
          "readout_rule":"one mean per resource_group; resource group IDs are graph group_ids",
          "nt_counts":{str(k):int(v) for k,v in nt.value_counts(dropna=False).items()},
          "nt_missing_neurons":int(nt.eq("").sum()),
          "sign_policy":{"acetylcholine":1,"gaba":-1,"glutamate":-1,"other_or_missing":1,
                         "source":"top_nt annotation prediction",
                         "caveat":"Glutamate receptor context is not reconstructed; monoamines and missing predictions use explicit +1 engineering fallback, not measured fast excitation."},
          "fallback_sign_neurons":int(unknown_or_modulatory.sum()),
          "fallback_sign_edges":int(fallback_edges.sum()),
          "fallback_sign_synaptic_contacts":int(counts[fallback_edges].sum(dtype=np.int64)),
          "normalization":"A[dst,src] = sign[src]*syn_count[dst,src] / sum incoming syn_count for dst",
          "array_schema":{name:{"dtype":str(value.dtype),"shape":list(value.shape),"bytes":int(value.nbytes)} for name,value in arrays.items()},
          "source_files":source_checks,"raw_manifest":manifest,
          "graph_sha256":sha256(graph_path),"preparation_seconds":time.perf_counter()-started,
          "cpu_only":True,"no_gpu_process_created":True}
    write_json(out/"graph.json",meta)
    print(json.dumps({k:meta[k] for k in ["N","E","raw_neuropil_rows","synaptic_contacts","group_count","input_neurons","isolated_neurons","preparation_seconds"]}),flush=True)
    print(f"Graph output: {graph_path}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw",default="inputs/flywire")
    parser.add_argument("--out",default="data/graph")
    args=parser.parse_args()
    prepare(args.raw,args.out)
