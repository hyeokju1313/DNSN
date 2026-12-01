"""CPU degree-preserving destination-permutation controls.

A destination-stub permutation preserves every node's binary in/out degree.
Invalid self/duplicate proposals are repaired by restoring permutation cycles
towards the original valid graph. Every repair is a swap, so degrees remain
exact. In block mode all permutations/swaps stay inside cell-group pairs.
This finite null construction is not claimed to sample graphs uniformly.
"""
from pathlib import Path
import json,hashlib,time,gc
import numpy as np
from common import atomic_replace

ALGORITHM='destination_permutation_cycle_and_swap_repair_v2'

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def invalid_positions(src,dst,n,original_self):
    keys=src*np.int64(n)+dst
    order=np.argsort(keys,kind='stable')
    ordered=keys[order]
    same=ordered[1:]==ordered[:-1]
    bad=(src==dst)&~original_self
    bad[order[1:][same]]=True
    bad[order[:-1][same]]=True
    return np.flatnonzero(bad)

def greedy_swap_repair(src,current,original,groups,original_self,rng,bucket_ids,bucket_ranges,block):
    """Repair a small residual exactly, checking an immutable sorted set + deltas."""
    n=len(groups);ng=int(groups.max())+1
    sorted_keys=np.sort(src*np.int64(n)+current)
    delta={};accepted=0;failed=[]
    def count(key):
        return int(np.searchsorted(sorted_keys,key,side='right')-np.searchsorted(sorted_keys,key,side='left'))+delta.get(key,0)
    bad=invalid_positions(src,current,n,original_self)
    for i in bad:
        i=int(i);a=int(src[i]);b=int(current[i]);old=a*n+b
        if count(old)==1 and (a!=b or original_self[i]):continue
        key=int(groups[a])*ng+int(groups[original[i]]) if block else 0
        start,end=bucket_ranges[key]
        success=False
        for _ in range(512):
            j=int(bucket_ids[int(rng.integers(start,end))])
            c=int(src[j]);d=int(current[j])
            if i==j or a==c or b==d or a==d or c==b:continue
            new1=a*n+d;new2=c*n+b
            if count(new1) or count(new2):continue
            old2=c*n+d
            for k,change in [(old,-1),(old2,-1),(new1,1),(new2,1)]:delta[k]=delta.get(k,0)+change
            current[i],current[j]=d,b;accepted+=1;success=True;break
        if not success:failed.append(i)
    remaining=invalid_positions(src,current,n,original_self)
    restored_buckets=[]
    if len(remaining):
        # Some tiny dense group pairs have no admissible swap. Restoring that
        # whole group-pair bucket preserves its original destination multiset.
        keys=np.unique(groups[src[remaining]]*ng+groups[original[remaining]]) if block else [0]
        for key in keys:
            start,end=bucket_ranges[int(key)];ids=bucket_ids[start:end]
            current[ids]=original[ids]
            restored_buckets.append({'group_pair':int(key),'edges':int(end-start)})
    final=invalid_positions(src,current,n,original_self)
    if len(final):raise RuntimeError('Residual repair failed; control is not saved')
    return current,{'greedy_swaps':accepted,'failed_proposal_positions':len(failed),'restored_dense_buckets':restored_buckets}

def permute_destinations(src,dst,groups,seed,block=False):
    src=np.asarray(src,dtype=np.int64);original=np.asarray(dst,dtype=np.int64)
    groups=np.asarray(groups,dtype=np.int64);n=len(groups);e=len(src)
    if len(np.unique(src*np.int64(n)+original))!=e:raise ValueError('Original graph contains duplicate pairs')
    original_self=src==original
    eligible=np.flatnonzero(~original_self)
    rng=np.random.default_rng(seed)
    permutation=np.arange(e,dtype=np.int64)
    bucket_ranges={}
    if block:
        ng=int(groups.max())+1
        key=groups[src[eligible]]*ng+groups[original[eligible]]
        order=np.argsort(key,kind='stable')
        ids=eligible[order];ordered=key[order]
        boundaries=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1,len(ids)]
        for start,end in zip(boundaries[:-1],boundaries[1:]):
            bucket=ids[start:end]
            permutation[bucket]=rng.permutation(bucket)
            bucket_ranges[int(ordered[start])]=(int(start),int(end))
        bucket_ids=ids
        del order,key,ordered
    else:
        permutation[eligible]=rng.permutation(eligible)
        bucket_ids=eligible;bucket_ranges={0:(0,len(eligible))}
    inverse=np.empty(e,dtype=np.int64);inverse[permutation]=np.arange(e,dtype=np.int64)
    current=original[permutation]
    repairs=0;rounds=[]
    for iteration in range(8):
        bad=invalid_positions(src,current,n,original_self)
        rounds.append(int(len(bad)))
        print(f'control block={block} seed={seed} repair_round={iteration} invalid_edges={len(bad)}',flush=True)
        if not len(bad):break
        changed=0
        # The invalid set is normally a small fraction of E. Restoring one
        # position makes permanent progress and cannot corrupt the permutation.
        for i in bad:
            i=int(i)
            if permutation[i]==i:continue
            j=int(inverse[i]);old=int(permutation[i])
            permutation[i]=i;permutation[j]=old
            inverse[i]=i;inverse[old]=j
            changed+=1
        if not changed:raise RuntimeError('Invalid graph with no repairable permutation positions')
        repairs+=changed;current=original[permutation]
    else:
        current,swap_report=greedy_swap_repair(src,current,original,groups,original_self,rng,bucket_ids,bucket_ranges,block)
    # Outdegree is unchanged by construction because src is never modified.
    assert np.array_equal(np.bincount(original,minlength=n),np.bincount(current,minlength=n))
    assert np.array_equal(src[original_self],current[original_self])
    if block:
        ng=int(groups.max())+1
        before=np.bincount(groups[src]*ng+groups[original],minlength=ng*ng)
        after=np.bincount(groups[src]*ng+groups[current],minlength=ng*ng)
        assert np.array_equal(before,after)
    old_keys=np.sort(src*np.int64(n)+original)
    new_keys=np.sort(src*np.int64(n)+current)
    pos=np.searchsorted(old_keys,new_keys)
    valid=pos<e
    overlap=int(np.sum(old_keys[pos[valid]]==new_keys[valid]))
    report={'algorithm':ALGORITHM,'seed':int(seed),'block_preserving':bool(block),
            'neurons':n,'edges':e,'repair_round_invalid_counts':rounds,
            'restored_permutation_positions':int(repairs),'changed_edge_fraction':1-overlap/max(e,1),
            'changed_destination_stub_fraction':float(np.mean(current!=original)),
            'duplicates':0,'new_self_edges':0,'degree_preservation_exact':True,
            'block_counts_preserved_exact':bool(block),
            'sampling_note':'Finite repaired stub permutation; not a uniform graph sample. Original self-loops remain fixed.'}
    if 'swap_report' in locals():report.update(swap_report)
    if report['changed_edge_fraction']<.05:report['warning']='Very low control mixing: interpret as a weak intervention.'
    return current,report

def prepare_control(graph_path,cache_dir,kind,seed=0):
    if kind not in ('degree','block'):raise ValueError(kind)
    graph_path=Path(graph_path);cache_dir=Path(cache_dir);cache_dir.mkdir(parents=True,exist_ok=True)
    meta_file=graph_path.with_suffix('.json')
    source_meta=json.loads(meta_file.read_text(encoding='utf-8')) if meta_file.exists() else {}
    source_hash=source_meta.get('graph_sha256') or sha256(graph_path)
    # v1 degree seed0 converged before the new residual-swap phase, so its
    # validated graph remains an exact compatible cached topology.
    if kind=='degree':
        legacy_algorithm='destination_permutation_cycle_repair_v1'
        legacy_ident=hashlib.sha256(f'{source_hash}|{legacy_algorithm}|{kind}|{seed}'.encode()).hexdigest()[:14]
        legacy=cache_dir/f'{kind}-seed{seed}-{legacy_ident}.npz'
        if legacy.exists() and legacy.with_suffix('.json').exists():
            report=json.loads(legacy.with_suffix('.json').read_text(encoding='utf-8'))
            if report.get('source_graph_sha256')==source_hash and report.get('algorithm')==legacy_algorithm and report.get('duplicates')==0 and report.get('degree_preservation_exact'):
                if sha256(legacy)!=report.get('graph_sha256'):raise ValueError('Legacy control checksum mismatch')
                return legacy,report
    ident=hashlib.sha256(f'{source_hash}|{ALGORITHM}|{kind}|{seed}'.encode()).hexdigest()[:14]
    out=cache_dir/f'{kind}-seed{seed}-{ident}.npz'
    if out.exists() and out.with_suffix('.json').exists():
        report=json.loads(out.with_suffix('.json').read_text(encoding='utf-8'))
        if report.get('source_graph_sha256')!=source_hash or report.get('algorithm')!=ALGORITHM:raise ValueError('Control cache identity mismatch')
        if sha256(out)!=report.get('graph_sha256'):raise ValueError('Control cache checksum mismatch')
        return out,report
    started=time.perf_counter()
    with np.load(graph_path,allow_pickle=False) as z:
        src=z['src'] if 'src' in z else z['col']
        if 'dst' in z:dst=z['dst']
        else:dst=np.repeat(np.arange(len(z['rowptr'])-1),np.diff(z['rowptr']))
        counts=z['counts'] if 'counts' in z else np.ones(len(src),dtype=np.int64)
        groups=z['group_ids'] if 'group_ids' in z else z['groups']
        inputs=z['input_ids'] if 'input_ids' in z else z['inputs']
        signs=z['presynaptic_sign'] if 'presynaptic_sign' in z else np.ones(len(groups),dtype=np.float32)
    n=len(groups)
    new_dst,report=permute_destinations(src,dst,groups,seed+44117,block=kind=='block')
    order=np.lexsort((src,new_dst))
    src=src[order];new_dst=new_dst[order];counts=counts[order]
    totals=np.bincount(new_dst,weights=counts,minlength=n)
    values=(counts/np.maximum(totals[new_dst],1)*signs[src]).astype(np.float32)
    rowptr=np.r_[0,np.cumsum(np.bincount(new_dst,minlength=n))].astype(np.int64)
    tp=np.lexsort((new_dst,src))
    trowptr=np.r_[0,np.cumsum(np.bincount(src,minlength=n))].astype(np.int64)
    tmp=out.with_name(out.stem+'.partial.npz')
    np.savez_compressed(tmp,rowptr=rowptr,col=src,values=values,trowptr=trowptr,
                        tcol=new_dst[tp],tvalues=values[tp],group_ids=groups,input_ids=inputs)
    atomic_replace(tmp,out)
    report.update(source_graph_sha256=source_hash,graph_sha256=sha256(out),kind=kind,
                  N=n,E=len(src),group_count=int(groups.max())+1,
                  elapsed_seconds=time.perf_counter()-started,
                  weighted_count_policy='Original per-edge synapse count remains attached to its source stub. Incoming sums are renormalized after rewiring.',
                  sign_policy='Presynaptic sign remains attached to the same neuron.',
                  P_train_topology_policy='Same neuronal groups, fixed inputs, shared pre/post gains and dynamics; no new trainable pair-specific values.')
    out.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Control saved {out}: changed {report["changed_edge_fraction"]:.3%}',flush=True)
    return out,report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--graph',required=True);p.add_argument('--cache',default='data/controls');p.add_argument('--kind',choices=['degree','block'],required=True);p.add_argument('--seed',type=int,default=0)
    a=p.parse_args();prepare_control(a.graph,a.cache,a.kind,a.seed)
