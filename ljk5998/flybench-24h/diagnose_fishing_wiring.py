"""Read-only audit of the fishing topology pair. Run with Python from the benchmark directory."""
import argparse
import csv
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from common import read_json, sha256, source_hashes, write_json
from dataio import get_features, load_bundle
from metrics import aggregate_vessels
from train_case import _build, restore_parameters


ROOT = Path('runs/reproduction')
OUT = ROOT / 'diagnostics' / 'fishing-wiring'
MODELS = ('connectome', 'rewired')


def case(fold, name, seed):
    return ROOT / 'fishing' / f'cv{fold}' / name / f'seed{seed}'


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def save_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def load_predictions(directory):
    with np.load(directory / 'predictions.npz', allow_pickle=False) as z:
        assert str(z['identity_hash']) == read_json(directory / 'fit_complete.json')['identity_hash']
        return z['idx'], z['pred']


def score_summary(a, b):
    delta = np.abs(a - b)
    winner = a.argmax(1)
    margin = np.sort(a, axis=1)[:, -1] - np.sort(a, axis=1)[:, -2]
    return dict(n=len(a), different_winners=int(np.sum(winner != b.argmax(1))),
                mean_a=a.mean(0), mean_b=b.mean(0), class_mae=delta.mean(0),
                class_max=delta.max(0), mean_abs=float(delta.mean()),
                max_abs=float(delta.max()), median_margin=float(np.median(margin)),
                min_margin=float(margin.min()),
                guaranteed_same=int(np.sum(margin > 2 * delta.max(1))),
                different_probability_vectors=int(np.sum(delta.max(1) > 0)),
                argmax_counts=np.bincount(winner, minlength=4))


def predictions(bundle):
    daily, vessels = [[], []], [[], []]
    folds = []
    for fold in range(5):
        for seed in range(3):
            (idx, a), (idx_b, b) = [load_predictions(case(fold, m, seed)) for m in MODELS]
            assert np.array_equal(idx, idx_b) and np.all(bundle['fold'][idx] == fold)
            scores = []
            for i, pred in enumerate((a,b)):
                agg = aggregate_vessels(pred, bundle['group'][idx])
                daily[i].append(pred)
                vessels[i].append(agg['probability'])
                scores.append(agg['probability'])
            folds.append(dict(fold=fold, seed=seed, day=score_summary(a,b),
                              vessel=score_summary(*scores)))
    result = dict(day=score_summary(*map(np.concatenate, daily)),
                  vessel=score_summary(*map(np.concatenate, vessels)), folds=folds)
    write_json(OUT / 'predictions.json', result)
    print('Archive: day / vessel argmax differences', result['day']['different_winners'],
          result['vessel']['different_winners'], flush=True)


def graph_check(a, b, meta, seed):
    info = {}
    buffers = ('rowptr', 'col', 'values', 'trowptr', 'tcol', 'tvalues', 'groups', 'inputs')
    for name, model, mm in zip(MODELS, (a,b), meta):
        path = Path(mm['graph_path'])
        h = sha256(path)
        expected = mm['control']['graph_sha256'] if name == 'rewired' else mm['graph_sha256']
        assert h == expected
        # Inspect the buffers the normal forward/backward operators actually receive.
        hashes = {}
        with np.load(path, allow_pickle=False) as z:
            for key in buffers:
                actual = getattr(model.core, key).cpu().numpy()
                disk_key = {'groups':'group_ids','inputs':'input_ids'}.get(key, key)
                arr = z[disk_key if disk_key in z else key].astype(actual.dtype, copy=False)
                assert np.array_equal(actual, arr), (seed, name, key)
                hashes[key] = array_hash(actual)
        info[name] = dict(path=str(path), sha256=h, buffer_hashes=hashes)
    ar, ac = a.core.rowptr.numpy(), a.core.col.numpy()
    br, bc = b.core.rowptr.numpy(), b.core.col.numpy()
    n = a.core.n
    assert np.array_equal(ar, br) and np.array_equal(np.bincount(ac,minlength=n), np.bincount(bc,minlength=n))
    assert torch.equal(a.core.inputs,b.core.inputs) and torch.equal(a.core.groups,b.core.groups)
    assert torch.equal(a.core.differential_pool.weights,b.core.differential_pool.weights)
    common = 0
    for first in range(0, n, 1024):
        last = min(n, first+1024)
        dst = np.repeat(np.arange(first,last), np.diff(ar[first:last+1]))
        span = slice(ar[first],ar[last])
        ak, bk = dst*n + ac[span], dst*n + bc[span]
        common += np.intersect1d(ak,bk).size
    replaced = 1 - common / len(ac)
    assert abs(replaced-meta[1]['control']['changed_edge_fraction']) < 1e-12
    return dict(seed=seed, n=n, edges=len(ac), shared_edges=int(common), replaced_fraction=replaced,
                inputs=len(a.core.inputs), degree_preserved=True, actual_buffers=info)


def sample_rows(bundle, fold):
    rng = np.random.default_rng(20261201 + fold)
    idx = np.flatnonzero(bundle['fold']==fold)
    rows=[]
    for cls in range(4):
        eligible=idx[bundle['y'][idx]==cls]
        groups=bundle['group'][eligible]
        for group in rng.choice(np.unique(groups),4,replace=False):
            rows.append(rng.choice(eligible[groups==group]))
    return np.asarray(rows)


def checkpoint(directory, model, metadata):
    manifest = read_json(directory/'model_manifest.json')
    fit = read_json(directory/'fit_complete.json')
    path = directory / fit['checkpoint']
    assert sha256(path)==fit['checkpoint_sha256']
    assert Path(metadata['graph_path']).resolve()==Path(manifest['graph_path']).resolve()
    assert metadata['fixed_readout']['weight_sha256']==manifest['fixed_readout']['weight_sha256']
    if 'control' in metadata:
        assert metadata['control']['graph_sha256']==manifest['control']['graph_sha256']
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['identity_hash']==fit['identity_hash']
    restore_parameters(model,state['parameters'])
    return state['parameters']


def forward(model, x):
    captured={}
    def hook(module, args, out):
        captured['rate']=args[0].detach().T.contiguous().cpu().numpy()
        captured['pool']=out.detach().cpu().numpy()
    handle=model.core.differential_pool.register_forward_hook(hook)
    try:
        logits=model(x)
    finally:
        handle.remove()
    captured.update(logits=logits.cpu().numpy(), prob=logits.softmax(-1).cpu().numpy())
    return captured


def differences(a,b,input_mask):
    result={}
    for key in ('rate','pool','logits','prob'):
        diff=b[key].astype(np.float64)-a[key]
        result[key+'_mae']=float(np.abs(diff).mean())
        result[key+'_max']=float(np.abs(diff).max())
        result[key+'_rms']=float(np.sqrt(np.mean(diff**2)))
        if key=='rate':
            for name,mask in [('input',input_mask),('other',~input_mask)]:
                result[name+'_rate_mae']=float(np.abs(diff[:,mask]).mean())
            result['rate_mean']=float(a[key].mean(dtype=np.float64))
            result['rate_rms']=float(np.sqrt(np.mean(a[key].astype(np.float64)**2)))
    return result


@torch.inference_mode()
def probes(bundle):
    cfg=read_json('configs/main.json')
    assert source_hashes()==read_json(ROOT/'protocol.json')['active_source_hashes']
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    rows,examples,graphs=[],[],[]
    modes={'trained_pair':('aa','bb'), 'swap_graph_fixed_weights':('aa','ba'),
           'disable_recurrence_fixed_weights':('aa','off')}
    for seed in range(3):
        a,ma=_build('connectome',bundle,cfg,seed)
        b,mb=_build('rewired',bundle,cfg,seed)
        g=graph_check(a,b,(ma,mb),seed)
        graphs.append(g)
        input_mask=np.zeros(a.core.n,dtype=bool)
        input_mask[a.core.inputs.numpy()]=True
        a.eval().to(dev)
        b.eval().to(dev)
        for fold in range(5):
            samples=sample_rows(bundle,fold)
            da,db=(case(fold,m,seed) for m in MODELS)
            wa=checkpoint(da,a,ma)
            wb=checkpoint(db,b,mb)
            scaler=read_json(da/'transformer.json')
            assert scaler==read_json(db/'transformer.json')
            x=torch.from_numpy(get_features(bundle,samples,scaler)).to(dev)
            runs={'aa':forward(a,x),'bb':forward(b,x)}
            replay={}
            for model,d,k in [('connectome',da,'aa'),('rewired',db,'bb')]:
                idx,pred=load_predictions(d)
                positions=np.searchsorted(idx,samples)
                assert np.array_equal(idx[positions],samples)
                replay[model]=float(np.max(np.abs(pred[positions]-runs[k]['prob'])))
                assert replay[model]<2e-5, replay
            restore_parameters(b,wa)
            runs['ba']=forward(b,x)
            with patch.object(a.core,'sparse',new=torch.zeros_like):
                runs['off']=forward(a,x)
            item=dict(seed=seed, fold=fold, n=len(samples), replay_max_error=replay,
                      max_trained_weight_diff=max((wa[k]-wb[k]).abs().max().item() for k in wa))
            for mode,(one,two) in modes.items():
                item[mode]=differences(runs[one],runs[two],input_mask)
            item['direct_only_argmax_changes']=int(np.sum(runs['aa']['prob'].argmax(1)!=runs['off']['prob'].argmax(1)))
            item['graph_swap_argmax_changes']=int(np.sum(runs['aa']['prob'].argmax(1)!=runs['ba']['prob'].argmax(1)))
            rows.append(item)
            for i,idx in enumerate(samples):
                rec={'fold':fold,'seed':seed,'row_index':int(idx),'true_class':int(bundle['y'][idx])}
                for k,out in runs.items():
                    rec.update({f'{k}_p{j}':float(p) for j,p in enumerate(out['prob'][i])})
                examples.append(rec)
            if seed==fold==0:
                one_per_class=np.arange(0,16,4)
                np.savez_compressed(OUT/'example_neurons.npz', rows=samples[one_per_class],
                    neuron_index=np.arange(a.core.n), groups=a.core.groups.cpu().numpy(), is_input=input_mask,
                    **{k:out['rate'][one_per_class] for k,out in runs.items()})
            write_json(OUT/'probe_progress.json',dict(last_seed=seed,last_fold=fold,completed=len(rows)))
            print('replayed',seed,fold,'P delta max',item['trained_pair']['prob_max'],flush=True)
        del a,b
    save_csv('paired_inputs.csv',examples)
    write_json(OUT/'probes.json',dict(device=dev, probe_seed=20261201, graphs=graphs, cases=rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['predictions','probes'])
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    bundle=load_bundle('fishing')
    if args.phase=='probes':
        probes(bundle)
    else:
        predictions(bundle)
