"""Locate the largest daily probability difference and trace it to its vessel."""
import numpy as np
import torch

from common import read_json, write_json
from dataio import get_features, load_bundle
from diagnose_fishing_wiring import OUT, MODELS, case, checkpoint, load_predictions
from metrics import aggregate_vessels
from train_case import _build, restore_parameters


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    data=load_bundle('fishing')
    cfg=read_json('configs/main.json')
    deviations=[]
    largest=-1
    flip_size=-1
    for fold in range(5):
        for seed in range(3):
            (idx,p),(idx_b,q)=[load_predictions(case(fold,m,seed)) for m in MODELS]
            assert np.array_equal(idx,idx_b)
            d=np.max(np.abs(p-q),axis=1)
            deviations.append(d)
            flipped=np.flatnonzero(p.argmax(1)!=q.argmax(1))
            if len(flipped):
                j=int(flipped[np.argmax(d[flipped])])
                if d[j]>flip_size:
                    flip_size=float(d[j])
                    mask=data['group'][idx]==data['group'][idx[j]]
                    flip=dict(fold=fold,seed=seed,row=int(idx[j]),days=int(mask.sum()),
                              truth=int(data['y'][idx[j]]),archive_day=[p[j],q[j]],
                              archive_vessel=[aggregate_vessels(t[mask],data['group'][idx[mask]])['probability'][0] for t in (p,q)])
            pos=int(d.argmax())
            if d[pos] <= largest:
                continue
            largest=float(d[pos])
            row=idx[pos]
            mask=data['group'][idx]==data['group'][row]
            vessel=[aggregate_vessels(probs[mask],data['group'][idx[mask]])['probability'][0] for probs in (p,q)]
            ex=dict(fold=fold,seed=seed,row=int(row),truth=int(data['y'][row]),days=int(mask.sum()),
                    archive_day=[p[pos],q[pos]],archive_vessel=vessel,
                    row_position=pos)
    d=np.concatenate(deviations)
    ex['largest_top1_flip_day']=flip if flip_size>=0 else None
    ex['daily_max_abs_quantiles']=dict(zip(('p50','p90','p99','p999','max'),np.quantile(d,[.5,.9,.99,.999,1.])))
    fold,seed=ex['fold'],ex['seed']
    (idx,_),_= [load_predictions(case(fold,m,seed)) for m in MODELS]
    # Replay the exact production batch for this extreme case, including row position.
    start=ex['row_position']//cfg['eval_graph_batch']*cfg['eval_graph_batch']
    offset=ex['row_position']-start
    sub=idx[start:start+cfg['eval_graph_batch']]
    assert sub[offset]==ex['row']
    da,db=[case(fold,m,seed) for m in MODELS]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    scaler=read_json(da/'transformer.json')
    x=torch.from_numpy(get_features(data,sub,scaler)).to(device)
    a,ma=_build('connectome',data,cfg,seed)
    b,mb=_build('rewired',data,cfg,seed)
    a.eval().to(device)
    b.eval()
    wa=checkpoint(da,a,ma)
    wb=checkpoint(db,b,mb)
    def run(model):
        return model(x).softmax(-1)[offset].cpu().numpy()
    aa=run(a)
    aa_repeat=run(a)
    restore_parameters(a,wb)
    ab=run(a)
    a.to('cpu')
    b.to(device)
    bb=run(b)
    restore_parameters(b,wa)
    ba=run(b)
    ex['counterfactual_probabilities']={'original_wa':aa,'rewired_wb':bb,'rewired_wa':ba,
                                       'original_wb':ab,'repeat_original_wa':aa_repeat}
    ex['max_replay_error']=float(np.max(np.abs(np.array([aa,bb])-ex['archive_day'])))
    write_json(OUT/'extreme_day.json',ex)
    print('extreme day',ex['row'],ex['max_replay_error'],flush=True)


if __name__=='__main__':
    main()
