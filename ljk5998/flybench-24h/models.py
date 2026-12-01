"""Six model conditions with a common observation adapter and prediction head.

Whole-brain structural conditions retain every neuron and fixed connection.
The matched GRU matches trainable parameter count, not fixed prior information,
number of state coordinates, FLOPs, or graph storage.
"""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from neurocore import WholeBrain
from readout_modes import CenteredSignedPool

MODEL_NAMES=('wholebrain','degree','block','budget_gru','gru','tcn')


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def common_head(groups, outputs):
    return nn.Sequential(nn.Linear(groups,64),nn.SiLU(),nn.Linear(64,outputs))


class BrainPredictor(nn.Module):
    def __init__(self,graph,input_features,outputs,checkpoint_tokens=0,microsteps=4,readout_seed=809):
        super().__init__()
        self.input_adapter=nn.Linear(input_features,32)
        self.core=WholeBrain(graph,mode='rate',features=32,outputs=outputs,
                             microsteps=microsteps,checkpoint_tokens=checkpoint_tokens)
        self.core.adapter=nn.Identity()
        # Preserve the 55-dimensional interface and parameter budget. Read the
        # differences between neurons instead of washing every input channel
        # into a small common positive mean. This is a fixed engineering readout.
        self.core.differential_pool=CenteredSignedPool(graph['groups'],self.core.ngroups,seed=readout_seed)

    def forward(self,x):
        return self.core(self.input_adapter(x))


class GRUPredictor(nn.Module):
    def __init__(self,input_features,outputs,groups=55,hidden=128):
        super().__init__()
        self.input_adapter=nn.Linear(input_features,32)
        self.recurrent=nn.GRU(32,hidden,batch_first=True)
        self.to_groups=nn.Linear(hidden,groups)
        self.head=common_head(groups,outputs)
        self.hidden=hidden

    def forward(self,x):
        _,hidden=self.recurrent(self.input_adapter(x))
        return self.head(self.to_groups(hidden[-1]))


class CausalConv(nn.Module):
    def __init__(self,input_channels,output_channels,dilation):
        super().__init__()
        self.pad=2*dilation
        self.conv=nn.Conv1d(input_channels,output_channels,3,dilation=dilation)

    def forward(self,x):
        return self.conv(torch.nn.functional.pad(x,(self.pad,0)))


class TCNBlock(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.net=nn.Sequential(CausalConv(width,width,dilation),nn.SiLU(),
                               CausalConv(width,width,dilation),nn.SiLU())

    def forward(self,x):
        return x+self.net(x)


class TCNPredictor(nn.Module):
    def __init__(self,input_features,outputs,groups=55,width=32,max_length=56):
        super().__init__()
        self.input_adapter=nn.Linear(input_features,32)
        self.input_channels=nn.Conv1d(32,width,1)
        dilations=[]
        receptive=1
        while receptive<max_length:
            dilation=2**len(dilations)
            dilations.append(dilation);receptive+=4*dilation
        self.blocks=nn.Sequential(*(TCNBlock(width,d) for d in dilations))
        self.to_groups=nn.Linear(width,groups)
        self.head=common_head(groups,outputs)
        self.dilations=dilations;self.receptive_field=receptive

    def forward(self,x):
        hidden=self.blocks(self.input_channels(self.input_adapter(x).transpose(1,2)))
        return self.head(self.to_groups(hidden[:,:,-1]))


def graph_header(graph_path):
    path=Path(graph_path)
    metadata_path=path.with_suffix('.json')
    metadata=json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else {}
    if metadata.get('N') and metadata.get('E'):
        ngroups=metadata.get('group_count') or (len(metadata['groups']) if isinstance(metadata.get('groups'),dict) else None)
        if ngroups:
            return metadata,int(ngroups),int(metadata['N']),int(metadata['E'])
    with np.load(path,allow_pickle=False) as z:
        groups=z['group_ids'] if 'group_ids' in z else z['groups']
        ngroups=int(groups.max())+1
        n=len(groups)
        edges=len(z['col'])
    return metadata,ngroups,n,edges


def load_graph(graph_path):
    with np.load(graph_path,allow_pickle=False) as z:
        graph={k:z[k] for k in ('rowptr','col','values','trowptr','tcol','tvalues')}
        graph['groups']=z['group_ids'] if 'group_ids' in z else z['groups']
        graph['inputs']=z['input_ids'] if 'input_ids' in z else z['inputs']
    return graph


def matched_gru_hidden(input_features,outputs,groups,target):
    # Shared adapter+head plus standard GRU weights/biases and hidden->groups.
    def count(h):
        adapter=(input_features+1)*32
        head=(groups+1)*64+(64+1)*outputs
        recurrent=3*h*(32+h+2)
        projection=(h+1)*groups
        return adapter+head+recurrent+projection
    return min(range(1,1025),key=lambda h:abs(count(h)-target))


def build_model(name,input_features,outputs,graph_path,seed=0,checkpoint_tokens=0,
                cache_dir=None,microsteps=4,max_length=56):
    if name not in MODEL_NAMES:raise ValueError(f'Unknown model {name}')
    graph_meta,groups,n,edges=graph_header(graph_path)
    # Five group-shared values: pre/post gain, membrane/synaptic tau, bias.
    brain_target=(input_features+1)*32 + 5*groups + (groups+1)*64 + (64+1)*outputs
    meta={'model':name,'seed':seed,'input_features':input_features,'embedding':32,
          'outputs':outputs,'head':f'{groups}->64->{outputs}',
          'brain_parameter_target':brain_target,'graph_neurons':n,'graph_edges':edges,
          'graph_sha256':graph_meta.get('graph_sha256'),
          'microsteps':microsteps if name in ('wholebrain','degree','block') else 1,
          'same_trainable_budget_is_not_same_state_compute_or_fixed_prior':True}
    torch.manual_seed(seed)
    if name in ('wholebrain','degree','block'):
        path=Path(graph_path)
        if name!='wholebrain':
            from controls import prepare_control
            if cache_dir is None:cache_dir=path.parent/'controls'
            path,control_meta=prepare_control(path,cache_dir,name,seed=seed)
            meta['control']=control_meta
        graph=load_graph(path)
        model=BrainPredictor(graph,input_features,outputs,checkpoint_tokens,microsteps,readout_seed=seed+809)
        meta.update(checkpoint_tokens=checkpoint_tokens,graph_path=str(path),core='shared_softplus_rate',
                    readout_revision='centered_signed_pool_v2',fixed_readout=model.core.differential_pool.metadata())
    elif name in ('budget_gru','gru'):
        hidden=matched_gru_hidden(input_features,outputs,groups,brain_target) if name=='budget_gru' else 128
        model=GRUPredictor(input_features,outputs,groups,hidden)
        meta.update(hidden=hidden,core='GRU',layers=1)
    else:
        model=TCNPredictor(input_features,outputs,groups,32,max_length)
        meta.update(width=32,core='causal_TCN',dilations=model.dilations,receptive_field=model.receptive_field)
    # Same output-head initial values across architectures at a given seed.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+809)
        head=common_head(groups,outputs)
    if isinstance(model,BrainPredictor):model.core.readout=head
    else:model.head=head
    meta['common_head_initialization_seed']=seed+809
    meta['trainable_parameters']=parameter_count(model)
    meta['parameter_budget_difference']=meta['trainable_parameters']-brain_target
    meta['parameter_budget_relative_difference']=meta['parameter_budget_difference']/brain_target
    if name=='budget_gru':
        meta['budget_within_five_percent']=abs(meta['parameter_budget_relative_difference'])<=.05
        meta['very_small_hidden_warning']='Parameter matching may yield hidden=1 because the common head dominates P_train.'
    return model,meta
