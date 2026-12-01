"""Summarize the paired topology checks and render the rate / output comparison."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import torch

from common import read_json, write_json
from diagnose_fishing_wiring import OUT, case
from models import common_head


def main():
    probes=read_json(OUT/'probes.json')
    all_predictions=read_json(OUT/'predictions.json')
    extreme=read_json(OUT/'extreme_day.json')
    labels=read_json('data/fishing_metadata.json')['labels']
    cases=probes['cases']
    assert len(cases)==15 and sum(c['n'] for c in cases)==240
    # Equal-sized cases: their arithmetic mean is the pooled per-element MAE.
    summary={}
    for mode in ('trained_pair','swap_graph_fixed_weights','disable_recurrence_fixed_weights'):
        summary[mode]={}
        for key in cases[0][mode]:
            values=np.array([c[mode][key] for c in cases])
            if key.endswith('_max'):
                summary[mode][key]=float(values.max())
            elif key.endswith('_rms'):
                summary[mode][key]=float(np.sqrt(np.mean(values**2)))
            else:
                summary[mode][key]=float(values.mean())
    background=[]
    presynaptic_gains=[]
    with torch.inference_mode():
        for fold in range(5):
            for seed in range(3):
                path=case(fold,'connectome',seed)/'best.pt'
                weights=torch.load(path,map_location='cpu',weights_only=False)['parameters']
                presynaptic_gains.extend(torch.nn.functional.softplus(weights['core.pre_gain_raw']).tolist())
                head=common_head(55,4)
                head.load_state_dict({k.removeprefix('core.readout.'):v for k,v in weights.items() if k.startswith('core.readout.')})
                background.append(head(torch.zeros(1,55)).softmax(-1)[0].tolist())
    stats=dict(comparisons=summary, probe_rows_per_seed=80, paired_probe_comparisons=240,
               max_probability_replay_error=max(max(c['replay_max_error'].values()) for c in cases),
               graph_swap_argmax_changes=sum(c['graph_swap_argmax_changes'] for c in cases),
               no_recurrence_argmax_changes=sum(c['direct_only_argmax_changes'] for c in cases),
               trained_original_group_pre_gain_median=float(np.median(presynaptic_gains)),
               zero_pooled_state_probabilities=background,
               zero_pooled_state_argmax_counts=np.bincount(np.argmax(background,axis=1),minlength=4))
    write_json(OUT/'summary.json',stats)
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':10})
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    ax=axes[0]
    with np.load(OUT/'example_neurons.npz') as z:
        for key,desc,color in [('bb','각자 학습한 두 모델','#176b65'),('ba','가중치 고정 후 배선만 교체','#cc7330')]:
            delta=np.abs(z[key][0]-z['aa'][0])
            threshold=np.geomspace(1e-9,max(.01,delta.max()),200)
            ax.plot(threshold,np.searchsorted(np.sort(delta),threshold)/len(delta)*100,label=desc,color=color,lw=2.5)
        sample=int(z['rows'][0])
    ax.set(xscale='log',xlabel='마지막 시점의 뉴런별 활성 차이 (절댓값)',ylabel='누적 뉴런 비율 (%)',
           title=f'같은 선박-일 입력 · 뉴런 139,255개\ncv0 / seed 0 / 자료 행 {sample}')
    ax.set_xticks([1e-9, 1e-7, 1e-5, 1e-3, 1e-2], labels=['1e-9', '1e-7', '1e-5', '1e-3', '1e-2'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc='lower right',fontsize=9);ax.grid(alpha=.2)
    ax=axes[1]
    colors=['#176b65','#cc7330']
    pos=np.arange(4)
    for i,title in enumerate(['전뇌','재배선']):
        ax.bar(pos+(i-.5)*.35,np.array(extreme['archive_day'][i])*100,width=.34,color=colors[i],label=title)
    ax.set(xticks=pos,xticklabels=labels,ylabel='날짜별 예측 확률 (%)',
           title=f"전체에서 확률 차이가 가장 컸던 하루\ncv{extreme['fold']} / seed {extreme['seed']} / 자료 행 {extreme['row']}")
    ax.legend();ax.grid(axis='y',alpha=.2)
    fig.savefig(OUT/'comparison.png',dpi=170);plt.close(fig)
    def pr(x): return ' / '.join(f'{100*v:.4f}' for v in x)
    day,vessel=all_predictions['day'],all_predictions['vessel']
    lines=[
        '# 어선 전뇌·재배선 진단',
        '',
        '검증 범위는 5-fold × 3개 seed의 저장된 예측 전체와 각 fold에서 실제 조업형태별 4척씩 미리 뽑은 80개 선박-일이다. 뉴런 재실행은 각 입력을 3개 seed에 반복하여 총 240쌍이다. 활동량은 24개 시간 입력 처리 직후의 softplus rate이며 단위는 모델 내부 단위다.',
        '',
        '| seed | 배선 교체 비율 | 공통 방향 연결 수 | 원본 실제 파일 SHA-256 | 재배선 실제 파일 SHA-256 |',
        '|---:|---:|---:|---|---|']
    for g in probes['graphs']:
        info=g['actual_buffers']
        lines.append(f"| {g['seed']} | {100*g['replaced_fraction']:.4f}% | {g['shared_edges']:,} | {info['connectome']['sha256']} | {info['rewired']['sha256']} |")
    lines+=['','각 그래프에서 순방향·역방향 CSR과 입력·뉴런 그룹 버퍼를 복원 모델과 파일에서 원소별로 비교했다. 입력 뉴런, 차수, 판독용 투영은 같은 seed에서 일치했다. 그래프별 최대 확률 재생 오차는 probes.json에 기록했다.',
            '','| 조건 | 뉴런 활성 평균 절대차 | 입력 뉴런 | 그 외 뉴런 | 55개 판독값 평균 절대차 | logit 평균 절대차 | 클래스 확률 평균 절대차 (%p) |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for mode,name in [('trained_pair','각 모델의 최적 가중치'),('swap_graph_fixed_weights','전뇌 가중치 고정, 배선만 교체'),('disable_recurrence_fixed_weights','전뇌 가중치 고정, 재귀 연결 신호 제거')]:
        v=summary[mode]
        lines.append(f"| {name} | {v['rate_mae']:.8f} | {v['input_rate_mae']:.8f} | {v['other_rate_mae']:.8f} | {v['pool_mae']:.7f} | {v['logits_mae']:.7f} | {v['prob_mae']*100:.6f} |")
    lines+=['',f"가중치 고정 배선 교체에서 240개 중 {stats['graph_swap_argmax_changes']}개, 재귀 신호를 제거했을 때 {stats['no_recurrence_argmax_changes']}개의 날짜별 1위 클래스가 바뀌었다.",
            '','| 클래스 | 날짜별 전뇌 평균 확률 (%) | 재배선 평균 확률 (%) | 짝지은 평균 절대차 (%p) | 최대 절대차 (%p) |','|---|---:|---:|---:|---:|']
    for j,name in enumerate(labels):
        lines.append(f"| {name} | {100*day['mean_a'][j]:.5f} | {100*day['mean_b'][j]:.5f} | {100*day['class_mae'][j]:.5f} | {100*day['class_max'][j]:.5f} |")
    lines+=['',f"전체 {day['n']:,}개 날짜×seed 중 1위 클래스가 다른 경우는 {day['different_winners']}개다. {vessel['n']:,}개 선박×seed에서 정규화된 기하평균 확률 벡터는 모두 다르고 최종 1위 변화는 {vessel['different_winners']}개다. 전뇌 1·2위 확률 격차 중앙값은 {vessel['median_margin']*100:.3f}%p, 두 모델 간 선박별 단일 클래스 확률 최대 차이는 {vessel['max_abs']*100:.3f}%p다.",
            '',f"차이가 가장 큰 선박-일의 클래스 순서는 {' / '.join(labels)}이다. 값은 %로 표시했다. 해당 선박의 시험 자료는 {extreme['days']}일이다.",
            '', '| 모델 | 해당 날짜의 확률 (%) | 해당 선박 전체의 집계 확률 (%) |','|---|---|---|']
    for i,name in enumerate(['전뇌','재배선']):
        lines.append(f"| {name} | {pr(extreme['archive_day'][i])} | {pr(extreme['archive_vessel'][i])} |")
    flip=extreme['largest_top1_flip_day']
    if flip:
        lines+=['',f"날짜별 1위가 뒤집힌 사례 중 확률 차이가 가장 큰 입력은 cv{flip['fold']}, seed {flip['seed']}, 행 {flip['row']}이다. 해당 선박의 시험 자료는 {flip['days']}일이다.",
                '','| 모델 | 해당 날짜의 확률 (%) | 해당 선박 전체의 집계 확률 (%) |','|---|---|---|']
        for i,name in enumerate(['전뇌','재배선']):
            lines.append(f"| {name} | {pr(flip['archive_day'][i])} | {pr(flip['archive_vessel'][i])} |")
    lines+=['',f"동일 입력 재실행과 저장된 날짜별 예측의 확률 원단위 최대 차이는 {stats['max_probability_replay_error']:.8g}이다. 배선 교체·재귀 제거 효과는 80개 선박-일에 대한 추론 진단이다. 학습 중 노출 횟수나 클래스 비율을 바꾼 재학습 효과는 측정하지 않았다."]
    lines+=['','![실제 입력의 뉴런 활성과 클래스 확률](comparison.png)',
            '','paired_inputs.csv에는 240쌍의 입력별 클래스 확률을 담았다. aa는 원본 배선과 원본 모델 가중치, bb는 재배선과 재배선 모델 가중치, ba는 재배선과 원본 가중치, off는 원본 모델에서 재귀 신호를 0으로 둔 조건이다. example_neurons.npz는 실제 네 입력에 대한 네 조건의 뉴런별 최종 활성 배열이다. 행은 입력, 열은 원래 그래프 파일의 뉴런 인덱스 순서다.']
    (OUT/'findings.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
