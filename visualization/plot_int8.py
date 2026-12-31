"""从项目现有 CSV 重绘六张图。依赖 numpy、pandas、matplotlib。"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 获取项目根目录，再定位实验结果目录
root = Path(__file__).resolve().parent.parent / 'results'
out = root / 'figures'
out.mkdir(exist_ok=True)
def read(name):
    return pd.read_csv(root / 'raw' / (name+'.csv'))

# 核对采样次数、重复记录和两次评估用的图片编号
q = read('quantization_benchmark')
b = read('batch_benchmark')
s = read('batch_summary').sort_values(['model','batch_size'])
a = read('quantization_accuracy').merge(read('margin_analysis'),on='image_index',validate='one_to_one')
assert len(a)==500 and (a.top1_match_x==a.top1_match_y).all()
assert ((a.fp32_top1==a.int8_top1)==a.top1_match_x).all()
assert np.allclose(a.max_error,a.max_perturbation)
assert ((a.classification_margin>2*a.max_error)==a.guaranteed).all()
for df,keys,n,total in [(q,['model','round'],200,2000),(b,['model','batch_size','round'],50,1500)]:
    assert len(df)==total and not df.duplicated(keys+['run_id']).any()
    assert df.groupby(keys).size().eq(n).all() and df.latency_ms.gt(0).all()

# 从原始记录复算批次汇总，避免直接相信汇总文件
for r in s.itertuples():
    v=b[(b.model==r.model)&(b.batch_size==r.batch_size)].latency_ms
    assert np.allclose([v.mean(),v.quantile(.95),v.mean()/r.batch_size,1000*r.batch_size/v.mean()],
                       [r.mean_latency_ms,r.p95_latency_ms,r.per_image_ms,r.throughput])
models=['FP32','INT8']
ops=[pd.read_csv(root/'profiling'/f'{m}_operator_stats.csv').set_index('operator').mean_time_ms for m in models]
for m,v in q.groupby('model').latency_ms:
    print(m,v.mean(),v.quantile([.5,.95,.99]).values,1000/v.mean(),v.max())
print(a.mae.mean(),np.sqrt((a.rmse**2).mean()),a.max_error.max(),a.cosine_similarity.mean(),a.top1_match_x.sum(),a.top5_overlap.mean())
g=a.sort_values('classification_margin').reset_index(drop=True).groupby(np.arange(len(a))//100)
print(g[['classification_margin','top1_match_x']].mean())
print(a.groupby('top1_match_x').classification_margin.agg(['mean','median']))
print(a.guaranteed.sum(),a.query('guaranteed==1 and top1_match_x==0').shape)
for o in ops:
    print(o.sum(),o.reindex(['Transpose','ReorderInput','ReorderOutput','QuantizeLinear','DequantizeLinear']).sum()/o.sum())
print(b.groupby(['model','batch_size','round']).latency_ms.mean().unstack())

# 英文图签避免跨机器中文字体缺失，图表解读见中文报告
colors=['#11669c','#c44c26']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#ccd7df',
 'axes.titleweight':'bold','axes.titlepad':12,'text.color':'#19354a','font.size':11,'legend.frameon':False})
def panel(n=1):
    fig,ax=plt.subplots(1,n,figsize=(10,4.2),layout='constrained')
    for p in fig.axes:
        p.set_axisbelow(True)
        p.grid(axis='y',color='#e4eaef')
    return ax
def save(name):
    plt.savefig(out/(name+'.png'),dpi=165,bbox_inches='tight')
    plt.close()

# 1. 累积分布保留长尾，箱线图展示全部离群点
x,y=panel(2)
for i,(m,c) in enumerate(zip(models,colors)):
    v=np.sort(q[q.model==m].latency_ms)
    x.step(v,np.arange(1,len(v)+1)*100/len(v),color=c,label=m,where='post')
    y.boxplot(v,positions=[i],widths=.46,patch_artist=True,boxprops={'facecolor':c,'alpha':.7},
              medianprops={'color':'black'},flierprops={'markersize':3,'markeredgecolor':c})
x.set(xlabel='Latency (ms)',ylabel='Cumulative %',title='Single-image inference')
x.legend()
y.set_xticks([0,1],models)
y.set(title='All observations',ylabel='Latency (ms)')
save('01_latency')

# 2. 批次横轴各档依次翻倍，点表示每轮独立结果
axes=panel(2)
for p,title,col in zip(axes,['Throughput (images/s)','Batch latency (ms)'],['throughput','mean_latency_ms']):
    for m,c in zip(models,colors):
        sub=s[s.model==m]
        p.plot(range(5),sub[col],'-o',color=c,label=m)
        for i,k in enumerate(sub.batch_size):
            v=b[(b.model==m)&(b.batch_size==k)].groupby('round').latency_ms.mean()
            p.scatter([i]*len(v),1000*k/v if col=='throughput' else v,color=c,alpha=.45,s=20)
    p.set_xticks(range(5),['1','2','4','8','16'])
    p.set(title=title,xlabel='Batch size')
    p.legend()
save('02_batch')

# 3. 按算子类别合并，保留其余节点的耗时
p=panel()
groups={'Conv':['Conv'],'QLinearConv':['QLinearConv'],'Dequantize':['DequantizeLinear'],
        'Quantize':['QuantizeLinear'],'Layout':['Transpose','ReorderInput','ReorderOutput']}
bottom=np.zeros(2)
for label,c in zip([*groups,'Other'],['#11669c','#389eb1','#c44c26','#eea647','#7558a2','#9aaeb9']):
    vals=np.array([v.reindex(groups[label]).sum() for v in ops]) if label in groups else np.array([v.sum() for v in ops])-bottom
    p.barh(models,vals,left=bottom,color=c,label=label,height=.48)
    bottom+=vals
p.set(title='Operator time per inference',xlabel='Summed node time (ms)')
p.legend(loc='upper left',bbox_to_anchor=(1,1))
save('03_ops')

# 4. 每张图分别计算误差，不把单图 RMSE 均值当成全局 RMSE
axes=panel(3)
for p,col,title in zip(axes,['mae','rmse','cosine_similarity'],['MAE','RMSE','Cosine similarity']):
    p.hist(a[col],bins=24,color='#11669c',edgecolor='white')
    p.axvline(a[col].median(),color=colors[1],ls='--',label='Median')
    p.set(title=title,xlabel='Per image')
    p.legend()
axes[0].set_ylabel('Images')
save('04_errors')

# 5. 按间隔排序后分为五组，每组100张
p=panel()
v=g.top1_match_x.mean()*100
bars=p.bar(range(5),v,color=['#94c9d8','#70b4cb','#4399b9','#237fa9','#11669c'],width=.65)
p.bar_label(bars,fmt='%.0f%%',padding=3)
p.set_xticks(range(5),[f'{t:.3f}' for t in g.classification_margin.mean()])
p.set(ylim=(0,105),title='Top-1 agreement by FP32 margin quintile',xlabel='Mean logit margin in each group (100 images)',ylabel='Agreement (%)')
save('05_margin')

# 6. 充分条件区域位于对角线上方
p=panel()
for flag,c,label in [(1,colors[0],'Matched'),(0,colors[1],'Changed')]:
    sub=a[a.top1_match_x==flag]
    p.scatter(sub.max_error,sub.classification_margin,s=19,color=c,alpha=.62,label=label)
t=a.classification_margin.max()*.55
p.plot([0,t],[0,2*t],'--',color='#293f51',label='Margin = 2 x max error')
p.set(xlim=(0,a.max_error.max()*1.04),ylim=(0,t*2),xlabel='Maximum absolute logit error',ylabel='FP32 margin',title='Prediction stability under quantization')
p.legend()
save('06_perturbation')
