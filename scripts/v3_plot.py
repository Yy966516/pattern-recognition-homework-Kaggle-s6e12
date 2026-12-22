from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import finish, FUSIONS
out=Path(__file__).resolve().parents[1]/'artifacts/v003'
d=pd.read_csv(out/'comparison.csv')
plt.rcParams['font.family']='Microsoft YaHei'
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained',sharey=True)
for ax,name,title in zip(axs,['net','tree'],['神经网络','增加频率特征的 LightGBM']):
    for method,label,marker in [('prob','概率','o'),('normal','正态分位','s'),('percentile','百分位','x')]:
        t=d[(d.name==name)&(d.method==method)].sort_values('w')
        ax.plot(t.w*100,(t.auc-.8371653768574098)*10000,marker=marker,label=label,color=FUSIONS[{'prob':'probability','normal':'normal','percentile':'percentile'}[method]])
    ax.axhline(0,ls='--',color='gray')
    ax.set(title=title,xlabel='新增模型的权重（%）')
    ax.grid(alpha=.15)
axs[0].set_ylabel('相对 v002 的验证 AUC 变化（万分之一）')
axs[0].legend()
finish(fig,out/'weights')
