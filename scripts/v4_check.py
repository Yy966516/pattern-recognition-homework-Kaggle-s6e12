"""Paired AUC difference for fixed predictions, conditional on model selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from plot_style import finish, VERSIONS
root=Path(__file__).resolve().parents[1]/'artifacts'
out=root/'v004'
old,new=[np.load(root/d/'selected_validation.npz') for d in ['v003','v004']]
assert all(np.array_equal(old[k],new[k]) for k in ['id','y'])
y=new['y']==1
def placement(p):
    r=rankdata(p)
    return (r[y]-rankdata(p[y]))/(~y).sum(),1-(r[~y]-rankdata(p[~y]))/y.sum()
d=[i-j for i,j in zip(placement(new['probability']),placement(old['probability']))]
se=np.sqrt(sum(v.var(ddof=1)/len(v) for v in d))
gain=d[0].mean()
print('delta, se, conditional interval',gain,se,gain-1.96*se,gain+1.96*se)
df=pd.read_csv(out/'folds.csv')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
fig,ax=plt.subplots(figsize=(7.5,3.6),layout='constrained')
ax.barh(df.fold,df.gain*1e4,color=VERSIONS['v004'],height=.58)
for r in df.itertuples():
    ax.text(r.gain*1e4+.035,r.fold,f'{r.gain*1e4:.2f}',va='center')
ax.axvline(gain*1e4,color='#BA5228',ls='--',label=f'合并折外预测 {gain*1e4:.2f}')
ax.set(xlim=(0,2.2),yticks=df.fold,yticklabels=[f'第 {i} 折' for i in df.fold],
       xlabel='ROC-AUC 增量（万分之一）',title='v004 相对 v003 的验证增量（仅融合层分折）')
ax.invert_yaxis()
ax.legend(loc='lower right',frameon=False)
ax.spines[['top','right']].set_visible(False)
finish(fig,out/'gain')
