"""Summarize actual improvement results; no model fitting or holdout access."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import model_color, finish, FUSIONS, CLASSES, CORRELATION
from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/improvements'
FIG=OUT/'figures'


def save(fig,name):
    finish(fig,FIG/name)


def main():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    table=pd.read_csv(OUT/'metrics.csv').sort_values('roc_auc',ascending=False)
    selected=json.loads((OUT/'selected_strategy.json').read_text(encoding='utf-8'))
    meta=json.loads((ROOT/'submissions/submission_v002_improved.json').read_text(encoding='utf-8'))
    baseline=pd.read_csv(ROOT/'artifacts/baselines/metrics.csv')
    comparison=pd.concat([baseline[['model','roc_auc','training_rows']],table[['model','roc_auc','training_rows']]],ignore_index=True)
    comparison.loc[len(comparison)]=['selected_blend' if selected['method']!='single' else 'selected_strategy',selected['validation_auc'],489782]
    comparison=comparison.sort_values('roc_auc')
    fig,ax=plt.subplots(figsize=(10,7))
    bars=ax.barh(comparison.model,comparison.roc_auc,color=[model_color(n) for n in comparison.model])
    for b in bars:ax.text(b.get_width()+.001,b.get_y()+b.get_height()/2,f'{b.get_width():.6f}',va='center',fontsize=8)
    ax.set(xlim=(.74,.86),xlabel='调参验证集 ROC-AUC',title='基线与改进结果（训练规模不同）')
    save(fig,'01_validation_comparison')

    fig,axes=plt.subplots(1,2,figsize=(12,5))
    names=list(table.model[:3])+['selected_validation']
    reference=None
    for name in names:
        with np.load(OUT/'predictions'/f'{name}.npz') as z:
            ids=z['id'];y=z['y'];p=z['probability']
        if reference is None:reference=ids
        assert np.array_equal(reference,ids)
        fpr,tpr,_=roc_curve(y,p);prec,rec,_=precision_recall_curve(y,p,drop_intermediate=True)
        label='选定融合' if name=='selected_validation' else name
        style=['-','--',':','-.'][names.index(name)]
        axes[0].plot(fpr,tpr,label=f'{label} {roc_auc_score(y,p):.6f}',color=model_color(name),ls=style)
        axes[1].plot(rec,prec,label=label,color=model_color(name),ls=style)
    axes[0].plot([0,1],[0,1],'--',color='gray');axes[1].axhline(y.mean(),ls='--',color=CLASSES[1])
    axes[0].set(xlabel='假阳性率',ylabel='真阳性率',title='验证 ROC 曲线')
    axes[1].set(xlabel='Recall',ylabel='Precision',title='验证 PR 曲线')
    for ax in axes:ax.legend(fontsize=8)
    save(fig,'02_roc_pr')

    from scipy.stats import rankdata
    ranks={}
    for name in table.model:
        with np.load(OUT/'predictions'/f'{name}.npz') as z:ranks[name]=rankdata(z['probability'])
    rank_corr=pd.DataFrame(ranks).corr()
    rank_corr.to_csv(OUT/'validation_prediction_rank_correlations.csv',encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(8,7))
    image=ax.imshow(rank_corr,cmap=CORRELATION,vmin=-1,vmax=1)
    ax.set_xticks(range(len(rank_corr)),rank_corr.columns,rotation=40,ha='right')
    ax.set_yticks(range(len(rank_corr)),rank_corr.index)
    for i in range(len(rank_corr)):
        for j in range(len(rank_corr)):
            value=rank_corr.iloc[i,j]
            ax.text(j,i,f'{value:.4f}',ha='center',va='center',color='white' if value>.95 else 'black',fontsize=8)
    ax.set_title('验证预测的 Spearman 排名相关（高相关不保证融合有效）')
    fig.colorbar(image,ax=ax,shrink=.8)
    save(fig,'06_prediction_rank_correlation')

    blends=pd.read_csv(OUT/'blend_search.csv')
    fig,ax=plt.subplots(figsize=(9,4.5))
    for method,color in [('probability',FUSIONS['probability']),('rank',FUSIONS['percentile'])]:
        part=blends[blends.method.eq(method)]
        ax.scatter(part.weight_second,part.validation_auc,s=13,alpha=.4,label=method,color=color)
    ax.axhline(table.roc_auc.max(),ls='--',color='gray',label='最佳单模型')
    ax.set(xlabel='第二模型权重（各模型对共用）',ylabel='验证 ROC-AUC',title='预设两两融合搜索：全部270次结果')
    ax.legend();save(fig,'03_blend_search')

    # Trees expose comparable gain/importance only within their own fitted model.
    import joblib
    best_tree=next(n for n in table.model if not n.startswith('spline'))
    model=joblib.load(OUT/'models'/f'{best_tree}.joblib')
    names=model.feature_name_ if best_tree.startswith('lgb') else model.feature_names_
    imp=pd.Series(model.feature_importances_,index=names).sort_values().tail(15)
    imp.rename('importance').to_csv(OUT/'tree_feature_importance.csv',encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(9,6))
    ax.barh(imp.index,imp.values,color=model_color(best_tree))
    ax.set(title=f'{best_tree} 特征重要性（非因果解释）',xlabel='模型内部重要性；不可跨模型直接比较')
    save(fig,'04_tree_feature_importance')

    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,kind in zip(axes,['lgb','cat']):
        for name in table.model:
            if not name.startswith(kind):continue
            curve=json.loads((OUT/'curves'/f'{name}.json').read_text(encoding='utf-8'))
            group=curve.get('valid_0',curve.get('validation',{}))
            values=group.get('auc',group.get('AUC',[]))
            if values:ax.plot(np.arange(1,len(values)+1),values,label=name,color=model_color(name),ls='--' if name.endswith(('31','7')) else '-')
        ax.set(title=f'{"LightGBM" if kind=="lgb" else "CatBoost"} 验证曲线',xlabel='迭代轮数',ylabel='调参验证 ROC-AUC')
        ax.legend(fontsize=8)
    save(fig,'05_boosting_learning_curves')

    head='| 模型 | 训练样本 | 验证 AUC | AP | Log Loss | 训练秒 | 最优树轮数 |\n|---|---:|---:|---:|---:|---:|---:|'
    rows='\n'.join(f'| {r.model} | {r.training_rows:,} | {r.roc_auc:.6f} | {r.average_precision:.6f} | {r.log_loss:.6f} | {r.train_seconds:.1f} | {int(r.best_rounds) if pd.notna(r.best_rounds) else "不适用"} |' for r in table.itertuples())
    warning_lines=[]
    for name in table.model:
        result=json.loads((OUT/f'{name}.json').read_text(encoding='utf-8'))
        if result['warnings']:
            warning_lines.append(f'- {name}：'+ ('L-BFGS 达到 500 次迭代上限，未完全收敛；记录为限时试验，不将当前结果视为充分优化的加性模型。' if any('failed to converge' in w for w in result['warnings']) else '；'.join(result['warnings'])))
    warning_text='\n'.join(warning_lines) if warning_lines else '本轮未产生训练警告。'
    previous=float(baseline.loc[baseline.model.eq('LogisticRegression'),'roc_auc'].iloc[0])
    report=f'''# 改进模型实验与第二版试提交

## 研究动机与参考

v001 实际公共 AUC 0.83094、用户反馈排名 2051/2124；本地验证 AUC {previous:.6f}。参考用户提供的公开融合笔记，学习排序融合与版本核验，但本轮所有模型自行训练，未使用外部公开预测。原作者的 0.83913 不是我们的成绩。方法与来源说明见 公开方案学习与改进.md。

## 设置

训练 489,782 条，调参验证 104,953 条；最终留出 104,954 条保持隔离。数值三次样条+逻辑回归比较两种结点数，LightGBM/CatBoost 各两组配置，共六次。树模型在调参验证 AUC 上早停，验证集已用于模型选择，以下不是无偏的最终测试结果。所有参数、警告和耗时在 artifacts/improvements/ 对应 JSON 内。

## 运行结果

{head}
{rows}

最佳单模型 {table.iloc[0].model}，验证 AUC {table.iloc[0].roc_auc:.6f}。样本规模较 v001 扩大，不能把全部收益归因于模型变化；同样本比较的基线保留在前一阶段。

### 收敛情况

{warning_text}

## 融合实验

预先设定两两概率/排名融合、0.1 至 0.9 权重，共 {len(blends)} 次候选。选择规则要求比最佳单模型至少高 0.00002；此为工程阈值，并非显著性检验。最终方式：{selected['method']}；模型：{', '.join(selected['models'])}；第二模型权重 {selected['weight_second']:.2f}。

选定方案验证 AUC **{selected['validation_auc']:.6f}**，比 v001 本地验证高 **{selected['validation_auc']-previous:.6f}**。用户反馈公共榜 0.83711，排名 1441/2126。排名融合只表示排序分数，不解释为校准概率；公共榜融合笔记不含可用于本地对照的验证预测，因此未照搬其系数。

## 提交与审计

submissions/{meta['file']}：选定模型在训练+调参验证的 {meta['refit_training_rows']:,} 条上按固定参数和树轮数重训，未使用最终留出集。表内验证 AUC 来自重训前约49万训练模型，不是重训后在已见验证数据上计算的成绩。

输出 {meta['rows']:,} 条，id 与模板一致，概率/排序分数在 [{meta['probability_min']:.8f}, {meta['probability_max']:.8f}]，所有值有限。SHA-256：{meta['sha256']}。公共榜截图待补。

## 限制与后续

270 次融合选择可能过拟合调参验证集，不能因为微小验证收益就保证线上提升。最终方案完成后才评价最终留出集，不根据其成绩反复改动。当前尚未将全部带标签数据用于最终重训。后续视实际提交结果，开展有依据的小范围改进，并在报告保留失败试验与训练成本。

## 图表与复现

artifacts/improvements/figures/ 包含验证 AUC 对比、ROC/PR、全部融合结果、树模型特征重要性、提升树学习曲线及预测排名相关矩阵，共六组 PNG/SVG。

运行 `python scripts/train_improvements.py` 训练与生成提交；运行 `python scripts/summarize_improvements.py` 重绘并生成本文。相同指纹可续跑，不同配置拒绝覆盖既有结果。
'''
    (ROOT/'docs/改进模型实验.md').write_text(report,encoding='utf-8')
    print(table[['model','roc_auc','train_seconds']].to_string(index=False))
    print('Selected',selected)
    print('Figures and report saved')


if __name__=='__main__':main()
