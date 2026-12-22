"""Render the eight report figures using saved results; never train or use holdout."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from plot_style import (setup,finish,MODELS,VERSIONS,FEATURES,FUSIONS,CLASSES,GRAY,SHAP)
from analyze_data import LABELS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report/figures'
TABLE=ROOT/'artifacts/report_analysis'


def save(fig,name):
    finish(fig,OUT/name)
    print('Rendered',name,flush=True)


def flow():
    fig,ax=plt.subplots(figsize=(11.5,7.2))
    ax.set(xlim=(0,12),ylim=(0,8));ax.axis('off')
    # Black-and-white snake layout: no status labels and no colour fills.
    nodes=[(3,6.35,'1. 数据与任务\n699,689 条带标签样本；27 项特征',False),
           (9,6.35,'2. 数据划分与预处理\n分层划分；标准化与类别编码',False),
           (9,4.0,'3. 基础模型比较\nGaussianNB、逻辑回归、RBF-SVM、MLP',False),
           (3,4.0,'4. 特征工程与树模型\n阶梯特征、目标编码；LightGBM、CatBoost、XGBoost',False),
           (3,1.65,'5. 神经网络与模型融合\n双视图 RealMLP；GLM 初始化树模型；排名融合',False),
           (9,1.65,'6. Kaggle 提交与结果\nv009：AUC 0.83807；排名 951/2418',True)]
    for x,y,t,is_final in nodes:
        ax.add_patch(FancyBboxPatch((x-2.55,y-.72),5.1,1.44,
                                    boxstyle='round,pad=.04',facecolor='white',
                                    edgecolor='black',linewidth=1.8 if is_final else 1.1))
        ax.text(x,y,t,ha='center',va='center',fontsize=9.3,color='black',
                linespacing=1.55,fontweight='bold' if is_final else 'normal')
    arrows=[((5.6,6.35),(6.4,6.35)),
            ((9,5.6),(9,4.75)),
            ((6.4,4.0),(5.6,4.0)),
            ((3,3.25),(3,2.4)),
            ((5.6,1.65),(6.4,1.65))]
    for start,end in arrows:
        ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',color='black',lw=1.3))
    ax.set_title('实验流程')
    save(fig,'01_experiment_flow')


def overview():
    summary=json.loads((ROOT/'artifacts/eda/eda_summary.json').read_text())
    with np.load(ROOT/'artifacts/splits/split_indices.npz') as z:ix=z['train']
    df=pd.read_csv(ROOT/'train.csv',usecols=['attrition','burnout_score']).iloc[ix]
    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    counts=[summary['negative'],summary['positive']]
    bars=axes[0].bar(['未离职','离职'],counts,color=[CLASSES[0],CLASSES[1]],width=.6)
    for b,n in zip(bars,counts):axes[0].text(b.get_x()+b.get_width()/2,n+7000,f'{n:,}\n{n/sum(counts):.2%}',ha='center',fontsize=9)
    axes[0].set(ylabel='样本数',ylim=(0,max(counts)*1.23),title='训练部分标签分布')
    edges=np.histogram_bin_edges(df.burnout_score,bins=25)
    for value,label in [(0,'未离职'),(1,'离职')]:
        axes[1].hist(df.loc[df.attrition.eq('Yes' if value else 'No'),'burnout_score'],bins=edges,
                     density=True,color=CLASSES[value],alpha=.55,label=label)
    axes[1].set(xlabel='倦怠评分',ylabel='类别内概率密度',title='倦怠评分的条件分布');axes[1].legend()
    rates=pd.read_csv(ROOT/'artifacts/eda/categorical_rates.csv').query("feature == 'work_mode'")
    axes[2].bar(rates.category,rates.rate,color=CLASSES[1],alpha=.75,width=.6)
    axes[2].errorbar(rates.category,rates.rate,yerr=[rates.rate-rates.ci95_low,rates.ci95_high-rates.rate],fmt='none',ecolor=GRAY,capsize=3)
    axes[2].axhline(summary['positive_rate'],ls='--',color=CLASSES[1],label='训练总体离职率')
    axes[2].set(ylabel='离职比例',title='工作模式与离职比例');axes[2].legend()
    save(fig,'02_data_overview')


def baselines():
    df=pd.read_csv(ROOT/'artifacts/baselines/metrics.csv').sort_values('roc_auc')
    fig,axes=plt.subplots(1,3,figsize=(15,4.6))
    for ax,col,label,title in zip(axes,['roc_auc','average_precision','train_seconds'],
            ['ROC-AUC','Average Precision','训练耗时（秒）'],['同样本 ROC-AUC','同样本平均精确率','实际训练成本']):
        bars=ax.barh(df.model,df[col],color=[MODELS[n if n in MODELS else 'SVM'] for n in df.model])
        for b in bars:ax.text(b.get_width(),b.get_y()+b.get_height()/2,f' {b.get_width():.4f}' if col!='train_seconds' else f' {b.get_width():.1f}',va='center',fontsize=9)
        ax.set(xlabel=label,title=title)
        ax.set_xlim((.7,.88) if col=='roc_auc' else (0,float(df[col].max())*1.27))
    save(fig,'03_baseline_comparison')


def ablation():
    df=pd.read_csv(TABLE/'controlled_ablation.csv')
    labels=['原始特征','＋阶梯特征','＋阶梯特征与目标编码']
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for i,r in enumerate(df.itertuples()):
        axes[0].barh(i,r.roc_auc,color=FEATURES[r.variant])
        axes[0].text(r.roc_auc+.000003,i,f'{r.roc_auc:.6f}',va='center',fontsize=9)
    axes[0].set(yticks=range(3),yticklabels=labels,xlim=(.83345,.83370),xlabel='开发验证 ROC-AUC',title='固定条件特征消融（10万训练）')
    names=['glm','raw_stair','value_te'];scores=[]
    for name in names:
        with np.load(ROOT/f'artifacts/v006/{name}_oof.npz') as z:scores.append(roc_auc_score(z['y'],z['p']))
    with np.load(ROOT/'artifacts/v006/ensemble_oof.npz') as z:scores.append(roc_auc_score(z['y'],z['p']))
    colors=[MODELS['LogisticRegression'],MODELS['LightGBM'],MODELS['LightGBM'],VERSIONS['v006']]
    bars=axes[1].barh(['加性 GLM','阶梯 LightGBM','目标编码 LightGBM','五折模型融合'],scores,color=colors)
    bars[2].set_hatch('///')
    for b,v in zip(bars,scores):axes[1].text(v+.00003,b.get_y()+b.get_height()/2,f'{v:.6f}',va='center',fontsize=9)
    axes[1].set(xlim=(.8328,.8365),xlabel='开发集五折折外 ROC-AUC',title='完整基础模型交叉验证')
    save(fig,'04_ablation_cross_validation')
    return scores


def versions():
    df=pd.read_csv(TABLE/'version_metrics_common_validation.csv')
    fig,ax=plt.subplots(figsize=(9.2,4.8))
    markers=['o','s','^','D','P','X','h','v','*']
    part=df.dropna(subset=['public_auc']);x=np.arange(len(part))
    ax.plot(x,part['public_auc'],color=GRAY,lw=1.2,zorder=1)
    for i,r in enumerate(part.itertuples()):
        value=r.public_auc
        ax.scatter(i,value,color=VERSIONS[r.version],s=95,marker=markers[i],zorder=3)
        ax.annotate(f'{value:.5f}',(i,value),xytext=(0,11 if i%2==0 else -21),
                    textcoords='offset points',ha='center',fontsize=9)
    ax.set(xticks=x,xticklabels=part.version,ylabel='Kaggle 公共榜 ROC-AUC',
           title='Kaggle 公共榜成绩（v001—v009）')
    ax.margins(x=.12,y=.24)
    save(fig,'05_version_progression')


def load_predictions():
    sources={'v001':('baselines/predictions/LogisticRegression_validation.npz','probability'),
             'v004':('v004/selected_validation.npz','probability'),
             'v008':('v008/selected_validation.npz','score'),
             'v009':('v009/selected_validation.npz','score')}
    bank={};ids=None
    for version,(path,key) in sources.items():
        with np.load(ROOT/'artifacts'/path) as z:
            if ids is None:ids=z['id'];y=z['y']
            assert np.array_equal(ids,z['id']) and np.array_equal(y,z['y'])
            bank[version]=z[key].copy()
    return y,bank


def curves(y,bank):
    fig,axes=plt.subplots(1,2,figsize=(12,5.1))
    for version,ls in zip(bank,[':','--','-.','-']):
        p=bank[version];fpr,tpr,_=roc_curve(y,p);pr,re,_=precision_recall_curve(y,p,drop_intermediate=True)
        axes[0].plot(fpr,tpr,color=VERSIONS[version],ls=ls,label=f'{version}  AUC={roc_auc_score(y,p):.6f}')
        axes[1].plot(re,pr,color=VERSIONS[version],ls=ls,label=f'{version}  AP={average_precision_score(y,p):.6f}')
    axes[0].plot([0,1],[0,1],ls='--',color=GRAY,lw=1,label='随机预测')
    axes[1].axhline(y.mean(),color=CLASSES[1],ls='--',lw=1,label='验证集离职比例')
    axes[0].set(xlabel='假阳性率',ylabel='真阳性率',title='开发验证 ROC 曲线（含 v009 候选）',xlim=(0,1),ylim=(0,1.02))
    axes[1].set(xlabel='召回率 Recall',ylabel='精确率 Precision',title='开发验证 Precision–Recall 曲线（含 v009 候选）',xlim=(0,1),ylim=(0,1.02))
    for ax in axes:ax.legend(loc='lower left',fontsize=9)
    save(fig,'06_validation_roc_pr')


def threshold():
    thresholds=pd.read_csv(TABLE/'threshold_tradeoffs.csv')
    cal=pd.read_csv(TABLE/'score_calibration_bins.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    xx=np.arange(3)
    for i,version in enumerate(['v004','v006']):
        for j,rule in enumerate(['default_0.5','F1_selected_on_other_half']):
            row=thresholds.query('version == @version and rule == @rule').iloc[0]
            vals=[row.precision,row.recall,row.f1]
            axes[0].bar(xx+(i*2+j-1.5)*.18,vals,width=.17,color=VERSIONS[version],hatch='///' if j==0 else '',
                        label=f'{version} '+('阈值 0.5' if j==0 else f'所选阈值 {row.threshold:.3f}'))
        part=cal.query('version == @version')
        axes[1].plot(part.mean_score,part.observed_rate,color=VERSIONS[version],marker='o' if i==0 else 's',ls='--' if i==0 else '-',label=version)
    axes[0].set(xticks=xx,xticklabels=['Precision','Recall','F1'],ylim=(0,.88),ylabel='另一半验证样本上的指标',title='阈值选择与分类权衡');axes[0].legend(fontsize=8,ncol=2)
    axes[1].plot([0,1],[0,1],ls='--',color=GRAY,label='理想校准')
    axes[1].set(xlabel='平均预测分数',ylabel='实际离职比例',title='等频分箱校准（v006 经排名映射）');axes[1].legend()
    save(fig,'07_threshold_calibration')


def explanations():
    summary=pd.read_csv(TABLE/'catboost_shap_global.csv').head(12).iloc[::-1]
    perm=pd.read_csv(TABLE/'catboost_permutation_importance.csv').head(12).iloc[::-1]
    fig,axes=plt.subplots(1,3,figsize=(18,6))
    axes[0].barh([LABELS.get(n,n) for n in summary.feature],summary.mean_absolute_shap,color=MODELS['CatBoost'])
    axes[0].set(xlabel='平均 |SHAP|（对数几率）',title='CatBoost 全局 SHAP 重要性')
    with np.load(TABLE/'catboost_shap_values.npz') as z:
        ids=z['id'];names=list(z['feature_names']);sv=z['values'][:,:-1]
    raw=pd.read_csv(ROOT/'train.csv').set_index('id').loc[ids]
    numeric=[n for n in pd.read_csv(TABLE/'catboost_shap_global.csv').feature if pd.api.types.is_numeric_dtype(raw[n])][:12][::-1]
    rng=np.random.default_rng(731);scatter=None
    for i,name in enumerate(numeric):
        values=raw[name]
        colours=values.rank(pct=True).to_numpy()
        scatter=axes[1].scatter(sv[:,names.index(name)],i+rng.uniform(-.28,.28,len(ids)),c=colours,cmap=SHAP,vmin=0,vmax=1,s=4,alpha=.65,rasterized=True)
    axes[1].axvline(0,color=GRAY,lw=.8)
    axes[1].set(yticks=range(len(numeric)),yticklabels=[LABELS.get(n,n) for n in numeric],xlabel='SHAP 值（对数几率）',title='数值特征对预测的贡献分布')
    bar=fig.colorbar(scatter,ax=axes[1],fraction=.035,pad=.02);bar.set_ticks([0,1],labels=['低','高']);bar.set_label('特征值分位数',fontsize=9)
    axes[2].barh([LABELS.get(n,n) for n in perm.feature],perm.mean_auc_drop,color=MODELS['CatBoost'])
    axes[2].set(xlabel='置换后 ROC-AUC 平均下降量',title='CatBoost 置换重要性（两次重复）')
    save(fig,'08_catboost_explanations')


def historical_extras(scores):
    """Regenerate old v005/v006 diagnostic paths without touching submissions."""
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    axes[0].plot(['v001','v002','v003','v004','v005'],[.83094,.83711,.83753,.83774,.83774],color=GRAY,marker='o',label='实际公共榜 AUC')
    axes[0].set(ylabel='公共榜 ROC-AUC',title='实际 Kaggle 成绩');axes[0].legend()
    folds=pd.read_csv(ROOT/'artifacts/v005/folds.csv')
    axes[1].bar(folds.fold,folds.gain*10000,color=VERSIONS['v005'])
    axes[1].axhline(0,color=GRAY,lw=.8);axes[1].set(xlabel='融合层验证折',ylabel='AUC 增量（万分之一）',title='v005 相对 v004（仅融合层分折）')
    finish(fig,ROOT/'artifacts/v005/daily_candidate')
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    axes[0].barh(['glm','raw_stair','value_te','ensemble'],scores,color=[MODELS['LogisticRegression'],MODELS['LightGBM'],MODELS['LightGBM'],VERSIONS['v006']])
    axes[0].patches[2].set_hatch('///');axes[0].set(xlim=(.8328,.8365),xlabel='五折折外 ROC-AUC',title='基础模型五折折外结果')
    common=pd.read_csv(ROOT/'artifacts/v006/common_validation_comparison.csv')
    axes[1].plot(common.new_weight,common.auc,'o-',color=FUSIONS['normal'])
    axes[1].set(xlabel='新五折集成权重',ylabel='原调参验证 ROC-AUC',title='与 v004 的正态排名融合')
    finish(fig,ROOT/'artifacts/v006/crossfit_comparison')


def main():
    setup();OUT.mkdir(exist_ok=True,parents=True)
    flow();overview();versions();explanations()
    names=['01_experiment_flow','02_data_overview','05_version_progression','08_catboost_explanations']
    text='# 实验报告图片预览\n\n正式报告使用 4 张图。每张图另有同名 SVG、PDF；其余基线、消融、ROC/PR、阈值与校准图作为内部诊断图保留，不列入正式报告。\n\n'
    notes=['黑白实验流程图，展示从数据到 Kaggle 公共榜最终方案的完整路径。',
           '只描述固定训练部分，合成数据不能作因果解释。',
           '只展示 v001—v009 实际提交后的 Kaggle 公共榜 AUC。',
           '解释训练阶段 CatBoost 组件，不代表 v009 最终融合；SHAP 2,000 条，置换 12,000 条。']
    for name,note in zip(names,notes):text+=f'## 图 {name[:2]}\n\n{note}\n\n![{name}](figures/{name}.png)\n\n'
    (ROOT/'report/图片预览.md').write_text(text,encoding='utf-8')
    palette=dict(models=MODELS,versions=VERSIONS,features=FEATURES,fusions=FUSIONS,classes=CLASSES,
        style=dict(ticks='inward',spine_cap='butt',axis_font=10,tick_font=9,panel_caption_font=12,panel_caption_weight='bold',dpi=300),
        references=['https://jfly.uni-koeln.de/color/','https://colorbrewer2.org/'],
        scope='saved development results only; no model training or final holdout access')
    (OUT/'palette_and_style.json').write_text(json.dumps(palette,ensure_ascii=False,indent=2),encoding='utf-8')
    print('DONE: four report figures, preview and palette manifest',flush=True)


if __name__=='__main__':main()
