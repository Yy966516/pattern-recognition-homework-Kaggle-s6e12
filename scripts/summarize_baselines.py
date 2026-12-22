"""Plot saved baseline validation predictions, without retraining."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import MODELS, CLASSES, model_color, finish
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay
from sklearn.calibration import calibration_curve

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/baselines'
FIG=OUT/'figures'


def save(fig,name):
    finish(fig,FIG/name)


def main():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    table=pd.read_csv(OUT/'metrics.csv').sort_values('roc_auc',ascending=False)
    if len(table)!=4:raise ValueError('Wait for all four baselines to finish')
    data={}
    for name in table.model:
        with np.load(OUT/'predictions'/f'{name}_validation.npz') as z:data[name]={k:z[k] for k in z.files}
    first=next(iter(data.values()))
    for d in data.values():
        if not np.array_equal(d['id'],first['id']) or not np.array_equal(d['y'],first['y']):raise ValueError('Different validation samples')
    colors=[model_color(n) for n in table.model]
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    bars=axes[0].barh(table.model.iloc[::-1],table.roc_auc.iloc[::-1],color=colors[::-1])
    axes[0].set(xlabel='验证 ROC-AUC',title='同样本基础模型比较',xlim=(.5,1))
    for b in bars:axes[0].text(b.get_width()+.004,b.get_y()+b.get_height()/2,f'{b.get_width():.5f}',va='center')
    axes[1].barh(table.model.iloc[::-1],table.train_seconds.iloc[::-1],color=colors[::-1])
    axes[1].set(xlabel='秒（含预处理、MLP 内部轮数选择及重训）',title='训练耗时；不同算法计算量不同')
    save(fig,'01_auc_and_training_cost')

    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for color,(_,row) in zip(colors,table.iterrows()):
        d=data[row.model];fpr,tpr,_=roc_curve(d['y'],d['probability'],drop_intermediate=True)
        axes[0].plot(fpr,tpr,label=f'{row.model}: {row.roc_auc:.5f}',color=color)
        precision,recall,_=precision_recall_curve(d['y'],d['probability'],drop_intermediate=True)
        axes[1].plot(recall,precision,label=f'{row.model}: AP={row.average_precision:.5f}',color=color)
    axes[0].plot([0,1],[0,1],'--',color='gray',lw=1)
    axes[1].axhline(first['y'].mean(),ls='--',color=CLASSES[1],label=f'离职基准比例 {first["y"].mean():.2%}')
    axes[0].set(title='验证集 ROC 曲线',xlabel='假阳性率',ylabel='真阳性率')
    axes[1].set(title='验证集 Precision–Recall 曲线',xlabel='Recall',ylabel='Precision')
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.15)
    save(fig,'02_roc_pr_curves')

    fig,axes=plt.subplots(2,2,figsize=(10,9))
    for ax,name in zip(axes.flat,table.model):
        d=data[name];cm=confusion_matrix(d['y'],d['probability']>=.5)
        ConfusionMatrixDisplay(cm,display_labels=['未离职','离职']).plot(ax=ax,cmap='Blues',colorbar=False,values_format='d')
        ax.set(title=f'{name}（阈值 0.5）',xlabel='预测标签',ylabel='真实标签')
    save(fig,'03_confusion_matrices')

    fig,ax=plt.subplots(figsize=(7,5))
    for name,color in zip(table.model,colors):
        d=data[name];observed,predicted=calibration_curve(d['y'],d['probability'],n_bins=10,strategy='quantile')
        ax.plot(predicted,observed,'o-',label=name,color=color)
    ax.plot([0,1],[0,1],'--',color='gray',label='理想校准')
    ax.set(title='验证概率校准（10 个等频组）',xlabel='平均预测概率',ylabel='实际离职比例')
    ax.legend();save(fig,'04_calibration')

    history=pd.read_csv(OUT/'mlp_learning_curve.csv')
    mlp=json.loads((OUT/'MLP.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].plot(history.epoch,history.training_loss,color=MODELS['MLP'])
    axes[0].set(xlabel='Epoch',ylabel='训练损失',title='MLP 内部训练过程（18,000 条）')
    axes[1].plot(history.epoch,history.internal_validation_auc,color=MODELS['MLP'])
    axes[1].axvline(mlp['selected_epochs'],ls='--',color='gray',label=f'选定 {mlp["selected_epochs"]} 轮')
    axes[1].set(xlabel='Epoch',ylabel='内部验证 ROC-AUC',title='MLP 轮数选择（内部 2,000 条）')
    axes[1].legend();save(fig,'05_mlp_learning_curve')

    header='| 模型 | 验证 AUC | AP | Log Loss | Brier | 训练秒 | 验证预测秒 |\n|---|---:|---:|---:|---:|---:|---:|'
    rows='\n'.join(f'| {r.model} | {r.roc_auc:.6f} | {r.average_precision:.6f} | {r.log_loss:.6f} | {r.brier_score:.6f} | {r.train_seconds:.2f} | {r.validation_prediction_seconds:.2f} |' for r in table.itertuples())
    winner=table.iloc[0]
    meta=json.loads((ROOT/'submissions/submission_v001_baseline.json').read_text(encoding='utf-8'))
    report=f'''# 第三步：基础模型实验

## 设置与数据隔离

固定种子 42，四种模型均在相同 20,000 条分层子样本上拟合，在同一 104,953 条调参验证样本上评价。最终留出集没有用于训练、评价或选择。本轮没有搜索参数；运行配置见 configs/baseline_models.json。

数值特征标准化，类别和布尔特征独热编码；变换只在训练数据上拟合。GaussianNB 将独热输出也视为高斯变量，是有模型假设局限的基线，并非老师文本实验中的伯努利朴素贝叶斯。SVM 开启 libsvm 内部五折概率拟合，只使用训练数据；该内部流程共享此前在 20,000 条训练样本拟合的无监督预处理，外部验证标签从未用于校准。

MLP 使用 64、32 两层隐藏层和 ReLU，先在训练子样本内部拆出 18,000/2,000 条，基于内部 AUC 选择训练轮数，然后从头在完整 20,000 条上拟合预处理器及网络。本次选定 {mlp['selected_epochs']} 轮。外部验证集没有参与轮数选择。MLP 训练耗时包含内部试验及最终重训；SVM 耗时包含概率拟合，不能把耗时差异归因于单一训练步骤。

## 实际验证结果

{header}
{rows}

本轮最高验证 ROC-AUC 为 {winner.roc_auc:.6f}，来自 {winner.model}。这是本地调参验证结果，不是最终留出集结果或 Kaggle 分数。不同方法仍可能有超参数和样本规模效应，不能据此断言某种算法普遍更优。

AP 指 Average Precision；概率损失越小越好，ROC-AUC/AP 越大越好。阈值指标与混淆矩阵统一使用 0.5，未按验证集优化阈值。完整指标（含 Precision、Recall、F1）见 artifacts/baselines/metrics.csv，各模型 JSON 包含警告、参数与耗时。

## 首次试提交

已生成 submissions/{meta['file']}，使用当前验证 AUC 最高的已拟合基础模型 {meta['model']}，只在 20,000 条训练子样本上训练，尚未用全量标签重训。这是用于获得第一份线上参考成绩的试提交，后续仍将比较提升树、调参及样本规模。

文件包含 {meta['rows']:,} 条预测，id 顺序与官方模板一致，概率范围 [{meta['probability_min']:.8f}, {meta['probability_max']:.8f}]，无缺失或非有限数值。线上分数与排名尚未取得，不填写估计值。用户实际提交后补记成绩、名次、提交时间和截图；公共榜分数不替代本地独立评价。

## 产出与复现

- scripts/train_baselines.py：实际训练与提交生成；可复用相同配置下已经完成的结果，指纹不同会报错。
- scripts/summarize_baselines.py：读取已保存预测，重绘图表及本文，不重训。
- artifacts/baselines/models/：含预处理器的模型文件。
- artifacts/baselines/predictions/：同一验证集的概率、标签和 ID。
- artifacts/baselines/figures/：5 组 PNG/SVG 图表。
- artifacts/baseline_training.log：训练过程日志。
- artifacts/baselines/run_manifest.json：数据、脚本、配置与划分哈希和环境记录。

运行：`python scripts/train_baselines.py`，完成后 `python scripts/summarize_baselines.py`。训练开始前核对数据审计，模型只能加载可信本地 joblib 文件。
'''
    (ROOT/'docs/基础模型实验.md').write_text(report,encoding='utf-8')
    print(table[['model','roc_auc','average_precision','train_seconds']].to_string(index=False))
    print('Saved five figure groups and docs/基础模型实验.md')


if __name__=='__main__':main()
