"""Training-only exploratory analysis; no validation/holdout label inspection."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import finish, CLASSES, CORRELATION
from pandas.api.types import is_numeric_dtype, is_bool_dtype

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/eda'
FIG = OUT / 'figures'
LABELS = {
    'age': '年龄', 'job_level': '职级', 'monthly_income': '月收入',
    'stock_option_level': '股权激励等级', 'salary_hike_pct': '涨薪比例',
    'years_at_company': '在职年限', 'total_working_years': '总工作年限',
    'years_since_promotion': '距上次晋升年限', 'num_prior_companies': '曾任职公司数',
    'commute_minutes': '通勤分钟数', 'overtime_hours_per_week': '每周加班小时',
    'business_travel_days_per_year': '年度出差天数', 'training_hours': '培训小时',
    'manager_support_score': '管理者支持评分', 'burnout_score': '倦怠评分',
    'engagement_score': '投入度评分', 'work_life_balance_score': '工作生活平衡评分',
    'performance_rating': '绩效等级', 'last_review_score': '最近考评评分',
    'perceived_ai_job_risk': '感知 AI 岗位风险', 'gender': '性别',
    'marital_status': '婚姻状态', 'education_level': '教育程度',
    'department': '部门', 'job_role': '岗位', 'work_mode': '工作模式',
    'uses_ai_tools_at_work': '工作中使用 AI 工具'
}


def save(fig, name):
    finish(fig,FIG/name)


def wilson(k, n):
    p = k / n
    d = 1 + 1.96**2/n
    center = (p + 1.96**2/(2*n))/d
    half = 1.96*np.sqrt(p*(1-p)/n + 1.96**2/(4*n*n))/d
    return center-half, center+half


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False,
                         'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    cfg = json.loads((ROOT/'configs/experiment.json').read_text(encoding='utf-8'))
    with np.load(ROOT/cfg['split']['output']) as z:
        idx = z['train']
    raw = pd.read_csv(ROOT/cfg['data']['train'])
    df = raw.iloc[idx].copy()
    del raw
    y = df['attrition'].map(cfg['data']['target_mapping']).astype(int)
    features = [c for c in df if c not in ['id', 'attrition']]
    nums = [c for c in features if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]
    cats = [c for c in features if c not in nums]
    rate = float(y.mean())
    schema = pd.DataFrame([{'feature': c, 'label': LABELS[c], 'dtype': str(df[c].dtype),
                            'type': 'numeric' if c in nums else 'categorical',
                            'unique': df[c].nunique(), 'missing': int(df[c].isna().sum())}
                           for c in features])
    schema.to_csv(OUT/'feature_dictionary.csv', index=False, encoding='utf-8-sig')
    stats = df[nums].describe(percentiles=[.01,.25,.5,.75,.99]).T
    stats['skew'] = df[nums].skew()
    q1,q3 = df[nums].quantile(.25),df[nums].quantile(.75)
    outside = df[nums].lt(q1-1.5*(q3-q1)) | df[nums].gt(q3+1.5*(q3-q1))
    stats['iqr_flag_count'] = outside.sum()
    stats.to_csv(OUT/'numeric_summary.csv',encoding='utf-8-sig')
    correlation = df[nums].corrwith(y).sort_values(key=abs, ascending=False)
    correlation.rename('pearson_with_target').to_csv(OUT/'numeric_target_association.csv',encoding='utf-8-sig')

    cat_records = []
    for c in cats:
        temp = pd.DataFrame({'category':df[c].astype(str), 'target': y})
        groups = temp.groupby('category')['target'].agg(['size','sum','mean'])
        for category, row in groups.iterrows():
            lo,hi=wilson(row['sum'],row['size'])
            cat_records.append({'feature':c,'category':category,'count':int(row['size']),
                                'positive':int(row['sum']),'rate':row['mean'],
                                'ci95_low':lo,'ci95_high':hi})
    cat_table = pd.DataFrame(cat_records)
    cat_table.to_csv(OUT/'categorical_rates.csv',index=False,encoding='utf-8-sig')
    duplicate_features = int(df.duplicated(subset=features).sum())
    conflicting = int(df.groupby(features,dropna=False,observed=True)['attrition'].nunique().gt(1).sum()) if duplicate_features else 0
    checks = {
        'negative_age': int(df['age'].lt(0).sum()),
        'negative_monthly_income':int(df['monthly_income'].lt(0).sum()),
        'company_tenure_exceeds_total_experience':int(df['years_at_company'].gt(df['total_working_years']).sum()),
        'years_since_promotion_exceeds_company_tenure':int(df['years_since_promotion'].gt(df['years_at_company']).sum()),
        'total_experience_exceeds_age':int(df['total_working_years'].gt(df['age']).sum())
    }
    audit = {'scope':'fixed training partition only; no validation or holdout target exploration',
             'rows':len(df),'features':len(features),'numeric_features':len(nums),'categorical_features':len(cats),
             'positive':int(y.sum()),'negative':int((1-y).sum()),'positive_rate':rate,
             'missing_cells':int(df.isna().sum().sum()),'duplicate_feature_rows':duplicate_features,
             'feature_groups_with_conflicting_labels':conflicting,'constant_features':[c for c in features if df[c].nunique()<=1],
             'plausibility_flags':checks,
             'training_indices_sha256':hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest()}
    (OUT/'eda_summary.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')

    fig,ax=plt.subplots(figsize=(6.5,4.2))
    bars=ax.bar(['未离职 No','离职 Yes'],[int((1-y).sum()),int(y.sum())],color=[CLASSES[0],CLASSES[1]])
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2,b.get_height(),f'{int(b.get_height()):,}\n{b.get_height()/len(y):.2%}',ha='center',va='bottom')
    ax.set_ylim(0,max((1-y).sum(),y.sum())*1.22)
    ax.set(title='训练部分的离职标签分布',ylabel='样本数')
    save(fig,'01_target_distribution')

    fig,axes=plt.subplots(5,4,figsize=(16,17))
    for ax,c in zip(axes.flat,nums):
        edges=np.histogram_bin_edges(df[c].to_numpy(),bins=30)
        for value,label,color in [(0,'未离职',CLASSES[0]),(1,'离职',CLASSES[1])]:
            ax.hist(df.loc[y.eq(value),c],bins=edges,density=True,alpha=.55,label=label,color=color)
        ax.set(title=LABELS[c],ylabel='概率密度')
    axes.flat[0].legend()
    fig.suptitle('数值特征的类别条件分布（仅训练部分；每类单独归一化）',fontsize=15,y=1.005)
    fig.tight_layout()
    save(fig,'02_numeric_distributions')

    fig,ax=plt.subplots(figsize=(9,7))
    ordered=correlation.sort_values()
    ax.barh([LABELS[c] for c in ordered.index],ordered,color=[CORRELATION(0.) if v<0 else CORRELATION(1.) for v in ordered])
    ax.axvline(0,color='#444444',lw=.8)
    ax.set(title='数值特征与离职标签的单变量线性关联',xlabel='Pearson 相关系数（不代表因果关系）')
    save(fig,'03_numeric_target_association')

    fig,axes=plt.subplots(4,2,figsize=(15,17))
    for ax,c in zip(axes.flat,cats):
        t=cat_table[cat_table.feature.eq(c)].sort_values('rate')
        ax.barh(t.category,t.rate,color=CLASSES[1],alpha=.75)
        ax.errorbar(t.rate,t.category,xerr=np.vstack([t.rate-t.ci95_low,t.ci95_high-t.rate]),fmt='none',ecolor='#333333',capsize=2)
        ax.axvline(rate,color=CLASSES[1],ls='--',label='训练总体离职率')
        ax.set(title=LABELS[c],xlabel='离职比例（误差线：95% Wilson 区间）',xlim=(0,max(.3,float(t.ci95_high.max())*1.2)))
    for ax in list(axes.flat)[len(cats):]:ax.set_visible(False)
    fig.tight_layout()
    save(fig,'04_categorical_attrition_rates')

    corr=df[nums].corr()
    corr.to_csv(OUT/'numeric_correlation_matrix.csv',encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(12,10))
    im=ax.imshow(corr,vmin=-1,vmax=1,cmap=CORRELATION)
    ax.set_xticks(range(len(nums)),[LABELS[c] for c in nums],rotation=65,ha='right')
    ax.set_yticks(range(len(nums)),[LABELS[c] for c in nums])
    ax.set_title('训练部分数值特征相关矩阵')
    fig.colorbar(im,ax=ax,shrink=.8,label='Pearson r')
    save(fig,'05_numeric_correlation')

    bins_records=[]
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,c in zip(axes.flat,correlation.index[:6]):
        grouped=pd.DataFrame({'bin':pd.qcut(df[c],q=10,duplicates='drop'),'target':y}).groupby('bin',observed=True)['target'].agg(['size','sum','mean'])
        lo,hi=wilson(grouped['sum'].to_numpy(),grouped['size'].to_numpy())
        ax.errorbar(np.arange(len(grouped)),grouped['mean'],yerr=np.vstack([grouped['mean']-lo,hi-grouped['mean']]),fmt='o-',color=CLASSES[1],capsize=3)
        ax.axhline(rate,color=CLASSES[1],ls='--')
        ax.set_xticks(range(len(grouped)),[str(i) for i in grouped.index],rotation=55,ha='right',fontsize=7)
        ax.set(title=LABELS[c],ylabel='离职比例',xlabel='训练数据分位数组')
        for key,row in grouped.iterrows():bins_records.append({'feature':c,'bin':str(key),'count':int(row['size']),'positive':int(row['sum']),'rate':row['mean']})
    fig.tight_layout()
    save(fig,'06_binned_attrition_rates')
    pd.DataFrame(bins_records).to_csv(OUT/'binned_rates.csv',index=False,encoding='utf-8-sig')

    top='\n'.join(f'- {LABELS[c]}（`{c}`）：r = {v:.4f}。' for c,v in correlation.head(6).items())
    flag_lines='\n'.join(f'- `{k}`：{v:,} 条。' for k,v in checks.items())
    category_lines=[]
    for c in cats:
        t=cat_table[cat_table.feature.eq(c)]
        low=t.loc[t.rate.idxmin()];high=t.loc[t.rate.idxmax()]
        category_lines.append(f'- {LABELS[c]}：{low.category} 为 {low.rate:.2%}（n={int(low["count"]):,}），{high.category} 为 {high.rate:.2%}（n={int(high["count"]):,}）。')
    report=f'''# 第二步：训练数据探索分析

## 分析范围

只使用固定训练部分的 **{len(df):,} 条**样本；没有分析调参验证集或最终留出集的特征与标签关系。随机种子为 42。完整原始训练集仍有 699,689 条，不能把本节样本数误写成全量数据数。

## 数据质量与结构

- 输入特征 {len(features)} 个：数值特征 {len(nums)} 个，类别/布尔特征 {len(cats)} 个；id 排除。
- 离职 {int(y.sum()):,} 条（{rate:.2%}），未离职 {int((1-y).sum()):,} 条。始终预测未离职也能获得 {1-rate:.2%} 的准确率，因此不能只报准确率。
- 缺失单元格 {audit['missing_cells']:,} 个，常量特征 {len(audit['constant_features'])} 个。
- 去掉 id 与标签后，重复特征行 {duplicate_features:,} 条，具有冲突标签的相同特征组 {conflicting:,} 组。
- IQR 异常标记是分布描述，不等于脏数据；暂不机械删除或截尾。极值和偏态见 numeric_summary.csv。

## 数值特征的单变量关联

以下按与 0/1 标签的 Pearson 相关系数绝对值排序，仅刻画单变量线性关联，并非模型重要性或因果效应：

{top}

分布图采用每类单独归一化，避免多数类样本更多掩盖类别差异。分位数组图展示前六个关联特征，误差线为 95% Wilson 区间；这是探索性描述，未作多重比较推断。

## 类别特征的描述性差异

以下为各字段观测到的最低/最高类别离职率，不代表控制其他变量后的独立效应：

{chr(10).join(category_lines)}

性别等人口属性仅作数据描述，不据此给出现实人员处置建议；后续解释需要注明合成数据与相关性限制。

## 业务合理性标记

{flag_lines}

这些标记用于识别合成数据中的潜在不一致，不能未经论证直接删除。暂保留原始特征，在后续实验中比较是否有必要增加一致性标记；任何衍生规则只用训练/调参验证数据确定。

## 对后续建模的决定

1. 保留全部 27 个原始特征作为基线，id 不参与；当前无需填补缺失。
2. 线性模型、SVM 与 MLP 对数值特征标准化；类别特征独热编码，布尔值明确转换。所有变换只在相应训练样本拟合。
3. GaussianNB 使用独热类别与标准化数值的基线实现，并解释独热特征并不严格符合高斯假设；不把它与伯努利朴素贝叶斯混称。
4. CatBoost 原生处理类别；LightGBM 使用训练期确定的类别映射，并处理未知类别。
5. 先不默认过采样或使用类别权重；以 ROC-AUC 选择方案，并用 AP、概率损失、校准及阈值指标辅助评价。
6. 当前训练部分{'未发现重复特征行，因此没有因重复记录而修改既定随机划分的证据。' if not duplicate_features else '存在重复特征行；开始模型比较前需进一步核查跨分区重复，再决定是否改为分组划分。'}没有模型结果，不根据 EDA 预言最终最优模型。

## 图表与复现

图表位于 `../artifacts/eda/figures/`，每张同时提供 PNG 与 SVG：

- 01_target_distribution：标签分布。
- 02_numeric_distributions：数值特征分布。
- 03_numeric_target_association：单变量关联。
- 04_categorical_attrition_rates：类别离职率及区间。
- 05_numeric_correlation：相关矩阵。
- 06_binned_attrition_rates：分位数组离职率。

从项目根目录执行 `python scripts/analyze_data.py`。统计明细与审计保存在 `artifacts/eda/`。本阶段未训练模型，也未生成比赛预测文件。
'''
    (ROOT/'docs/数据分析.md').write_text(report,encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)
    print('Top associations:',correlation.head(6).to_dict(),flush=True)
    print('Saved 6 figures in PNG/SVG, tables, audit, and docs/数据分析.md',flush=True)


if __name__=='__main__':main()
