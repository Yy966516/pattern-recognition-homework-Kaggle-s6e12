"""Audit the submission and document the final daily candidate."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import finish, VERSIONS, GRAY
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/v005'
metadata=json.loads((ROOT/'submissions/submission_v005.json').read_text())
new=np.load(OUT/'selected_validation.npz');old=np.load(ROOT/'artifacts/v004/selected_validation.npz')
assert all(np.array_equal(new[k],old[k]) for k in ['id','y'])
y=new['y']==1
def placements(p):
    r=rankdata(p)
    return (r[y]-rankdata(p[y]))/(~y).sum(),1-(r[~y]-rankdata(p[~y]))/y.sum()
delta=[a-b for a,b in zip(placements(new['probability']),placements(old['probability']))]
gain=delta[0].mean();se=np.sqrt(sum(d.var(ddof=1)/len(d) for d in delta))
interval=[gain-1.96*se,gain+1.96*se]
sample=pd.read_csv(ROOT/'sample_submission.csv');path=ROOT/'submissions/submission_v005.csv';submission=pd.read_csv(path)
assert submission.shape==(299867,2) and list(submission)==['id','attrition']
assert submission.id.equals(sample.id) and submission.id.is_unique
assert np.isfinite(submission.attrition).all() and submission.attrition.between(0,1).all()
assert hashlib.sha256(path.read_bytes()).hexdigest()==metadata['sha256']
metadata['paired_auc_gain_ci95_conditional_on_predictions']=interval
metadata['probability_min']=float(submission.attrition.min());metadata['probability_max']=float(submission.attrition.max())
metadata['candidate_note']='25% incumbent log odds + 75% expanded stack log odds; independent final holdout not evaluated. Models and meta methods selected on reused development validation.'
path.with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
plt.rcParams['font.family']='Microsoft YaHei'
# English axes avoid font initialization differences in existing figures.
stages=['v001','v002','v003','v004','v005 local']
axs[0].plot(stages[:4],[.83094,.83711,.83753,.83774],'o-',color=GRAY,label='Observed public AUC')
axs[0].set(title='Actual Kaggle results',ylabel='Public ROC-AUC');axs[0].legend()
folds=pd.read_csv(OUT/'folds.csv')
axs[1].bar(folds.fold,folds.gain*10000,color=VERSIONS['v005'])
axs[1].axhline(0,color='gray',lw=.8);axs[1].set(title='Expanded stack vs v004, meta-folds',xlabel='Meta-validation fold',ylabel='AUC gain x 10,000')
for ax in axs:ax.spines[['top','right']].set_visible(False)
finish(fig,OUT/'daily_candidate')

report=f'''# v005 最后一次日提交候选

v004 的真实公共榜 AUC 为 0.83774，用户反馈排名 1038/2126。用户希望冲刺到约 600 名，今天剩一次提交。本轮没有操作 Kaggle 提交。

## 实验与决定

新增两组 XGBoost，最大深度为 3、5，学习率 0.035，在原有调参验证集按 AUC 早停，选定 1927、821 轮。数值和类别使用原始27项特征，排除 id。两模型验证 AUC 分别为 0.837057、0.837011。

新增六种随机种子的单隐藏层 tanh 网络，隐藏层48个单元，固定12轮，平均第6至12轮及不同种子的预测。验证 AUC 为 0.836474。另训练带双特征分箱交互项的正则化逻辑模型，验证 AUC 0.835652。交互模型在220次优化后达到迭代上限，结果作为预算限制下的模型处理。

原有八路预测和新增四路预测一起转换为对数几率，再训练带L2正则化的逻辑融合层。融合层五折分层，固定种子42，每折在其余四折拟合后预测本折。扩展融合折外 AUC 为 0.837543。为了限制最后一次提交受新系数影响，选择 25% 旧融合对数几率加75%扩展融合对数几率，得到 **0.837539**。

本轮还测试了工作模式条件融合、正态分位排名与成对排序损失。对应验证 AUC 为 0.837534、0.837502、0.837507，均未超过选定方案。比较记录见 meta_comparison.json。工作模式条件融合的输入包含模型预测差异与 Onsite/Remote 指示的交互项。成对排序目标使用固定种子抽取25万组离职-未离职对。

## 外部原始数据试验

按比赛介绍提供的链接下载了原始公开数据集 uditjain13/employee-attrition-and-hr-analytics-2026，5000行。原始文件保存在 artifacts/v005/original_dataset_download.tmp，实际为ZIP。

在这5000行上单独拟合CatBoost辅助模型，给比赛数据增加辅助预测、最近邻距离和邻居离职率，随后训练LightGBM。该模型验证 AUC 为0.836360。加入融合后，保守方案验证 AUC 为0.837539288，与不加入时0.837539181仅差约千万分之一。此差别没有实际证据价值，最终提交排除此辅助模型。with_source_* 和 without_source_* 文件保留完整对照。

## 验证边界

v004 的融合层折外 AUC 为0.837489，v005 提高约0.000050。扩展融合的五组中三组提升、两组下降。对固定预测的配对DeLong近似95%增益区间为 [{interval[0]:.7f}, {interval[1]:.7f}]。该区间跨过零，不能宣称统计上确认提升。

这里仅对融合层分折。基础树模型早停、历史方案选择和本轮方法比较仍使用同一调参验证数据，所以这个分数不能称为完全独立测试或完整模型五折交叉验证。最终留出集104,954行继续隔离。重复开发会增加对验证集过拟合的风险，公共榜和本地结果都应如实记录。

本轮无法根据验证提升可靠预测600名对应的公共榜成绩。最后一次提交应理解为有本地证据的小幅改进尝试。当前已知最优线上结果仍是v004。

## 提交与校验

submissions/submission_v005.csv 含299,867条预测，只有id、attrition两列，ID与模板顺序一致、无重复。所有预测有限且在[0,1]，范围 [{metadata['probability_min']:.8f}, {metadata['probability_max']:.8f}]。新基础模型提交阶段用594,735条开发数据重新训练，融合层在全部调参验证预测上拟合。

SHA-256为 {metadata['sha256']}。

![本轮比较图](../artifacts/v005/daily_candidate.png)

## 复现

依赖前面阶段已有预测。以下命令均从项目根目录运行。

```powershell
python scripts/v5_boost.py
python scripts/v5_net.py
python scripts/v5_interactions.py
python scripts/v5_boost.py refit
python scripts/v5_net.py refit
python scripts/v5_interactions.py refit
python scripts/v5_select.py export
python scripts/v5_meta_experiments.py
python scripts/v5_report.py
```

原始数据辅助试验可另跑 scripts/v5_original.py，再跑 scripts/v5_select.py --source，但不用于本次最终文件。重新生成最终候选时应使用不带 --source 的导出命令。所有脚本与配置文件的本轮摘要见 manifest.json。
'''
(ROOT/'docs/v005最后一次日提交.md').write_text(report,encoding='utf-8')
manifest=dict(script_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'scripts').glob('v5*.py')},
              files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.npz')},
              original_dataset_sha256=hashlib.sha256((OUT/'original_dataset_download.tmp').read_bytes()).hexdigest())
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('PASS final CSV audit, matching IDs, finite probabilities, SHA-256')
print('AUC gain',gain,'conditional 95% interval',interval)
print('Report and plot saved')
