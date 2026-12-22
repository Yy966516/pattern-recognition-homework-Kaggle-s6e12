"""Legacy v006-stage draft builder; kept for provenance only.

The final report is built by build_report_documents.py from
report/员工离职预测实验报告_正式稿.md.  Do not treat this script's output as the
current deliverable.
"""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];A=ROOT/'artifacts/report_analysis';OUT=ROOT/'report';OUT.mkdir(exist_ok=True)

def figure(number,filename,title,note):
    path=OUT/'figures'/filename
    if not path.is_file():raise FileNotFoundError(f'Render report figures first: {path}')
    return f'![图{number} {title}](figures/{filename})\n\n**图{number} {title}。** {note}'
def table(df,columns):
    header='| '+' | '.join(columns.values())+' |\n| '+' | '.join(['---']*len(columns))+' |'
    rows=[]
    for _,r in df.iterrows():
        values=[]
        for c in columns:
            v=r[c]
            values.append('待补' if pd.isna(v) else f'{v:.6f}' if isinstance(v,float) else str(v))
        rows.append('| '+' | '.join(values)+' |')
    return header+'\n'+'\n'.join(rows)
def main():
    common=pd.read_csv(A/'version_metrics_common_validation.csv');baseline=pd.read_csv(ROOT/'artifacts/baselines/metrics.csv')
    ablation=pd.read_csv(A/'controlled_ablation.csv');thresholds=pd.read_csv(A/'threshold_tradeoffs.csv')
    shap=pd.read_csv(A/'catboost_shap_global.csv');perm=pd.read_csv(A/'catboost_permutation_importance.csv')
    groups=pd.read_csv(A/'subgroup_metrics.csv');cv=pd.read_csv(ROOT/'artifacts/v006/metrics.csv')
    report=f'''# 基于分类模型比较与集成学习的员工离职概率预测研究

模式识别与机器学习课程实验报告内容初稿

姓名与学号待补。当前线上最佳公共ROC-AUC为0.83774，曾报告名次为1038/2126。v006尚未提交，最终方案和独立留出评估待完成。本稿已整合八张统一配色的实验图，图中开发验证结果与真实公共榜成绩分别标明。

## 摘要

员工离职预测可作为二分类与概率排序任务，用于学习特征表示、模型训练、评价和集成方法。本实验基于Kaggle Playground Series S6E12的合成员工数据，对高斯朴素贝叶斯、逻辑回归、支持向量机、神经网络及梯度提升树进行比较，并研究目标编码、阶梯特征与预测融合。原始训练数据含699,689条记录、27个预测特征，测试数据含299,867条记录。实验首先保留独立留出部分，在开发数据内进行训练、调参及交叉验证，以ROC-AUC为主要指标，辅以Average Precision、Log Loss、Brier分数、阈值分类结果及解释分析。基础阶段在共同20,000条训练样本上，逻辑回归的验证AUC为0.830400。后续扩大样本并融合不同模型，真实公共榜成绩达到0.83774。最新候选在原调参验证共同样本上的AUC为0.837616，公共榜表现仍待核实。特征对照表明，复杂编码的收益并不稳定，模型增益应结合样本规模、验证方式和不确定性判断。

关键词为员工离职预测、二分类、ROC-AUC、目标编码、交叉验证、集成学习。

## 一、实验目的

本实验建立从数据检查、特征表示、模型训练到竞赛预测文件输出的可复现流程。通过共同训练样本的基础模型比较，理解贝叶斯条件独立假设、线性决策边界、核方法和多层感知机的差异。通过梯度提升树和神经网络集成，研究非线性表示与模型互补的作用。通过交叉验证、防泄漏编码、错误分析与概率评价，学习如何区分验证收益、公共榜结果和独立测试证据。

研究问题分为三个层面。第一，不同模型在同样本训练条件下有何差异。第二，扩大样本、改变特征处理和融合是否能提高预测排序。第三，提升是否稳定，以及预测数值和分类阈值应如何解释。

总体实验流程见图1。当前已完成开发阶段实验与分析，独立留出评价安排在最终方案固定后执行。

{figure(1,'01_experiment_flow.png','实验流程与当前进度','流程包括数据划分、基础模型比较、集成改进、公共榜反馈与解释分析；图中“独立留出评价”为待完成步骤。')}

## 二、实验原理

### 2.1 二分类、概率与排序评价

将离职标签Yes编码为1，No编码为0，模型输出离职分数。ROC-AUC可理解为随机抽取一个正样本和一个负样本时，正样本分数高于负样本的概率，平分计入一半。AUC依赖样本排序，严格单调变换保持排序和AUC。Precision与Recall取决于分类阈值，调整阈值不会使原始连续分数的AUC自动提高。

本实验将Average Precision记为AP，按召回率增量对精确率加权，使用scikit-learn的average_precision_score实现。它与梯形积分的PR-AUC口径不同。Log Loss惩罚错误且过度自信的概率，Brier分数为预测概率与0/1标签差值平方的均值。排序融合虽然可输出[0,1]数值，但这些数值的概率校准含义需要另行检验。

### 2.2 基础分类器

高斯朴素贝叶斯用各类别先验和条件特征分布计算后验，并假设给定类别后特征条件独立。此处实现为GaussianNB，独热类别特征不严格服从高斯分布，因此该模型作为带假设局限的基线。它与课堂伯努利朴素贝叶斯文本实验的分布假设不同。

逻辑回归以特征线性组合的Sigmoid值表示离职概率，并用L2惩罚控制系数。SVM通过最大间隔思想建立分类边界，本实验采用RBF核刻画非线性，C与gamma决定间隔惩罚及核尺度。SVM训练期内部拟合概率，外部验证标签不用于概率拟合。

MLP由多个线性变换与非线性激活组成，通过反向传播优化二元分类损失。学习率、隐藏层规模、正则化和训练轮数共同影响拟合。最初MLP先在20,000条子样本内部拆分18,000/2,000条选择轮数，再使用完整子样本重训，不用外部验证标签选择该轮数。后续网络还比较了不同激活函数、数值表示和随机种子平均。

### 2.3 梯度提升、目标编码与阶梯特征

LightGBM、CatBoost和XGBoost通过逐步增加树模型优化目标函数，可以学习变量间非线性及交互。复杂度和训练轮数需要与样本量、学习率和正则化共同控制。不同实现的训练时间和类别处理方式不同。

目标编码将某个取值映射到平滑后的离职比例。对于类别或离散数值v，编码形式为该取值的正样本数加m倍训练先验，再除以该取值样本数加m。本轮完整交叉验证用m=100。训练数据的编码在内部交叉拟合生成，外层验证和测试只使用外层训练统计，避免样本自身标签泄漏。

阶梯特征将数值拆为整数部分和小数部分，帮助浅树表达合成数据可能具有的取值规律。群组偏差特征计算样本评分相对部门与职级组合中位数的偏差，中位数仅在相应训练部分拟合。这些处理是否有用以实际对照为准。

### 2.4 预测融合与交叉验证

概率平均直接加权各模型输出。排名融合先把预测转为百分位或正态分位，再组合排序，可以减弱不同模型概率尺度的影响。Stacking以基础预测作为新的特征训练融合层。本实验融合层主要采用带L2正则化的逻辑回归，对数几率输入先截断以避免无穷值。

仅对融合层分折并不意味着基础模型全部经过独立五折检验。v006进一步在594,735条开发数据内做五折基础训练，每条开发记录的折外预测来自未见过该行标签的基础模型。已固定基础预测上的权重选择诊断仍不等同于每次重新训练全部流程的完整嵌套交叉验证。

## 三、实验内容

### 3.1 数据来源与结构

数据来自Kaggle Predicting Employee Attrition，比赛将其描述为参考Employee Attrition & HR Analytics 2026生成的合成数据[1–2]。train.csv含699,689行、29列，包含id、27项输入特征和目标attrition。test.csv含299,867行、28列，没有公开目标。sample_submission.csv含id和attrition两列，决定提交格式与顺序。

输入包括年龄、职级、收入、工龄、通勤、加班、培训、倦怠与投入度等20项数值特征，以及性别、婚姻、教育、部门、岗位、工作模式和AI工具使用等7项类别或布尔特征。id不参与预测。训练数据的离职比例约17.79%，单独报准确率容易被多数类影响。

### 3.2 环境与数据质量

实际环境使用Windows、本机约32GB内存和Python 3.11。NumPy、pandas、scikit-learn、CatBoost、LightGBM、XGBoost等具体版本由requirements.txt及各阶段记录管理。本轮未依赖GPU。不同阶段CPU线程数不同，耗时是本机实际运行记录，不能作为算法复杂度的严格比较。

训练部分489,782条未见空白缺失单元格、常量特征或重复特征行。检查发现1,428条在职年限超过总工作年限，617条距晋升年限超过在职年限。考虑数据由合成生成，原始基线暂保留这些记录，未以IQR规则机械删除极值。

图2展示训练部分的标签分布、倦怠评分分布与工作模式离职比例。未离职样本占多数；倦怠评分与标签之间存在分布差异，不同工作模式的观测离职率也有差异。这些现象用于提出建模问题，不构成因果结论。

{figure(2,'02_data_overview.png','固定训练部分的数据概况','(a) 标签数量与比例；(b) 各类别单独归一化的倦怠评分概率密度；(c) 工作模式离职比例，误差线为95% Wilson区间，虚线为训练总体离职比例。仅使用489,782条训练记录。')}

## 四、实验步骤

### 4.1 数据划分

最初固定随机种子42并按标签分层划分。训练部分489,782行，调参验证104,953行，最终留出104,954行。前两部分合成开发数据594,735行。划分行索引、源文件SHA-256和标签比例均保存。当前最终留出尚未用于模型评估，最终方案确定后再补该项证据。

基础阶段从训练部分抽取固定20,000条分层样本，各基础模型共用同一训练与验证样本。提升阶段主要使用完整489,782行，早停与参数比较在原调参验证部分进行。较多阶段重复使用该验证数据，指标会受到方案选择影响。

v006在开发部分做五折分层训练，外层种子62026，目标编码内部再做五折。固定树轮数，不依外层验证早停。数值标准化、类别编码及群组统计均在对应训练部分拟合。

### 4.2 实验顺序

首先运行四种基础分类器。其次扩大样本，比较样条逻辑回归、LightGBM和CatBoost。随后加入多种神经网络、XGBoost、加性逻辑模型和残差修正，比较概率、排名及逻辑回归融合。最后研究完整基础模型交叉验证及目标编码，并保留失败尝试。

每版CSV先检查行数、列名、ID唯一性与顺序、概率范围和有限性，另存文件摘要。Kaggle分数与名次由实际提交反馈记录，公共榜与本地指标分列。

## 五、实验结果

### 5.1 共同20,000条训练样本的基础比较

{table(baseline,{'model':'模型','roc_auc':'验证AUC','average_precision':'AP','train_seconds':'训练秒','validation_prediction_seconds':'预测秒'})}

该设置下逻辑回归最佳。MLP选定7轮，尚未系统搜索网络结构。RBF SVM的训练约80.9秒、验证预测约74.5秒，明显高于其他基线。此结果仅支持本次参数和训练规模下的结论，不能推广为算法的普遍排序。

{figure(3,'03_baseline_comparison.png','共同训练样本上的基础模型比较','(a) ROC-AUC；(b) Average Precision；(c) 本机实际训练耗时。四种模型共用20,000条训练记录和104,953条验证记录。MLP耗时包含内部轮数选择及重训，SVM耗时包含内部概率拟合。')}

### 5.2 版本迭代与公共榜

{table(common,{'version':'版本','roc_auc':'同一历史验证AUC','public_auc':'真实公共榜AUC','public_rank':'已知提交名次'})}

v001到后续版本的变化同时包含样本量、模型、特征和融合变化，属于开发历程，不能当作单因素消融。v004和v005的公共榜显示同为0.83774。v005虽有小幅本地增益，未在公共榜显示精度上体现。v006为待提交候选。

v003与v006的保存数组含排序或排名组合，需要按各自概率分布锚点映射后才计算概率损失。原始连续排序本身用于AUC。这里未把正态分位分数直接当作[0,1]概率。

{figure(4,'05_version_progression.png','版本迭代的公共榜成绩与本地验证结果','(a) v001—v005实际公共榜ROC-AUC；(b) v001—v006在共同历史验证样本上的ROC-AUC。v006尚无公共榜成绩，未绘制估计值。两幅子图的纵轴范围不同，版本演进同时涉及训练规模、特征与模型变化。')}

### 5.3 完整基础模型交叉验证

{table(cv,{'model':'基础模型','outer_oof_auc':'开发集五折OOF AUC','log_loss':'Log Loss'})}

三模型以20%、30%、50%权重组合后的开发集OOF AUC为0.835659。原调参验证共同样本上，新五折集成单独为0.837219，v004为0.837489，二者按固定50/50正态分位排名组合后为0.837616。这表明较弱单模型也可能提供互补排序。整个开发集与原验证子集的数据范围不同，不能直接比较0.835659与0.837616的大小来判断训练失败或成功。

### 5.4 固定条件的特征对照

另固定100,000条训练样本、相同验证集、相同随机种子和LightGBM参数，只逐步增加特征处理。训练轮数650、叶子数15、学习率0.035等均固定。

{table(ablation,{'variant':'处理方式','train_rows':'训练样本','features':'特征数','roc_auc':'验证AUC','average_precision':'AP','log_loss':'Log Loss'})}

阶梯特征带来约0.000114的AUC增加，再加目标编码相对阶梯版下降约0.000044。该负结果说明目标编码的效果取决于样本量、特征和参数。在v006另外一组固定流程中，加入编码的模型高于原阶梯模型，但两类树参数并非完全一致，因此不能只把全部差异归因于编码。

{figure(5,'04_ablation_cross_validation.png','受控特征消融与基础模型交叉验证','(a) 相同100,000条训练样本、相同LightGBM参数下的特征对照，验证样本104,953条；(b) 594,735条开发数据上的基础模型五折折外结果与融合结果。两幅子图的训练与评价范围不同，右图各基础模型参数也不同，不能跨图直接归因。')}

### 5.5 开发验证集上的ROC与PR曲线

图6比较基础版本v001、已有最佳公共榜版本v004与最新候选v006在共同历史验证样本上的排序表现。v004与v006曲线接近，微小指标差异不足以证明线上或独立留出集的稳定提升。PR曲线另展示类别不平衡条件下精确率与召回率的关系，图例中的AP采用前述平均精确率口径。

{figure(6,'06_validation_roc_pr.png','共同历史验证集上的ROC与Precision–Recall曲线','(a) ROC曲线，灰色虚线表示随机排序；(b) PR曲线，水平虚线表示验证集离职比例。三版本均评价104,953条共同验证记录；这些记录已反复参与开发，图中结果不属于最终独立留出评估。')}

### 5.6 阈值、校准与错误案例

为避免在同一批样本上选阈值又报告阈值效果，将历史验证集再分成52,476条阈值选择样本和52,477条阈值评价样本。模型版本选择早已使用过历史验证数据，因此这仍是开发分析。

{table(thresholds,{'version':'版本','rule':'阈值规则','threshold':'阈值','precision':'Precision','recall':'Recall','f1':'F1'})}

v004默认阈值0.5的召回率约32.29%。在另一半数据选出的阈值约0.2663，使评价部分召回率升至64.07%，精确率降至46.47%。这体现漏判和误报的权衡，与ROC-AUC的排序评价不同。业务成本未知，因此不宣称F1最佳阈值就是实际最优管理阈值。

{figure(7,'07_threshold_calibration.png','分类阈值权衡与预测分数校准','(a) 默认阈值0.5与在另一半验证数据上选择的F1阈值所对应的Precision、Recall、F1，评价样本52,477条；(b) 完整历史验证集上的10个等频分箱，比较平均预测分数与实际离职比例。v006使用经排名映射的分数，不能仅凭映射认定概率已校准。')}

错误案例表保留高分未离职和低分离职各类模拟记录。单个错误不能作为现实离职原因的证据，且样本并不代表真实员工。

### 5.7 模型解释

选择使用489,782条训练数据拟合的CatBoost组件，对固定分层抽取2,000条历史验证记录计算原生Tree SHAP。检查每行SHAP贡献之和与模型原始对数几率相符。平均绝对SHAP前六项如下。

{table(shap.head(6),{'feature':'特征','mean_absolute_shap':'平均绝对SHAP贡献'})}

另在固定12,000条验证抽样上，对每个特征进行两次随机置换，计算AUC下降。前六项如下。

{table(perm.head(6),{'feature':'特征','mean_auc_drop':'平均置换AUC下降','repeat1':'第一次','repeat2':'第二次'})}

两种方法都把倦怠、投入度及管理者支持排在较前位置。SHAP单位为对数几率，平均绝对值表达贡献幅度，不表示提升或降低离职的方向。置换重要性可能受特征相关影响。该解释针对CatBoost组件，最终多模型排名融合尚不能直接继承其解释。

{figure(8,'08_catboost_explanations.png','CatBoost组件的SHAP与置换重要性分析','(a) 前12项特征的平均绝对SHAP贡献；(b) 重要数值特征的SHAP贡献分布，蓝色到红色表示特征值分位数由低到高；(c) 前12项特征的平均置换AUC下降量。SHAP使用2,000条分层验证抽样，置换使用12,000条验证抽样、每项重复两次。解释对象为仅在489,782条训练记录上拟合的CatBoost组件。')}

## 六、实验分析

### 6.1 从基础模型到集成的收益来源

前期收益来自训练规模扩大和非线性树模型。后期模型的预测高度相关，进一步增加相似模型带来的收益下降。v003引入不同表示的神经网络后获得公共榜增益，说明互补性比简单增加模型数量更重要。v005本地小增益未转化为可见公共榜变化，提示需要更严格区分探索性结果与稳定证据。

### 6.2 分类不平衡与分组差异

离职比例约17.79%，默认阈值下高准确率可能伴随较低召回。工作模式子组的离职比例和AUC也有差异。v004在Onsite子组AUC约0.82181，在Remote约0.83867，不能据此认为某个工作模式导致离职。模型的预测关联、群体基础比例和真实因果作用属于不同问题。

### 6.3 泛化评价与局限

公共榜只覆盖隐藏测试的一部分，反复根据公共分数选择方案也有过拟合风险。本地历史验证数据经过多次早停、选模型及融合试验，其指标可能偏乐观。v006改为基础模型五折OOF后，能够评价更大范围的开发数据，但最终与v004融合的比较仍依赖历史验证。最终留出评估未完成，是当前报告的重要缺项。

数据具有合成分布，存在少量年限字段不一致，现实业务中还需考察时间漂移、干预成本、公平性和数据权限。目标编码、分位数或群组统计均依赖训练分布，不能保证迁移到新企业后保持效果。排名融合的输出即使保留了原概率值集合，也不代表每个人的数值已经校准。

部分样条与加性模型达到预设优化迭代上限，应作为受预算限制的候选，不能称为充分优化的算法上限。不同实验训练规模、线程和模型成本不一致，耗时比较仅反映当时本机运行条件。

## 七、个人心得

本节暂留给学生本人审阅补充。可围绕对数据泄漏、AUC与阈值、模型假设、负结果及AI辅助实验的理解写作，不预设未经本人确认的学习经历。

## 参考资料

[1] Kaggle. Predicting Employee Attrition, Playground Series S6E12. https://www.kaggle.com/competitions/playground-series-s6e12

[2] uditjain13. Employee Attrition & HR Analytics 2026. https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026

[3] Pedregosa F, et al. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 2011, 12:2825–2830.

[4] Ke G, et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS, 2017.

[5] Prokhorenkova L, et al. CatBoost: unbiased boosting with categorical features. NeurIPS, 2018.

[6] Chen T, Guestrin C. XGBoost: A Scalable Tree Boosting System. KDD, 2016.

[7] Lundberg S M, Lee S I. A Unified Approach to Interpreting Model Predictions. NeurIPS, 2017.

[8] jakiduy. S6E12 0.837 to Top 100 FE Stack Explained. 用户提供的多版本笔记，原文与文件摘要保存在references/v006。

[9] sameershaikh27等公共排名融合笔记，以及Nina + Part 4和Extrapolate only consistent rank shifts。用户提供的原文保存在references。其公开模型成绩均未作为本项目成绩，最终文件没有直接引入第三方预测。

## AI辅助与可复现说明

本项目由AI协助编写训练、统计和绘图代码，执行本地实验并整理报告初稿。竞赛数据由学生账号下载，网站提交及成绩反馈由学生完成。训练输出、参数、预测文件和脚本保存在本地，学生需理解并审核模型、结论和引用。八张实验图已按统一配色和版式整合入正文。本文尚待最终线上成绩、独立留出评估、姓名学号及个人心得确认后定稿。
'''
    (OUT/'员工离职预测实验报告_内容初稿.md').write_text(report,encoding='utf-8')
    print('Draft saved',len(report),'characters')
    print('Report tables',len(list(A.glob('*.csv'))),'CSV files')

if __name__=='__main__':main()
