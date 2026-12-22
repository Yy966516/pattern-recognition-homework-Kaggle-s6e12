# 员工离职概率预测（Kaggle Playground Series S6E12）

模式识别与机器学习课程项目。任务：根据员工特征预测离职概率；评价指标：ROC-AUC。仓库展示从数据分析、基础模型比较、特征工程、交叉验证到模型融合和提交文件审计的完整流程。

> 本仓库是课程作业的代码与报告展示。原始比赛数据、模型权重、训练缓存和用户提供的参考笔记不在此公开仓库中；复现训练需从 Kaggle 自行下载数据。

公开仓库地址：<https://github.com/Yy966516/pattern-recognition-homework-Kaggle-s6e12>

## 项目结果摘要

| 版本 | Kaggle 公共榜 AUC | 排名快照 |
|---|---:|---:|
| v001 逻辑回归基线 | 0.83094 | 2051/2124 |
| v002 LightGBM + CatBoost 融合 | 0.83711 | 1441/2126 |
| v007 GLM 初始化 + 浅层 LightGBM 残差 | 0.83798 | 986/2183 |
| v008 多种子、多配置 GLM-LightGBM 池 | 0.83801 | 975 |
| **v009 双视图 RealMLP + v008 排名融合** | **0.83807** | **951/2418** |

v009 将双视图 RealMLP（每视图 8 成员、3 轮）两个视图按对数几率等权平均，再与 v008 按 50/50 做正态分位排名融合。同期补做的 GLM 初始化 XGBoost 未纳入最终提交。v009 的实际 Kaggle 公共榜 AUC 为 0.83807，排名 951/2418。

在方案冻结后，另用 104,954 条最终留出数据对 **v009-dev-refit** 重建版本做了一次独立评估：ROC-AUC 为 **0.83823**（95% CI 0.83518–0.84119），Average Precision 为 **0.54946**，正/负样本为 18,673 / 86,281。v009-dev-refit 不是原 Kaggle v009 提交的同一拟合模型；缺失的 v003/v004/v006 组件在 594,735 条开发数据上按原配置重训，已保存且训练血缘合格的组件沿用。

## 证据口径

- **公共榜**：v001–v009 为实际提交反馈；排名来自不同时间快照，不能作固定参赛集合下的严格排序。
- **内部验证**：用于开发阶段的模型、特征和融合方案筛选，不作为本仓库公开报告中的成绩。
- **最终独立留出**：v009-dev-refit 重建版本；标签只在预测冻结后读取一次，不用于继续调参。
- **v006 OOF**：594,735 条开发集五折产生的基础模型折外预测。
- **v004/v005**：只对融合层做交叉拟合，不能称为完整嵌套交叉验证。
- **解释范围**：SHAP/置换重要性只解释早期 CatBoost 组件，不代表 v009 最终排名融合。
- 本项目所有预测均为本地训练，没有导入第三方公共预测库。

## 报告

- [正式报告 PDF](report/员工离职预测实验报告.pdf)
- [正式报告 Word](report/员工离职预测实验报告.docx)
- [报告源稿 Markdown](report/员工离职预测实验报告_正式稿.md)
- [图表目录](report/figures/)

正式报告以 Kaggle 公共榜展示版本迭代，并新增第 5.6 节报告最终独立留出评估；共 20 页、5 张图、3 张表。图 1 为黑白实验流程图。教学要求来自课程 PDF；本仓库不复制课程 PDF 和参考笔记原文。

## 仓库结构

```text
configs/        划分、模型参数、候选选择规则
scripts/        训练、统计分析、绘图、报告生成、提交校验
docs/           实验设计、各轮记录、绘图规范、截图清单
report/         正式报告、源稿、图表
artifacts/      精选统计表与审计 JSON（不含权重、模型和大型缓存）
submissions/    v001–v009 的元数据与最终 v009 提交文件
artifacts/final_holdout/  v009-dev-refit 冻结配置、指标、预测和独立评估证据
```

## 快速开始

需要 Python 3.11。核心依赖：

```powershell
python -m pip install -r requirements.txt
```

报告生成依赖：

```powershell
python -m pip install -r requirements-report.txt
```

从 Kaggle 下载 `train.csv`、`test.csv`、`sample_submission.csv` 放到仓库根目录。完整运行：

```powershell
python scripts/prepare_experiment.py
python scripts/train_baselines.py
python scripts/report_analysis.py
python scripts/render_report_figures.py
python scripts/build_report_documents.py
python scripts/v9_dev_refit_pipeline.py --check-reuse
python scripts/freeze_v9_dev_refit.py
python scripts/evaluate_v9_dev_refit.py
python scripts/infer_v9_dev_refit.py --check
```

全流程训练耗时较长，且需要历史模型/预测文件。若只检查提交文件完整性：

```powershell
python scripts/audit_all_submissions.py
python scripts/audit_v9.py
```

## 提交审计

最终候选 `submissions/submission_v009.csv`：

- 299,867 行，`id, attrition` 两列，ID 与官方模板顺序一致；
- 所有数值有限且在 `[0, 1]`；
- SHA-256：`3c8b932f9b7d52c1cb7f89b582f6c5b10f5a23a619ce2b8a3261abc956927aaf`；
- v001–v009 的格式、哈希与隔离状态见 `artifacts/report_analysis/submission_audit.csv`。

## 不包含的内容

- 原始 `train.csv`、`test.csv`、`sample_submission.csv`；
- 模型权重（`.joblib`、`.pkl`、`.ubj` 等）；
- 训练/预测缓存（`.npz` 等）和 `tmp/`；
- `references/` 中用户提供的公开笔记文本。

## 尚待补充

- 完整提交历史和 v008 提交行截图（已有 v009 公共榜页面：`docs/ranking_screenshots/02_v009_public_leaderboard_rank951.png`）；
- 个人心得最终确认；
- 姓名、学号与课程要求的最终文件命名；

## AI 使用说明

AI 协助编写训练、统计、绘图和报告生成代码，并协助生成报告草稿。Kaggle 数据下载、实际提交和成绩反馈由学生本人完成；参考笔记作者的分数没有作为本项目成绩。使用本仓库前请由本人理解、核验全部代码、引用与结论。
