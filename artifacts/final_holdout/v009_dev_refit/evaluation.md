# v009-dev-refit 最终独立留出评估

## 结果

评估版本：**v009-dev-refit**（与原 Kaggle v009 明确区分）。  
最终交付键：`version: v009-dev-refit`。  
最终预测文件：`predictions/v009_dev_refit_holdout.csv`。

| 指标 | 数值 |
|---|---:|
| 样本量 | 104,954 |
| 正样本 | 18,673 |
| 负样本 | 86,281 |
| 正类比例 | 17.7916% |
| ROC-AUC | 0.838233 |
| AUC 95% CI | 0.835181–0.841192 |
| Average Precision | 0.549462 |
| 95% CI 方法 | 固定预测、分层 bootstrap 2,000 次、seed 20261222、百分位法 |

最终分数是连续排名融合分数，作为排序评价使用。本评估聚焦 ROC-AUC 与 Average Precision（AP），并给出固定预测、固定种子的 bootstrap 95% 置信区间。原始 Kaggle v009 的公共榜成绩为 AUC 0.83807（951/2418），对应原提交模型；本结果对应 v009-dev-refit 重建版本，两者分别报告。

## 方案与训练血缘

v009-dev-refit 沿用 v009 的融合结构：

```text
v004 meta + v006 五折基础集成
  -> v006
v006 + v007/v008 八模型 GLM-LightGBM 池
  -> v008
v008 + 双视图 RealMLP 池
  -> v009-dev-refit
```

固定权重：

- v006 三个基础模型：glm 0.2、raw_stair 0.3、value_te 0.5；
- v006：v004 0.5、自集成 0.5；
- v008：v006 0.35、八模型池 0.65；
- v009：v008 0.5、RealMLP 池 0.5。

所有层都使用 `normal(x) = ndtri((rankdata(x, method="average") - 0.5) / len(x))`。八模型池和双视图 RealMLP 池在**对数几率空间等权平均**，之后再做正态分位排名融合。

实际训练范围：

| 组件 | 状态 | 实际训练范围 |
|---|---|---|
| v002 LightGBM / CatBoost | 复用 | development，594,735 |
| v003 神经网络 | 重训 | development，594,735 |
| v004 plain / cross CatBoost | 重训 | development，594,735 |
| v004 smooth 神经网络 | 重训 | development，594,735 |
| v004 additive / offset | 重训 | development，594,735 |
| v006 五折 glm / raw_stair / value_te | 重训 | development，594,735 |
| v007 两模型 GLM-LightGBM | 复用 | train，489,782 |
| v008 六模型 GLM-LightGBM | 复用 | train，489,782 |
| v009 双视图 RealMLP | 复用 | train，489,782 |

v009-dev-refit 按原训练范围重构组件：v003/v004/v006 在 594,735 条开发数据上重训，v002/v007/v008/v009 沿用已保存且训练血缘合格的组件。v004 融合层系数采用原始逻辑回归融合的最后拟合值；v006/v008/v009 融合权重冻结。

v007/v008/v009 组件的训练范围与 holdout 隔离。v006 在开发集内部做外层五折和内层目标编码五折；目标编码、折外预测和融合权重均来自开发集，holdout 标签仅用于预测冻结后的最终评分。

与原始 v6/v7 特征构造一致，类别词表由特征值构造；统一推理时将留出特征作为一个无标签批次加入词表，标签仅来自开发集。检查显示低基数类别与训练词表一致；遇到新的数值键时，目标编码回退到训练先验。

## 模型保存与重载检查

- 新训练的 v003/v004/v006 模型全部保存为 joblib；v006 的 5 个外层折模型单独保存；
- 复用的 v002/v007/v008/v009 模型复制到 `models/reused/`；
- v003/v004 的编码器、标准化器、分位点、快照模型均保存；
- v006 的编码映射、群组词表、折内目标编码所需 development 标签、折编号和折内群组统计保存为 `v006_preprocessor.joblib`；
- 统一推理入口为 `scripts/infer_v9_dev_refit.py`。

重载后从原始特征重新生成 holdout 预测，与冻结预测相比：

- 最大分数绝对差：4.37e-05；
- 104,954 个样本中 23 个排名位置发生变化，最大排名位移 3；
- AUC 差异：1.24e-09；
- AP 差异：5.62e-10。

该数值差异主要来自神经网络前向计算的浮点累加以及排名归一化对近邻值的敏感性。冻结预测文件是正式结果；重载检查证明统一入口和保存工件能够复现排序与指标。

## 关键文件

- `frozen_config.json`：冻结配置；
- `predictions/v009_dev_refit_holdout.csv`：最终 holdout 预测及 SHA-256；
- `predictions/v009_dev_refit_holdout.json`：预测元数据；
- `metrics.json` / `metrics.csv`：最终指标；
- `reload_check.json`：重载检查；
- `training_and_timing_manifest.json`：训练范围和耗时；
- `preprocessing_manifest.json`：模型和预处理工件清单；
- `models/`：全部新模型、复用的模型副本和 v006 预处理状态。

## 耗时

核心重训与验证合计约 **36.5 分钟**（不含报告排版和历史文件整理）。主要耗时：

| 步骤 | 约耗时 |
|---|---:|
| v003 训练 | 1.8 分钟 |
| v004 两个 CatBoost | 2.9 分钟 |
| v004 smooth 神经网络 | 15.2 分钟 |
| v004 additive / offset | 0.7 分钟 |
| v006 五折 | 7.0 分钟 |
| 复用组件重载检查 | 2.5 分钟 |
| 统一推理重载检查 | 4.2 分钟 |
| 最终评估脚本 | 1.5 分钟 |

实际会话总时长还包括报告生成、图表复核、文件整理和多次停止点检查。
