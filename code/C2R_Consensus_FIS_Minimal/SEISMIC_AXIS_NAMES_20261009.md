# 地震坐标轴命名与重绘说明

## 命名规则

按用户要求，图中的坐标名称使用`xline`、`inline`和`timeline`。其中xline表示crossline（跨线）方向，inline表示测线方向，timeline表示垂向时间采样方向。当前文件不提供可用于转换的时间采样间隔和测线起始编号，因此数值仍为从0开始的格点索引：timeline标注`(sample)`，inline和xline标注`(index)`，不使用毫秒单位。

| 可视化数据 | 程序绘图X | 程序绘图Y | 程序绘图Z | 对应二维面板顺序 |
|---|---|---|---|---|
| 合成体：所有测试方法、人工参考、hard0125示例 | timeline | inline | xline | Xline section / Time slice / Inline section |
| F3D完整点云 | xline | inline | timeline | Time slice / Xline section / Inline section |
| A2完整点云 | xline | inline | timeline | Time slice / Xline section / Inline section |

合成体直接沿用原始数组，无轴转置。原始FaultSeg3D数据采用`[n3,n2,n1]`存储，n1是最后一维的垂向/时间采样轴；当前渲染器把数组最后一维绘制为X，因此X对应timeline。依据为[作者公开数据读取代码](https://github.com/xinwucwp/faultSeg/blob/master/utils.py)的轴序说明，以及本项目`code/data_preparation.py`中`seis[:,:,k]`的时间切片用法。

F3D的PCD坐标为X、Y、Z=512、384、128维，对应跨线、测线和垂向；`gxl.dat`原始存储为`[512,384,128]`，仅在纹理读取时转换为渲染数组`[Z,Y,X]`。A2没有可验证的测线头或轴含义元数据，采用与F3D一致的点云绘图约定；其轴名是展示约定，不是从真实测线头恢复的编号或物理距离。

严格核心五类点对图直接投影原始数组的三个维度，而不是主渲染器的X、Y、Z顺序，因此其三轴依次标为xline、inline、timeline，时间维仍是原始最后一维。

## 程序和输出

已修改`visualize_seismic_instances.py`（共用静态/交互渲染）、`visualize_seismic_test_batch.py`（批量输出元数据）、`visualize_stitched_real.py`（完整真实数据）和`output/pdf/Strict_Core_Five_Pair_Example.py`（点对示意图）。修改覆盖三维轴名、二维轴名、切片标题及HTML悬浮提示。内部XYZ参数和数组索引继续保留，便于与原始数据对应。

本次重绘范围为2026-10-09生成的10组×20个合成测试结果、hard0125的4个同日示例目录、F3D和A2完整结果，以及五类点对示意图。PNG、PDF和HTML均重新由程序生成；合成200页PDF合辑及单例导出PDF同步更新。之前日期的可视化目录不在本次范围内。

修改不改变前景、实例分区、体素坐标、模型检查点或推理/拼接配置。分割可视化继续显示全部原始前景点，三张纹理面相接且无间隙。A2仍不使用地震纹理。

## 重新运行

在项目根目录的VS Code终端执行：

```powershell
conda activate fault3p
python -u .\code\C2R_Consensus_FIS_Minimal\visualize_seismic_test_batch.py --workers 3
python -u .\code\C2R_Consensus_FIS_Minimal\visualize_stitched_real.py
python -u .\code\C2R_Consensus_FIS_Minimal\visualize_seismic_instances.py --sample-id syn_0200 --split test
```

批量程序根据程序和数据来源哈希判断是否已生成当前版本，重复运行会复用已完成条目。不要为替换轴名重新运行训练或真实数据分块推理。

## 完成与核验

200个批量条目已全部完成，无缺失、无未解决失败。逐条核对源文件哈希、全部前景点坐标、实例分区、地震切片数组、轴名、交互提示和PDF字体嵌入，通过后重建200页PDF合辑。F3D与A2核对原始点云及保存的拼接标签，全部通过；4个单例导出PDF已与其新生成源文件逐字节核对。五类点对及其颜色映射保持一致，示意图仍为单栏矢量PDF。

程序与原说明备份保存在`backups/seismic_axis_names_20261009_144439`；点对图的修改前程序与PDF也保存在该目录。批量核验记录为`net_result/seismic_test_visualizations_20261009/validation_report.json`，真实数据核验记录位于`net_result/C2R_Consensus_FIS_Minimal/runs/hard0125/overlap_real_20261009/validation_report.json`。
