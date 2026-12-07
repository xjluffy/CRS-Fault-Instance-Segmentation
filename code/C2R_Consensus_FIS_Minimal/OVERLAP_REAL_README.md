# hard0125：真实点云重叠分块推理与整合

推理程序为 `predict_overlap_real.py`，完整可视化程序为 `visualize_stitched_real.py`。直接复用 hard0125 的第50轮最佳模型和现有关系图推理，块内 PCA 沿用15°/4体素；不重新训练。输入只来自指定的 PCD 点，不用地震振幅或断层属性值替代前景。

## 本次结果

| 数据 | 输入范围 XYZ | 原始前景点 | 128³块数 | 块内实例数合计 | 最终全局实例数 | 未分配点 |
|---|---|---:|---:|---:|---:|---:|
| f3d.pcd | 512×384×128 | 618,219 | 20 | 316 | 127 | 348 |
| earthquake_A2_z50.pcd | 201×831×50 | 342,647 | 18 | 200 | 87 | 270 |

两份输入均为整数格点，且没有重复点。数组采用 `[Z,Y,X]`，输出 PCD 恢复原始 XYZ 和原始点顺序。A2 的完整范围是本次提供的 z50 点云，即 Z=0–49。所有前景均保留；未分配点的标签为0，图中显示为灰色。

## 分块与标签整合

默认重叠宽度为32体素，步长为96。末块起点向数据末端对齐，以覆盖边界，因而个别相邻块的实际重叠会大于32；不足128的轴在高索引端补零。每块保存实际起点、有效尺寸、二值输入与 PCA 前后预测。

不同块的实例编号互相独立。程序对所有空间上重叠的块，在共同坐标域内统计实例交集与大小，计算重叠域 IoU，并使用 Hungarian 一对一匹配。默认只接受 IoU≥0.50、共同体素数≥32的实例对应。满足条件的不同块编号被归入同一全局实例，最终统一重编号。因此，同一断层在两块中分别编号为7、19时，可以恢复为同一个全局编号。

共享一个点并不足以保证两个完整实例相同。为降低交叉误合并风险，匹配必须满足上述重叠条件；传递合并还不得将同一块中的两个不同实例间接归为一组。其代价是部分分裂或一对多对应仍会保留为碎片。这个约束可以避免仅凭一处交叉点把多条断层连在一起，但不保证实例归属正确。

合并之后，同一前景体素若仍收到多个不同全局编号，优先选正编号，再采用距分块边界更远的预测；只在确实分块的轴上计算边界距离，相同距离按块次序确定。所有预测均为0的位置保持未分配。F3D 与 A2 的重叠前景分别为350,121、204,378个，其中有45,790、11,140个仍存在跨块编号分歧，并按上述规则确定最终归属。因此本次整合解决的是块间编号对应和覆盖问题，仍存在局部碎片及归属冲突，没有人工参考标签，不能报告分割精度。

## 可视化与地震背景

F3D 使用同目录的 `gxl.dat`，原始存储尺寸为 `[X,Y,Z]=[512,384,128]`，转换为 `[Z,Y,X]` 后与点云对齐。三维纹理在背侧和底侧的边界相接，不留缝隙；二维使用真实的 XY、YZ、XZ 切片，振幅与标签取同一位置。点云位置在 `fpx.dat` 中均对应值1，支持其与原生格点坐标的一致性，不执行额外轴翻转。

按用户要求，A2 不添加地震背景，也不将 `cube_A2_fault.bin` 当作地震振幅。两套结果都输出全量前景的三维图、正交切片及离线交互 HTML。F3D的绘图X、Y、Z分别标为`xline`、`inline`、`timeline`，与其512×384×128的跨线/测线/垂向尺寸对应；A2缺少测线头信息，采用同样的点云绘图命名约定，不将此约定视为已验证的测线头映射。坐标保留采样/道索引，不推定物理采样间距。二维面板依次为`Time slice`、`Xline section`、`Inline section`。颜色表示全局实例编号，仅凭颜色接近不能推断地质归属。详见[坐标轴命名与重绘说明](./SEISMIC_AXIS_NAMES_20261009.md)。

## VS Code 终端运行

二维断层线默认使用1体素半径的轻微显示扩展，PDF、PNG与HTML采用同一规则；新增显示位置取最近原前景点的颜色，原有前景位置的标签保持不变。该操作不写入实例标签体，也不改变三维视图。HTML悬浮提示仍报告原始体素的实例编号。参数位于`visualize_stitched_real.py`的`SLICE_LINE_RADIUS`；共享绘图函数对其他数据默认不加粗。

```powershell
conda activate fault3p
cd "D:\断层\地震处理实例分割\code\C2R_Consensus_FIS_Minimal"
python -u .\predict_overlap_real.py
python -u .\visualize_stitched_real.py
```

检查分块、标签变化和合并边界条件：

```powershell
python .\predict_overlap_real.py --self-test
```

只准备二值分块：

```powershell
python -u .\predict_overlap_real.py --prepare-only
```

已有块预测时，重新整合并绘图（会更新该输出目录中的全局标签和报告）：

```powershell
python -u .\predict_overlap_real.py --stitch-only --match-iou 0.50 --min-shared 32
python -u .\visualize_stitched_real.py
```

改变重叠宽度需使用新的输出目录，以避免混用旧分块：

```powershell
python -u .\predict_overlap_real.py --overlap 48 --output "D:\断层\地震处理实例分割\net_result\C2R_Consensus_FIS_Minimal\runs\hard0125\overlap_real_48"
python -u .\visualize_stitched_real.py --results "D:\断层\地震处理实例分割\net_result\C2R_Consensus_FIS_Minimal\runs\hard0125\overlap_real_48"
```

## 文件位置

默认结果：`net_result/C2R_Consensus_FIS_Minimal/runs/hard0125/overlap_real_20261009/`。

每个数据子目录包含：

- `manifest.json`：坐标、分块起点、模型与来源哈希、推理配置。
- `binary.npy`、`blocks/0000/binary.npy`：完整二值体和128³二值分块。
- `blocks/*/pre_pca.npy`、`post_pca.npy`、`metadata.json`：各块预测与来源记录。
- `labels.npy`：完整数据的全局实例标签，int32、`[Z,Y,X]`。
- `coverage.npy`：每个前景体素被多少块覆盖。
- `point_labels.npy`：与输入 PCD 原始行顺序一致的实例编号。
- `*_instances.pcd`：原始 XYZ 加 uint32 `label` 字段；0表示未分配。
- `stitch_report.json`：全部匹配、接受或拒绝原因、块内到全局编号映射及冲突数。
- `full_3d.png`、`full_instances.png`、`full_instances.html`：大幅三维图、三维与切片对照、交互图。
- `visualization_metadata.json`：全量点数、切片位置和背景来源。

总目录的 `index.html` 可浏览两套结果。PDF 位于 `output/pdf/hard0125_f3d_overlap_full.pdf` 和 `output/pdf/hard0125_A2_overlap_full.pdf`。原输入、模型和既有实验结果均不修改。
