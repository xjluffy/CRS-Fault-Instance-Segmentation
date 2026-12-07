# 地震纹理与断层实例叠加可视化

程序：`visualize_seismic_instances.py`。复用已有程序的实例着色和PCA前后颜色对应，读取已保存的 `volumes.npz`，显示原始输入中的全部断层前景点。默认先处理 `hard0125` 的测试样本 `syn_0200`。

## 已试绘的结果

本次使用已保存的第50轮结果，PCA参数为15°/4体素。实例数由PCA前7个变为PCA后5个，两个三维视图均显示全部156,797个输入前景点，包括312个未分配前景点，不进行抽样。

三维地震纹理放在当前视角的背侧及底侧，避免切面挡住断层点云。XY纹理取真实Z=127切片，XZ取Y=127切片，YZ取X=0切片；显示面位于相同的体数据边界，三张切面在边缘相接，不留缝隙。纹理透明度默认为0.35。二维面板依次为XY、YZ、XZ，将地震切片与同位置的实例标签叠加，默认取X=Y=Z=0，不使用全体断层投影。

## 数据编号与轴序

| 模型样本 | 原始地震体 |
|---|---|
| `syn_0000`—`syn_0199` | `data/train/seis/0.dat`—`199.dat` |
| 论文验证集 `syn_0180`—`syn_0199` | `data/train/seis/180.dat`—`199.dat` |
| 论文测试集 `syn_0200`—`syn_0219` | `data/validation/seis/0.dat`—`19.dat` |

原始目录的train/validation名称与论文重新划分后的训练/验证/测试名称不同。当前两条映射分支均已逐体素核验：`syn_0180`对应`train/seis/180.dat`，`syn_0200`对应`validation/seis/0.dat`。程序对每个待绘样本均检查同名原始fault体与预测输入的前景是否完全一致；不一致时停止，不猜测对应关系。

所有文件为128³、C-order、float32。沿用旧程序的数组约定`[Z,Y,X]`，X对应数组第2轴，Y对应第1轴，Z对应第0轴。原始FaultSeg3D文件将时间/垂向维存储在最后一维，因此合成图中的绘图X、Y、Z分别标为`timeline`、`inline`、`xline`。坐标数值为采样/道索引，不换算为毫秒或真实测线号。二维面板依次为`Xline section`、`Time slice`、`Inline section`，标题中的数值表示固定轴索引。`--slices`参数仍按内部X Y Z顺序，即timeline inline xline。

轴标签、切片标题和HTML坐标提示均由程序生成。F3D/A2点云可视化采用不同的轴序，详见[坐标轴命名与重绘说明](./SEISMIC_AXIS_NAMES_20261009.md)。

## VS Code终端命令

```powershell
conda activate fault3p
cd "D:\断层\地震处理实例分割\code\C2R_Consensus_FIS_Minimal"
python -u .\visualize_seismic_instances.py --sample-id syn_0200 --split test
```

调整二维切片的位置；三维纹理仍放在背侧和底侧的背景面：

```powershell
python -u .\visualize_seismic_instances.py --sample-id syn_0200 --split test --slices 32 64 96
```

绘制来自原始train/seis目录的论文验证样本：

```powershell
python -u .\visualize_seismic_instances.py --sample-id syn_0180 --split val
```

使用其他已保存结果时，指定`--results-root`为含`val/`、`test/`和`manifest.json`的旧可视化目录，并可调整`--run-name`与`--output`。

## 输出

默认输出位于：

```text
net_result/C2R_Consensus_FIS_Minimal/runs/hard0125/
  seismic_visualizations_background_no_gap_20261009/test/syn_0200/
    seismic_comparison.png       PCA前后两行对照，各含3D/XY/YZ/XZ
    seismic_comparison.pdf       对照图PDF
    post_pca_seismic.png         PCA后单行结果
    seismic_views.html           离线交互图，可旋转3D、缩放二维面板
    seismic_metadata.json        数据对齐、切面、幅度和结果来源记录
```

HTML内嵌Plotly，不需要联网；两组三维视图的相机同步。旋转时，如果某张背景面转到点云前方，则自动隐藏该面；转回后重新显示。`--slices`只改变二维切片的位置。元数据分别记录二维采样位置、三维纹理的真实采样位置与背景显示位置。

所有视图共享同一个全体地震体幅度范围：取绝对振幅99百分位构成对称灰度范围。二维地震纹理采用双线性显示，实例标签采用最近邻显示，不改变原始标签。灰色实例点表示未分配前景，背景不叠加实例色。PCA后实例继承其最大PCA前片段的颜色。

三维始终使用全部原始前景点，已移除`--max-points`抽样参数；二维使用完整128×128切片。三维地震纹理默认使用完整网格（`--surface-step 1`），该参数仅影响地震纹理的显示网格，不影响断层点数量。`--plane-opacity`调整三维纹理透明度，`--background-gap`为可选的外移展示间距（默认0）；若设为正数，只改变背景面显示位置，不改变地震数据或断层点坐标。`--overlay-alpha`调整二维标签透明度。

静态三维图使用固定视角，背景面位于体数据的背侧和底侧边界，并将断层点绘制在纹理层之上以保持可见性。背景面是展示参考，遮挡顺序不用于判断地质归属。HTML使用可旋转的三维场景。PDF保留文字与坐标轴，密集点云和地震纹理采用位图嵌入。之前的版本仍保留在原输出目录中。

最小方向验证：

```powershell
python .\visualize_seismic_instances.py --self-test
```

程序只读取地震体、原始二值fault体和已保存的实例结果，不重新训练、推理或修改这些文件。

## 全部测试结果批量重绘

```powershell
python -u .\visualize_seismic_test_batch.py --workers 3
```

批量程序读取hard0125的20个测试结果、旧基线目录中的6组结果（包含人工参考）、Seed_RANSAC_MLS已可视化过的两套参数结果，以及Morphology_MLS_WPCA的已选参数结果，共10组、200个条目。输出集中在`net_result/seismic_test_visualizations_20261009/`，通过`index.html`浏览。`batch_manifest.json`记录完成状态；源文件和程序版本一致且输出齐全时，可在重复运行时复用已完成条目。旧可视化均保留。

hard0125显示PCA前后；普通基线仅显示原始预测；Seed和Morphology保留原图的人工参考与预测对照，沿用旧的显示编号映射。编号重命名只改变显示颜色，不改变实例分区，也不重新计算或调整参数。
