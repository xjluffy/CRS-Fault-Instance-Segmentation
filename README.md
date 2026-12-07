# Consensus Relation Supervision for 3D Seismic Fault Instance Segmentation

This repository provides the CRS implementation, baseline code, experimental
entry points, and synthetic data needed to train and evaluate the method.
CRS groups voxels from a binary fault foreground into fault instances.

## Environment

Install PyTorch for your operating system and accelerator, then install the
remaining project requirements. The reference GPU environment used Python
3.10.20, PyTorch 2.12.1 with CUDA 13.0, and NumPy 1.26.4.

```powershell
python -m pip install -r requirements.txt
```

The annotation editor additionally uses napari and Qt. Some geometric
baselines and visualization scripts require Open3D or Matplotlib.

## Prepare the synthetic data

Place the three data archives in `release-assets/` and extract them from
the repository root. The inputs are derived from the FaultSeg3D binary
fault masks described by Wu et al. (2019), DOI: 10.1190/geo2018-0115.1.
The training archive includes the binary foregrounds and their two
geometric pseudo-label partitions. The evaluation inputs and manually
revised instance references are supplied in separate archives.

```powershell
Expand-Archive release-assets/synthetic-training-inputs.zip -DestinationPath .
Expand-Archive release-assets/synthetic-evaluation-inputs.zip -DestinationPath .
Expand-Archive release-assets/manual-reference-labels.zip -DestinationPath .
```

The fixed split is defined in [splits.json](data/dsr_fis/splits.json).

- Training: 180 volumes, `syn_0000`–`syn_0179`
- Validation: 20 volumes, `syn_0180`–`syn_0199`
- Test: 20 volumes, `syn_0200`–`syn_0219`

Each raw volume stores little-endian float32 values on a
128 × 128 × 128 grid. Evaluation uses foreground voxels with a
positive manual reference label.

## Train and evaluate CRS

The training and inference defaults are defined in
[consensus_config.py](code/C2R_Consensus_FIS_Minimal/consensus_config.py)
and [c2r_config.py](code/C2R_FIS/c2r_config.py).
Run these commands from the repository root.

```powershell
python code/C2R_FIS/c2r_packed_data.py build-all
python code/C2R_FIS/c2r_graph_cache.py build
python code/C2R_Consensus_FIS_Minimal/consensus_train.py train --run-name reproduced_crs
```

Training writes the selected validation checkpoint to the run directory.
Use it to evaluate the validation and test splits with the paper's final
PCA thresholds of 15 degrees and 4 voxels.

```powershell
$checkpoint = "net_result/C2R_Consensus_FIS_Minimal/runs/reproduced_crs/best_model.pth"
python code/C2R_Consensus_FIS_Minimal/consensus_infer.py val --checkpoint $checkpoint --pca-angle 15 --pca-distance 4
python code/C2R_Consensus_FIS_Minimal/consensus_infer.py test --checkpoint $checkpoint --pca-angle 15 --pca-distance 4
```

## Profile inference

After training, run the benchmark in a dedicated process. The CUDA mode
synchronizes around each inference call and records peak allocated and
reserved GPU memory. On Windows, the script also reports the peak process
working set. Use `--device cpu` for CPU benchmarking.

```powershell
python tools/profile_inference.py --checkpoint $checkpoint --device cuda --output inference-profile.json
```

## Additional experiments

- [Embedding baselines](code/3D_single_net/)
- [Geometric baselines](code/Geometric_Baselines/)
- [Matched relation-distance comparison](code/C2R_Consensus_FIS_Minimal/distance_factorial.py)
- [Boundary supervision and inference ablation](code/C2R_Consensus_FIS_Minimal/boundary_ablation.py)
- [Consensus IoU threshold ablation](code/C2R_Consensus_FIS_Minimal/iou_threshold_ablation.py)
- [Overlapping-block inference and stitching](code/C2R_Consensus_FIS_Minimal/predict_overlap_real.py) for separately supplied field data
