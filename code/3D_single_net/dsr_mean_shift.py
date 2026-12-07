import hashlib
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.cluster import MeanShift
from sklearn.neighbors import NearestNeighbors

from dsr_config import CFG


@dataclass(frozen=True)
class PointClusteringResult:
    """前景嵌入点的聚类结果。"""

    point_labels: torch.Tensor
    cluster_centers: torch.Tensor
    was_subsampled: bool
    number_of_fit_points: int
    mode: str


class SpatialStratifiedMeanShift:
    """
    DSR-FIS 共用的空间分层 MeanShift 实现。

    每次调用都空间分层抽取不超过 max_fit_points 个前景点，
    从头运行 sklearn MeanShift；随后把全部前景点分块分配给
    本次重新得到的聚类中心。该实现不接受、也不继承历史中心。
    """

    def __init__(
        self,
        bandwidth: float = CFG.mean_shift_bandwidth,
        max_fit_points: int = CFG.mean_shift_max_fit_points,
        assignment_chunk_size: int = (
            CFG.mean_shift_assignment_chunk
        ),
        spatial_bin_size: int = (
            CFG.mean_shift_spatial_bin_size
        ),
        random_seed: int = CFG.random_seed,
    ) -> None:
        if bandwidth <= 0:
            raise ValueError("MeanShift bandwidth 必须大于 0")

        if max_fit_points <= 0:
            raise ValueError("max_fit_points 必须大于 0")

        if assignment_chunk_size <= 0:
            raise ValueError("assignment_chunk_size 必须大于 0")

        if spatial_bin_size <= 0:
            raise ValueError("spatial_bin_size 必须大于 0")

        self.bandwidth = float(bandwidth)
        self.max_fit_points = int(max_fit_points)
        self.assignment_chunk_size = int(
            assignment_chunk_size
        )
        self.spatial_bin_size = int(spatial_bin_size)
        self.random_seed = int(random_seed)

    def _seed_for_sample(
        self,
        sample_id: str,
        seed_epoch: int,
    ) -> int:
        digest = hashlib.sha256(
            sample_id.encode("utf-8")
        ).digest()

        sample_offset = int.from_bytes(
            digest[:8],
            byteorder="little",
            signed=False,
        )

        return (
            self.random_seed
            + int(seed_epoch) * 1_000_037
            + sample_offset
        ) % (2**63 - 1)

    @staticmethod
    def _prepare_embeddings(
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        if embeddings.ndim != 2:
            raise ValueError("embeddings 必须是 [N,C]")

        if not torch.isfinite(embeddings).all():
            raise ValueError("前景嵌入包含 NaN 或 Inf")

        return (
            embeddings
            .detach()
            .float()
            .cpu()
            .contiguous()
        )

    @staticmethod
    def _validate_spatial_metadata(
        number_of_points: int,
        foreground_indices: Optional[torch.Tensor],
        spatial_shape: Optional[Sequence[int]],
    ) -> Tuple[np.ndarray, Tuple[int, int, int]]:
        if foreground_indices is None or spatial_shape is None:
            raise ValueError(
                "空间分层抽样需要 foreground_indices 和 spatial_shape"
            )

        if len(spatial_shape) != 3:
            raise ValueError("spatial_shape 必须包含三个维度")

        shape = tuple(int(value) for value in spatial_shape)

        if min(shape) <= 0:
            raise ValueError("spatial_shape 的各维必须大于 0")

        indices = (
            foreground_indices
            .detach()
            .long()
            .cpu()
            .reshape(-1)
            .numpy()
        )

        if indices.shape[0] != number_of_points:
            raise ValueError(
                "foreground_indices 数量与 embeddings 不一致"
            )

        volume_size = int(np.prod(shape))

        if (
            np.any(indices < 0)
            or np.any(indices >= volume_size)
        ):
            raise ValueError("foreground_indices 超出空间范围")

        return indices, shape

    def _spatially_stratified_positions(
        self,
        number_of_points: int,
        foreground_indices: Optional[torch.Tensor],
        spatial_shape: Optional[Sequence[int]],
        sample_id: str,
        seed_epoch: int,
    ) -> Tuple[np.ndarray, bool]:
        if number_of_points <= self.max_fit_points:
            return (
                np.arange(number_of_points, dtype=np.int64),
                False,
            )

        indices, shape = self._validate_spatial_metadata(
            number_of_points=number_of_points,
            foreground_indices=foreground_indices,
            spatial_shape=spatial_shape,
        )

        depth, height, width = shape
        plane_size = height * width

        z_coord = indices // plane_size
        remainder = indices % plane_size
        y_coord = remainder // width
        x_coord = remainder % width

        bins_y = (
            height + self.spatial_bin_size - 1
        ) // self.spatial_bin_size
        bins_x = (
            width + self.spatial_bin_size - 1
        ) // self.spatial_bin_size

        cell_ids = (
            (z_coord // self.spatial_bin_size)
            * bins_y
            * bins_x
            + (y_coord // self.spatial_bin_size)
            * bins_x
            + (x_coord // self.spatial_bin_size)
        )

        rng = np.random.default_rng(
            self._seed_for_sample(
                sample_id,
                seed_epoch,
            )
        )

        # 先把点顺序打乱，再从每个占用空间格选第一个点，
        # 从而使“每格代表点”既覆盖空间又保持确定性随机。
        shuffled_positions = rng.permutation(
            number_of_points
        )
        shuffled_cells = cell_ids[shuffled_positions]

        _, first_occurrences = np.unique(
            shuffled_cells,
            return_index=True,
        )
        representatives = shuffled_positions[
            first_occurrences
        ]

        if representatives.shape[0] >= self.max_fit_points:
            selected = rng.choice(
                representatives,
                size=self.max_fit_points,
                replace=False,
            )
        else:
            selected_mask = np.zeros(
                number_of_points,
                dtype=bool,
            )
            selected_mask[representatives] = True

            remaining_positions = np.flatnonzero(
                ~selected_mask
            )
            remaining_budget = (
                self.max_fit_points
                - representatives.shape[0]
            )

            extra_positions = rng.choice(
                remaining_positions,
                size=remaining_budget,
                replace=False,
            )

            selected = np.concatenate(
                (representatives, extra_positions)
            )

        # 固定顺序，避免不同 NumPy/sklearn 路径因输入顺序造成
        # 不必要的非确定性。
        selected = np.sort(
            selected.astype(np.int64, copy=False)
        )

        return selected, True

    def _assign_to_centers(
        self,
        embeddings: np.ndarray,
        centers: np.ndarray,
    ) -> np.ndarray:
        if centers.ndim != 2 or centers.shape[0] == 0:
            raise ValueError("聚类中心必须是非空 [K,C] 数组")

        if embeddings.shape[1] != centers.shape[1]:
            raise ValueError("嵌入维度与聚类中心维度不一致")

        labels = np.empty(
            embeddings.shape[0],
            dtype=np.int32,
        )

        # 六维嵌入上使用近邻索引查找最近中心，避免构造
        # [前景点数, 中心数, 嵌入维度] 的稠密临时数组。
        # 训练早期中心可能很多，这一实现可显著降低峰值内存。
        nearest_center_index = NearestNeighbors(
            n_neighbors=1,
            algorithm="auto",
            n_jobs=-1,
        )
        nearest_center_index.fit(centers)

        for start in range(
            0,
            embeddings.shape[0],
            self.assignment_chunk_size,
        ):
            end = min(
                start + self.assignment_chunk_size,
                embeddings.shape[0],
            )

            labels[start:end] = (
                nearest_center_index
                .kneighbors(
                    embeddings[start:end],
                    return_distance=False,
                )[:, 0]
                .astype(np.int32)
            )

        return labels

    @staticmethod
    def _compact_centers(
        labels: np.ndarray,
        centers: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        used_centers = np.unique(labels)

        if used_centers.shape[0] == centers.shape[0]:
            return labels, centers

        mapping = np.full(
            centers.shape[0],
            -1,
            dtype=np.int32,
        )
        mapping[used_centers] = np.arange(
            used_centers.shape[0],
            dtype=np.int32,
        )

        return (
            mapping[labels],
            centers[used_centers],
        )

    def _fit_full_mean_shift(
        self,
        fit_embeddings: np.ndarray,
    ) -> np.ndarray:
        mean_shift = MeanShift(
            bandwidth=self.bandwidth,
            bin_seeding=True,
            cluster_all=True,
            n_jobs=-1,
        )
        mean_shift.fit(fit_embeddings)

        centers = mean_shift.cluster_centers_.astype(
            np.float32,
            copy=False,
        )

        if centers.shape[0] == 0:
            raise RuntimeError("MeanShift 没有生成聚类中心")

        return centers

    def cluster(
        self,
        embeddings: torch.Tensor,
        sample_id: str,
        seed_epoch: int = 0,
        foreground_indices: Optional[torch.Tensor] = None,
        spatial_shape: Optional[Sequence[int]] = None,
    ) -> PointClusteringResult:
        embeddings_cpu = self._prepare_embeddings(
            embeddings
        )
        number_of_points = int(
            embeddings_cpu.shape[0]
        )
        embedding_dimension = int(
            embeddings_cpu.shape[1]
        )

        if number_of_points == 0:
            return PointClusteringResult(
                point_labels=torch.empty(
                    0,
                    dtype=torch.int32,
                ),
                cluster_centers=torch.empty(
                    0,
                    embedding_dimension,
                    dtype=torch.float32,
                ),
                was_subsampled=False,
                number_of_fit_points=0,
                mode="empty",
            )

        if number_of_points == 1:
            return PointClusteringResult(
                point_labels=torch.ones(
                    1,
                    dtype=torch.int32,
                ),
                cluster_centers=embeddings_cpu.clone(),
                was_subsampled=False,
                number_of_fit_points=1,
                mode="singleton",
            )

        selected_positions, was_subsampled = (
            self._spatially_stratified_positions(
                number_of_points=number_of_points,
                foreground_indices=foreground_indices,
                spatial_shape=spatial_shape,
                sample_id=sample_id,
                seed_epoch=seed_epoch,
            )
        )

        embeddings_np = embeddings_cpu.numpy()
        fit_embeddings = embeddings_np[
            selected_positions
        ]

        centers = self._fit_full_mean_shift(
            fit_embeddings
        )

        labels = self._assign_to_centers(
            embeddings_np,
            centers,
        )
        labels, centers = self._compact_centers(
            labels,
            centers,
        )

        return PointClusteringResult(
            point_labels=torch.from_numpy(
                labels.astype(np.int32, copy=False)
                + 1
            ),
            cluster_centers=torch.from_numpy(
                centers.astype(
                    np.float32,
                    copy=True,
                )
            ),
            was_subsampled=was_subsampled,
            number_of_fit_points=int(
                selected_positions.shape[0]
            ),
            mode="full_mean_shift",
        )


def run_self_test() -> None:
    torch.manual_seed(CFG.random_seed)

    shape = (8, 8, 8)
    foreground = torch.zeros(shape, dtype=torch.bool)
    foreground[1:7, 1:7, 1:7] = True
    foreground_indices = torch.nonzero(
        foreground.reshape(-1),
        as_tuple=False,
    ).squeeze(1)

    coordinates = torch.stack(
        torch.unravel_index(
            foreground_indices,
            shape,
        ),
        dim=1,
    ).float()

    first_half = coordinates[:, 0] < 4
    embeddings = torch.zeros(
        len(coordinates),
        CFG.embedding_dim,
    )
    embeddings[first_half, 0] = -1.0
    embeddings[~first_half, 0] = 1.0
    embeddings += 0.01 * torch.randn_like(embeddings)

    clusterer = SpatialStratifiedMeanShift(
        bandwidth=0.3,
        max_fit_points=60,
        assignment_chunk_size=32,
        spatial_bin_size=2,
    )

    full_result = clusterer.cluster(
        embeddings=embeddings,
        sample_id="mean_shift_self_test",
        seed_epoch=41,
        foreground_indices=foreground_indices,
        spatial_shape=shape,
    )

    if full_result.mode != "full_mean_shift":
        raise AssertionError("第一次聚类必须运行完整 MeanShift")

    if full_result.number_of_fit_points != 60:
        raise AssertionError("空间分层拟合点数错误")

    repeated_result = clusterer.cluster(
        embeddings=embeddings,
        sample_id="mean_shift_self_test",
        seed_epoch=41,
        foreground_indices=foreground_indices,
        spatial_shape=shape,
    )

    if repeated_result.mode != "full_mean_shift":
        raise AssertionError("每次聚类都必须完整运行 MeanShift")

    if not torch.equal(
        full_result.point_labels,
        repeated_result.point_labels,
    ):
        raise AssertionError("同一随机种子下完整聚类结果不可复现")

    print("SpatialStratifiedMeanShift self-test passed.")
    print("fit points       :", full_result.number_of_fit_points)
    print("full clusters    :", len(full_result.cluster_centers))
    print("repeated mode    :", repeated_result.mode)


if __name__ == "__main__":
    run_self_test()
