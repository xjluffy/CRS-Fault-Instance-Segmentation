from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent.parent


@dataclass(frozen=True)
class DSRConfig:
    """DSR-FIS 实验的统一配置。"""

    # --------------------------------------------------
    # 路径
    # --------------------------------------------------
    project_root: Path = PROJECT_ROOT
    data_root: Path = PROJECT_ROOT / "data" / "dsr_fis"
    # 实验族根目录；正式训练结果写入其 runs/<run-name> 子目录。
    output_root: Path = (
        PROJECT_ROOT
        / "net_result"
        / "DSR_FIS_SPARSE_GRAPH_220"
    )

    binary_dir_name: str = "binary"
    pseudo_a_dir_name: str = "pseudo_a"
    pseudo_b_dir_name: str = "pseudo_b"
    clean_dir_name: str = "clean"

    metadata_name: str = "metadata.csv"
    split_manifest_name: str = "splits.json"

    # --------------------------------------------------
    # 数据
    # --------------------------------------------------
    volume_shape: Tuple[int, int, int] = (128, 128, 128)
    train_size: int = 180
    val_size: int = 20
    test_size: int = 20

    batch_size: int = 1
    num_workers: int = 0       # Windows 下先使用 0，避免多进程读取问题
    random_seed: int = 2025

    # --------------------------------------------------
    # 网络
    # --------------------------------------------------
    input_channels: int = 1
    embedding_dim: int = 6
    group_norm_groups: int = 8

    # --------------------------------------------------
    # 训练日程
    # epoch 使用从 1 开始的编号
    # --------------------------------------------------
    max_epochs: int = 220
    warmup_epochs: int = 40
    progressive_end_epoch: int = 160
    validation_interval: int = 10

    # 分阶段学习率：动态教师阶段前半程保持原步长，随后逐级
    # 降低；stable阶段使用更小步长精修较稳定的实例结构。
    learning_rate: float = 3e-4
    progressive_late_learning_rate: float = 1e-4
    stable_early_learning_rate: float = 3e-5
    stable_late_learning_rate: float = 1e-5
    progressive_lr_decay_epoch: int = 101
    stable_lr_decay_epoch: int = 181
    learning_rate_candidates: Tuple[float, ...] = (3e-4, 1e-3)
    weight_decay: float = 1e-5
    use_amp: bool = True

    # --------------------------------------------------
    # EMA Teacher
    # EMA 参数每个优化步骤更新。
    # progressive 阶段每5轮刷新稀疏关系图核心与软图传播，并在
    # progressive_end_epoch 强制刷新；其余轮次复用最近分区。
    # stable 阶段每20轮运行一次候选图分区，只有分区 ARI、
    # 重分配率和聚类数变化率同时通过门控才替换当前关系记忆。
    # EMA Teacher 每个优化步骤仍照常更新。
    # --------------------------------------------------
    ema_decay: float = 0.99
    teacher_partition_backend: str = "sparse_relation_graph"
    mean_shift_training_policy: str = (
        "sparse_relation_graph_soft_v1"
    )
    progressive_mean_shift_interval: int = 5
    stable_mean_shift_interval: int = 20
    stable_refresh_min_partition_ari: float = 0.85
    stable_refresh_max_reassignment_ratio: float = 0.15
    stable_refresh_max_cluster_count_change_ratio: float = 0.20
    frozen_relation_ensemble_size: int = 5
    stable_relation_transition_epochs: int = 10
    stable_live_relation_weight_final: float = 0.20

    # --------------------------------------------------
    # 三层监督与可拒绝冲突裁决
    # --------------------------------------------------
    # A/B实例先按三维IoU进行一对一匹配，再取通过阈值的交集
    # 作为高置信共识核心。实例编号无需一致。
    strict_consensus_min_iou: float = 0.50

    # 共识核心点对始终使用完整硬监督；A/B关系一致但端点不全
    # 位于核心的点对仍保留监督，不过降低权重以减弱选择错误。
    core_consensus_relation_weight: float = 1.0
    noncore_consensus_relation_weight: float = 0.50

    # 只有Teacher关系置信度达到阈值的冲突点对才进入训练。
    # 接受后的软监督仍封顶为0.5；其余冲突保持未决、权重为0。
    conflict_teacher_min_confidence: float = 0.75
    conflict_teacher_max_weight: float = 0.50

    # stable阶段逐步收紧Teacher裁决，并降低冲突软监督上限。
    stable_conflict_teacher_min_confidence_final: float = 0.85
    stable_conflict_teacher_max_weight_final: float = 0.25

    # 未被核心聚类或局部传播解析的点，不参加Lvar/Ldist；它们
    # 只允许接受较弱的实时Student-Teacher一致性监督。
    consistency_teacher_min_confidence: float = 0.60
    unresolved_consistency_weight: float = 0.25

    # --------------------------------------------------
    # 旧MeanShift后端的核心与局部传播兼容参数
    # --------------------------------------------------
    training_core_min_points: int = 16
    training_propagation_distance_ratio: float = 1.0
    training_propagation_margin_ratio: float = 0.10
    training_propagation_iterations: int = 3
    training_propagation_min_neighbors: int = 2
    training_propagated_point_weight: float = 0.50

    # --------------------------------------------------
    # 稀疏关系图聚类与软图传播
    # --------------------------------------------------
    # 图只连接轴向半径内的前景点，不改变网络输入分辨率。核心边由
    # 双源同/异实例关系与Teacher嵌入共同约束；传播点保留前两名
    # 软归属，使冲突区域可以用连续置信度监督而不是强行硬裁决。
    graph_spatial_radius: int = 2
    graph_core_relation_probability: float = 0.90
    graph_negative_relation_probability: float = 0.10
    graph_propagation_relation_probability: float = 0.55
    graph_propagation_iterations: int = 12
    graph_propagation_alpha: float = 0.90
    graph_propagation_min_probability: float = 0.55
    graph_propagation_min_margin: float = 0.10
    graph_conflict_edge_weight: float = 0.50
    graph_unresolved_relation_weight: float = 0.20
    graph_relation_min_pair_confidence: float = 0.05

    # --------------------------------------------------
    # 分阶段损失权重与困难中心负样本
    # --------------------------------------------------
    # 第41～60轮把Lvar/Ldist从0平滑增加到1，避免判别损失突加。
    discriminative_ramp_end_epoch: int = 60
    # stable第161～200轮把Ldist与Lcons逐步降至保守精修权重。
    stable_loss_anneal_end_epoch: int = 200
    stable_distance_weight_final: float = 0.50
    stable_consistency_weight_final: float = 0.50
    # 每个实例中心只与最近的K个其他中心计算距离损失。
    distance_hard_negative_k: int = 4

    # 第三阶段 Student 强增强退火。第161～200轮线性减弱，
    # 第201～220轮保持下限，用低学习率精修。
    stable_augmentation_anneal_end_epoch: int = 200
    stable_point_dropout_max_final: float = 0.05
    stable_block_dropout_probability_final: float = 0.20
    stable_foreground_noise_std_final: float = 0.01

    # 共识边界点在 Student 强增强中的保留策略。0.25 表示
    # 点丢弃和块丢弃作用到共识边界时，仅保留普通丢弃概率的
    # 25%，从而避免两个伪标签都认可的实例分界被过度破坏。
    consensus_boundary_dropout_scale: float = 0.25

    # 严格共识核心和交叉困难点也需要在 Student 强增强中保留。
    # 重叠区域使用三者中最小的丢弃缩放，优先保护更可信证据。
    consensus_core_dropout_scale: float = 0.25
    intersection_hard_dropout_scale: float = 0.50

    # 块丢弃只作用到锚点所属的 A/B 联合实例局部，避免一个
    # 长方体同时抹掉多条相交断层；并限制单次块丢弃对每个
    # 严格核心联合实例的最大破坏比例。
    structure_aware_block_dropout: bool = True
    max_core_group_block_dropout_fraction: float = 0.35

    # --------------------------------------------------
    # 判别嵌入损失
    # --------------------------------------------------
    delta_v: float = 0.3
    delta_d: float = 1.8

    # --------------------------------------------------
    # 关系概率：tau固定绑定delta_d/2，只保留无量纲陡峭度kappa。
    # a_ij = sigmoid[kappa * (1 - 2*d_ij/delta_d)]
    # kappa=7.2与旧beta=8、tau=0.9、delta_d=1.8完全等价。
    # --------------------------------------------------
    relation_sharpness: float = 7.2
    lambda_relation: float = 1.0

    # --------------------------------------------------
    # 一致性损失
    # --------------------------------------------------
    lambda_consistency_max: float = 1.0
    lambda_consistency_candidates: Tuple[float, ...] = (
        0.25,
        0.5,
        1.0,
    )

    # 每10轮及关键阶段边界，仅对第一个batch额外计算四个损失
    # 分量的未缩放梯度L2范数；只诊断，不自动修改损失权重。
    gradient_diagnostics_interval: int = 10
    gradient_diagnostics_boundary_epochs: Tuple[int, ...] = (
        1,
        41,
        60,
        161,
        200,
        220,
    )

    # --------------------------------------------------
    # MeanShift
    # --------------------------------------------------
    mean_shift_bandwidth: float = 0.6
    bandwidth_candidates: Tuple[float, ...] = (0.5, 0.6, 0.7)
    mean_shift_max_fit_points: int = 20000
    mean_shift_assignment_chunk: int = 20000
    mean_shift_spatial_bin_size: int = 4

    # 推理阶段采用两阶段实例后处理：MeanShift 先得到初始分区，
    # 再固定高置信核心，通过局部邻域把模糊点传播到稳定实例。
    postprocess_refinement_enabled: bool = True
    postprocess_core_distance_ratio: float = 0.80
    postprocess_core_margin_ratio: float = 0.10
    postprocess_min_core_points_per_cluster: int = 16
    postprocess_propagation_iterations: int = 3
    postprocess_min_propagation_neighbors: int = 2
    postprocess_embedding_distance_weight: float = 0.25

    # --------------------------------------------------
    # 每个体数据的稀疏关系点对预算
    #
    # 这些数量也是工程初值，不是论文给出的固定常数。
    # 先控制显存和训练时间，后续观察正负点对统计再调整。
    # --------------------------------------------------
    # local_pair_count 是“全部局部点对”的总预算。新增的共识边界
    # 和交叉困难点对从该预算内部预留，不会把总点对数额外扩大。
    local_pair_count: int = 8192
    consensus_boundary_pair_count: int = 3072
    intersection_hard_pair_count: int = 2048
    long_same_pair_count: int = 4096
    long_different_pair_count: int = 4096
    conflict_pair_count: int = 4096
    local_radius: int = 2

    # 局部锚点按三种来源混合抽取：全体体素、A/B联合实例、
    # 空间网格。这样既保留总体分布，又保护小实例和稀疏区域。
    pair_spatial_bin_size: int = 16
    pair_uniform_anchor_fraction: float = 0.25
    pair_instance_anchor_fraction: float = 0.375
    pair_spatial_anchor_fraction: float = 0.375
    small_joint_group_voxel_threshold: int = 256
    small_group_min_local_same_pairs: int = 8
    small_group_seed_budget_fraction: float = 0.25

    # Student 输入中只有一个端点可见时降低关系监督；两端都被
    # 强增强删除时只保留很弱的上下文恢复目标。warmup 自动为1。
    pair_one_visible_weight: float = 0.50
    pair_none_visible_weight: float = 0.10

    # 稀疏图方案默认关闭在线困难挖掘。困难区域由图传播置信度连续
    # 加权；避免再次把Teacher尚未解决的噪声点放大两倍。
    online_hard_mining_start_epoch: int = 61
    online_hard_pair_fraction: float = 0.0
    online_hard_weight_boost: float = 1.0

    @property
    def binary_dir(self) -> Path:
        return self.data_root / self.binary_dir_name

    @property
    def pseudo_a_dir(self) -> Path:
        return self.data_root / self.pseudo_a_dir_name

    @property
    def pseudo_b_dir(self) -> Path:
        return self.data_root / self.pseudo_b_dir_name

    @property
    def clean_dir(self) -> Path:
        return self.data_root / self.clean_dir_name

    @property
    def metadata_path(self) -> Path:
        return self.data_root / self.metadata_name

    @property
    def split_manifest_path(self) -> Path:
        return self.data_root / self.split_manifest_name

    @property
    def relation_tau(self) -> float:
        """兼容只读值：关系分界固定为实例中心间隔的一半。"""
        return float(self.delta_d / 2.0)

    @property
    def relation_beta(self) -> float:
        """兼容只读值：由kappa和delta_d自动推导，不再独立调参。"""
        return float(
            2.0 * self.relation_sharpness / self.delta_d
        )

    def stage_for_epoch(self, epoch: int) -> str:
        """返回指定 epoch 所处的训练阶段。"""
        if not 1 <= epoch <= self.max_epochs:
            raise ValueError(
                f"epoch 必须位于 [1, {self.max_epochs}]，收到 {epoch}"
            )

        if epoch <= self.warmup_epochs:
            return "warmup"

        if epoch <= self.progressive_end_epoch:
            return "progressive"

        return "stable"

    def learning_rate_for_epoch(self, epoch: int) -> float:
        """返回分阶段学习率；epoch 使用从1开始的编号。"""
        self.stage_for_epoch(epoch)

        if epoch < self.progressive_lr_decay_epoch:
            return self.learning_rate

        if epoch <= self.progressive_end_epoch:
            return self.progressive_late_learning_rate

        if epoch < self.stable_lr_decay_epoch:
            return self.stable_early_learning_rate

        return self.stable_late_learning_rate

    def stable_live_relation_weight(self, epoch: int) -> float:
        """第三阶段实时关系在混合目标中的权重。"""
        if epoch <= self.progressive_end_epoch:
            return 1.0

        transition_end = (
            self.progressive_end_epoch
            + self.stable_relation_transition_epochs
        )

        if epoch >= transition_end:
            return self.stable_live_relation_weight_final

        denominator = max(
            self.stable_relation_transition_epochs - 1,
            1,
        )
        progress = (
            epoch - self.progressive_end_epoch - 1
        ) / denominator

        return float(
            1.0
            + progress
            * (
                self.stable_live_relation_weight_final
                - 1.0
            )
        )

    def _stable_linear_value(
        self,
        epoch: int,
        initial: float,
        final: float,
    ) -> float:
        """第161轮取initial，第stable_loss_anneal_end_epoch轮取final。"""
        if epoch <= self.progressive_end_epoch + 1:
            return float(initial)
        if epoch >= self.stable_loss_anneal_end_epoch:
            return float(final)
        denominator = max(
            self.stable_loss_anneal_end_epoch
            - self.progressive_end_epoch
            - 1,
            1,
        )
        progress = (
            epoch - self.progressive_end_epoch - 1
        ) / denominator
        return float(initial + progress * (final - initial))

    def discriminative_weight(self, epoch: int) -> float:
        """Lvar/Ldist在progressive初期的渐进接入系数。"""
        stage = self.stage_for_epoch(epoch)
        if stage == "warmup":
            return 0.0
        if epoch >= self.discriminative_ramp_end_epoch:
            return 1.0
        denominator = max(
            self.discriminative_ramp_end_epoch - self.warmup_epochs,
            1,
        )
        return float(
            min(
                1.0,
                max(0.0, (epoch - self.warmup_epochs) / denominator),
            )
        )

    def variance_loss_weight(self, epoch: int) -> float:
        return self.discriminative_weight(epoch)

    def distance_loss_weight(self, epoch: int) -> float:
        base = self.discriminative_weight(epoch)
        if epoch <= self.progressive_end_epoch:
            return base
        return self._stable_linear_value(
            epoch,
            initial=1.0,
            final=self.stable_distance_weight_final,
        )

    def consistency_loss_weight(self, epoch: int) -> float:
        if epoch <= self.progressive_end_epoch:
            progressive_length = (
                self.progressive_end_epoch - self.warmup_epochs
            )
            rho = min(
                1.0,
                max(
                    0.0,
                    (epoch - self.warmup_epochs) / progressive_length,
                ),
            )
            return float(self.lambda_consistency_max * rho)
        return self._stable_linear_value(
            epoch,
            initial=self.lambda_consistency_max,
            final=self.stable_consistency_weight_final,
        )

    def conflict_teacher_min_confidence_for_epoch(
        self,
        epoch: int,
    ) -> float:
        if epoch <= self.progressive_end_epoch:
            return self.conflict_teacher_min_confidence
        return self._stable_linear_value(
            epoch,
            initial=self.conflict_teacher_min_confidence,
            final=self.stable_conflict_teacher_min_confidence_final,
        )

    def conflict_teacher_max_weight_for_epoch(
        self,
        epoch: int,
    ) -> float:
        if epoch <= self.progressive_end_epoch:
            return self.conflict_teacher_max_weight
        return self._stable_linear_value(
            epoch,
            initial=self.conflict_teacher_max_weight,
            final=self.stable_conflict_teacher_max_weight_final,
        )

    def should_record_gradient_diagnostics(self, epoch: int) -> bool:
        if not 1 <= epoch <= self.max_epochs:
            return False
        return (
            epoch in self.gradient_diagnostics_boundary_epochs
            or epoch % self.gradient_diagnostics_interval == 0
        )

    def should_run_mean_shift(self, epoch: int) -> bool:
        """兼容旧接口：返回本轮是否刷新Teacher图/聚类记忆。"""
        return self.should_refresh_teacher_partition(epoch)

    def should_refresh_teacher_partition(self, epoch: int) -> bool:
        """返回本轮是否刷新训练期Teacher分区与关系记忆。"""
        if not 1 <= epoch <= self.max_epochs:
            return False

        first_teacher_epoch = self.warmup_epochs + 1

        if epoch < first_teacher_epoch:
            return False

        if epoch <= self.progressive_end_epoch:
            return (
                epoch == self.progressive_end_epoch
                or (
                    epoch - first_teacher_epoch
                ) % self.progressive_mean_shift_interval
                == 0
            )

        return (
            epoch - self.progressive_end_epoch
        ) % self.stable_mean_shift_interval == 0

    def validate(self) -> None:
        """启动训练前检查配置中的基本约束。"""
        total_size = self.train_size + self.val_size + self.test_size

        if total_size != 220:
            raise ValueError(
                f"数据总数应为 220，目前配置为 {total_size}"
            )

        if self.embedding_dim != 6:
            raise ValueError("方案规定 embedding_dim 必须为 6")

        if self.batch_size != 1:
            raise ValueError("当前 128³ 实验设计使用 batch_size=1")

        if not 0.0 < self.ema_decay < 1.0:
            raise ValueError("ema_decay 必须位于 (0, 1)")

        supported_backends = {
            "sparse_relation_graph",
            "mean_shift",
        }
        if self.teacher_partition_backend not in supported_backends:
            raise ValueError(
                "teacher_partition_backend必须是"
                "sparse_relation_graph或mean_shift"
            )
        supported_policies = {
            "sparse_relation_graph_soft_v1",
            "periodic_core_ms_loss_optimized_v5",
        }
        if self.mean_shift_training_policy not in supported_policies:
            raise ValueError("不支持的Teacher分区训练策略")
        if (
            self.teacher_partition_backend == "sparse_relation_graph"
            and self.mean_shift_training_policy
            != "sparse_relation_graph_soft_v1"
        ):
            raise ValueError("稀疏图后端必须使用sparse_relation_graph_soft_v1")
        if (
            self.teacher_partition_backend == "mean_shift"
            and self.mean_shift_training_policy
            != "periodic_core_ms_loss_optimized_v5"
        ):
            raise ValueError("MeanShift后端必须使用对应的periodic策略")

        if self.progressive_mean_shift_interval <= 0:
            raise ValueError("progressive MeanShift 间隔必须大于0")

        if self.stable_mean_shift_interval <= 0:
            raise ValueError("stable MeanShift 间隔必须大于0")

        if not 0.0 <= self.stable_refresh_min_partition_ari <= 1.0:
            raise ValueError("stable 刷新最低 ARI 必须位于[0,1]")

        if not 0.0 <= self.stable_refresh_max_reassignment_ratio <= 1.0:
            raise ValueError("stable 最大重分配率必须位于[0,1]")

        if not 0.0 <= self.stable_refresh_max_cluster_count_change_ratio:
            raise ValueError("stable 聚类数量变化率上限不能小于0")

        if self.warmup_epochs >= self.progressive_end_epoch:
            raise ValueError("warmup 结束时间必须早于 progressive 结束时间")

        if self.progressive_end_epoch >= self.max_epochs:
            raise ValueError("必须为 stable 阶段保留训练轮次")

        if not (
            self.warmup_epochs
            < self.progressive_lr_decay_epoch
            <= self.progressive_end_epoch
            < self.stable_lr_decay_epoch
            <= self.max_epochs
        ):
            raise ValueError("分阶段学习率的 epoch 边界不合法")

        learning_rates = (
            self.learning_rate,
            self.progressive_late_learning_rate,
            self.stable_early_learning_rate,
            self.stable_late_learning_rate,
        )

        if any(rate <= 0.0 for rate in learning_rates):
            raise ValueError("所有分阶段学习率都必须大于0")

        if self.frozen_relation_ensemble_size < 2:
            raise ValueError("冻结关系集成至少需要2个快照")

        if self.stable_relation_transition_epochs < 2:
            raise ValueError("稳定阶段关系过渡至少需要2轮")

        if not 0.0 <= self.stable_live_relation_weight_final <= 1.0:
            raise ValueError("最终实时关系权重必须位于[0,1]")

        if not 0.0 < self.strict_consensus_min_iou <= 1.0:
            raise ValueError("严格共识实例IoU阈值必须位于(0,1]")

        relation_weights = (
            self.core_consensus_relation_weight,
            self.noncore_consensus_relation_weight,
            self.conflict_teacher_max_weight,
            self.unresolved_consistency_weight,
            self.training_propagated_point_weight,
            self.stable_conflict_teacher_max_weight_final,
            self.stable_distance_weight_final,
            self.stable_consistency_weight_final,
        )

        if any(
            not 0.0 <= weight <= 1.0
            for weight in relation_weights
        ):
            raise ValueError("三层监督的所有置信权重必须位于[0,1]")

        if self.core_consensus_relation_weight <= 0.0:
            raise ValueError("共识核心关系权重必须大于0")

        if not 0.0 <= self.conflict_teacher_min_confidence <= 1.0:
            raise ValueError("Teacher冲突接纳阈值必须位于[0,1]")

        if not (
            self.conflict_teacher_min_confidence
            <= self.stable_conflict_teacher_min_confidence_final
            <= 1.0
        ):
            raise ValueError("stable最终Teacher阈值必须不低于初始阈值")

        if (
            self.stable_conflict_teacher_max_weight_final
            > self.conflict_teacher_max_weight
        ):
            raise ValueError("stable最终冲突权重不能高于初始冲突权重")

        if not 0.0 <= self.consistency_teacher_min_confidence <= 1.0:
            raise ValueError("一致性Teacher阈值必须位于[0,1]")

        if self.training_core_min_points <= 0:
            raise ValueError("训练期核心实例最少点数必须大于0")

        if self.graph_spatial_radius <= 0:
            raise ValueError("稀疏图空间半径必须大于0")
        if not 0.5 < self.graph_core_relation_probability < 1.0:
            raise ValueError("图核心关系阈值必须位于(0.5,1)")
        if not 0.0 < self.graph_negative_relation_probability < 0.5:
            raise ValueError("图负关系阈值必须位于(0,0.5)")
        if not 0.5 <= self.graph_propagation_relation_probability < 1.0:
            raise ValueError("图传播关系阈值必须位于[0.5,1)")
        if self.graph_propagation_iterations <= 0:
            raise ValueError("图传播迭代次数必须大于0")
        if not 0.0 < self.graph_propagation_alpha <= 1.0:
            raise ValueError("图传播系数必须位于(0,1]")
        graph_weights = (
            self.graph_conflict_edge_weight,
            self.graph_unresolved_relation_weight,
            self.graph_relation_min_pair_confidence,
        )
        if any(not 0.0 <= value <= 1.0 for value in graph_weights):
            raise ValueError("图边/软监督权重必须位于[0,1]")

        if self.training_propagation_distance_ratio <= 0.0:
            raise ValueError("训练期传播距离比例必须大于0")

        if self.training_propagation_margin_ratio < 0.0:
            raise ValueError("训练期传播中心间隔比例不能小于0")

        if self.training_propagation_iterations < 0:
            raise ValueError("训练期局部传播轮数不能小于0")

        if not 1 <= self.training_propagation_min_neighbors <= 6:
            raise ValueError("训练期局部传播邻居数必须位于[1,6]")

        if not (
            self.progressive_end_epoch
            < self.stable_augmentation_anneal_end_epoch
            <= self.max_epochs
        ):
            raise ValueError("第三阶段增强退火终点不合法")

        if not (
            self.warmup_epochs
            < self.discriminative_ramp_end_epoch
            <= self.progressive_end_epoch
        ):
            raise ValueError("判别损失渐进终点不合法")

        if not (
            self.progressive_end_epoch
            < self.stable_loss_anneal_end_epoch
            <= self.max_epochs
        ):
            raise ValueError("stable损失退火终点不合法")

        if self.distance_hard_negative_k <= 0:
            raise ValueError("困难中心近邻数量必须大于0")

        if not 0.0 <= self.stable_point_dropout_max_final < 1.0:
            raise ValueError("最终点丢弃上限必须位于[0,1)")

        if not 0.0 <= self.stable_block_dropout_probability_final <= 1.0:
            raise ValueError("最终块丢弃概率必须位于[0,1]")

        if self.stable_foreground_noise_std_final < 0.0:
            raise ValueError("最终前景噪声标准差不能小于0")

        if not 0.0 <= self.consensus_boundary_dropout_scale <= 1.0:
            raise ValueError("共识边界丢弃缩放必须位于[0,1]")

        protection_scales = (
            self.consensus_core_dropout_scale,
            self.intersection_hard_dropout_scale,
        )
        if any(not 0.0 <= value <= 1.0 for value in protection_scales):
            raise ValueError("核心/交叉困难点丢弃缩放必须位于[0,1]")

        if not 0.0 <= self.max_core_group_block_dropout_fraction <= 1.0:
            raise ValueError("核心实例块丢弃比例上限必须位于[0,1]")

        if self.delta_v <= 0 or self.delta_d <= self.delta_v:
            raise ValueError("需要满足 delta_d > delta_v > 0")

        if self.relation_sharpness <= 0:
            raise ValueError("relation_sharpness必须大于0")

        if self.gradient_diagnostics_interval <= 0:
            raise ValueError("梯度诊断间隔必须大于0")

        if any(
            not 1 <= epoch <= self.max_epochs
            for epoch in self.gradient_diagnostics_boundary_epochs
        ):
            raise ValueError("梯度诊断边界epoch超出训练范围")

        if self.mean_shift_max_fit_points <= 0:
            raise ValueError("mean_shift_max_fit_points 必须大于 0")

        if self.mean_shift_assignment_chunk <= 0:
            raise ValueError("mean_shift_assignment_chunk 必须大于 0")

        if self.mean_shift_spatial_bin_size <= 0:
            raise ValueError("mean_shift_spatial_bin_size 必须大于 0")

        if not 0.0 < self.postprocess_core_distance_ratio:
            raise ValueError("核心距离比例必须大于0")

        if not 0.0 <= self.postprocess_core_margin_ratio:
            raise ValueError("核心间隔比例不能小于0")

        if self.postprocess_min_core_points_per_cluster <= 0:
            raise ValueError("每个实例的最少核心点数必须大于0")

        if self.postprocess_propagation_iterations < 0:
            raise ValueError("局部传播轮数不能小于0")

        if not 1 <= self.postprocess_min_propagation_neighbors <= 6:
            raise ValueError("局部传播邻居数必须位于[1,6]")

        if self.postprocess_embedding_distance_weight < 0.0:
            raise ValueError("局部传播嵌入距离权重不能小于0")

        pair_counts = (
            self.local_pair_count,
            self.consensus_boundary_pair_count,
            self.intersection_hard_pair_count,
            self.long_same_pair_count,
            self.long_different_pair_count,
            self.conflict_pair_count,
        )

        if any(count < 0 for count in pair_counts):
            raise ValueError("所有点对数量必须大于或等于0")

        if (
            self.consensus_boundary_pair_count
            + self.intersection_hard_pair_count
            > self.local_pair_count
        ):
            raise ValueError("两类困难点对预算之和不能超过局部总预算")

        if self.local_radius <= 0:
            raise ValueError("local_radius 必须大于0")

        if self.pair_spatial_bin_size <= 0:
            raise ValueError("点对空间分层网格尺寸必须大于0")

        anchor_fractions = (
            self.pair_uniform_anchor_fraction,
            self.pair_instance_anchor_fraction,
            self.pair_spatial_anchor_fraction,
        )
        if any(value < 0.0 for value in anchor_fractions):
            raise ValueError("点对锚点混合比例不能小于0")
        if abs(sum(anchor_fractions) - 1.0) > 1e-6:
            raise ValueError("点对锚点混合比例之和必须为1")

        if self.small_joint_group_voxel_threshold <= 0:
            raise ValueError("小实例体素阈值必须大于0")
        if self.small_group_min_local_same_pairs < 0:
            raise ValueError("小实例最低局部同类点对数不能小于0")
        if not 0.0 <= self.small_group_seed_budget_fraction <= 1.0:
            raise ValueError("小实例保障预算比例必须位于[0,1]")

        visibility_weights = (
            self.pair_one_visible_weight,
            self.pair_none_visible_weight,
        )
        if any(not 0.0 <= value <= 1.0 for value in visibility_weights):
            raise ValueError("点对可见性权重必须位于[0,1]")
        if self.pair_none_visible_weight > self.pair_one_visible_weight:
            raise ValueError("两端不可见权重不能高于单端可见权重")

        if not (
            self.warmup_epochs
            < self.online_hard_mining_start_epoch
            <= self.max_epochs
        ):
            raise ValueError("在线困难点挖掘起始epoch不合法")
        if not 0.0 <= self.online_hard_pair_fraction <= 1.0:
            raise ValueError("在线困难点比例必须位于[0,1]")
        if self.online_hard_weight_boost < 1.0:
            raise ValueError("在线困难点权重增益不能小于1")

CFG = DSRConfig()


if __name__ == "__main__":
    CFG.validate()

    print("DSR-FIS configuration is valid.")
    print(f"project root : {CFG.project_root}")
    print(f"data root    : {CFG.data_root}")
    print(f"output root  : {CFG.output_root}")
    print(f"epoch 1      : {CFG.stage_for_epoch(1)}")
    print(f"epoch 41     : {CFG.stage_for_epoch(41)}")
    print(f"epoch 161    : {CFG.stage_for_epoch(161)}")
    print(f"epoch 220    : {CFG.stage_for_epoch(220)}")
    print(f"lr@100       : {CFG.learning_rate_for_epoch(100)}")
    print(f"lr@101       : {CFG.learning_rate_for_epoch(101)}")
    print(f"lr@181       : {CFG.learning_rate_for_epoch(181)}")
    print(
        "live weight 161/170: "
        f"{CFG.stable_live_relation_weight(161):.2f}/"
        f"{CFG.stable_live_relation_weight(170):.2f}"
    )

    print(
        "Teacher partition refresh epochs: "
        + ", ".join(
            str(epoch)
            for epoch in range(1, CFG.max_epochs + 1)
            if CFG.should_run_mean_shift(epoch)
        )
    )
