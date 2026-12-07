from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple


CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent.parent


@dataclass(frozen=True)
class RegionDecisionPolicy:
    """区域裁决基线策略。

    这里的取值即渐进阶段取值；稳定阶段只叠加 :class:`StageDelta` 中的差量。
    因此同一个语义阈值只出现一次，不需要维护两份逐字段比对的元组。
    """

    relation_probability: float
    margin: float
    maximum_cannot_link_ratio: float
    reliable_separation_cannot_link_ratio: float
    acceptance_quota: float
    allow_new_instances: bool
    # 稳定阶段禁止新实例时不使用这两个阈值，但保留具体数值而非 None，
    # 省掉"必须为None / 必须不为None"这类只维护类型的互斥断言。
    new_instance_internal_probability: float = 0.80
    new_instance_external_probability_max: float = 0.40


@dataclass(frozen=True)
class StageDelta:
    """稳定阶段相对基线的差量，是阶段差异的唯一可见处。

    六项全部随阶段变化（五项数值 + 一个布尔开关）；未列出的字段在
    两个阶段取值一致，因此不在此重复。
    """

    relation_probability: float
    margin: float
    maximum_cannot_link_ratio: float
    reliable_separation_cannot_link_ratio: float
    acceptance_quota: float
    allow_new_instances: bool


@dataclass(frozen=True)
class C2RConfig:
    """C2R-FIS 的独立配置；所有可调工程假设都集中在这里。"""

    relation_design_version: int = 11
    region_design_version: int = 7
    loss_design_version: int = 15

    project_root: Path = PROJECT_ROOT
    data_root: Path = PROJECT_ROOT / "data" / "dsr_fis"
    output_root: Path = PROJECT_ROOT / "net_result" / "C2R_FIS"
    packed_train_dir_name: str = "packed_train"
    packed_val_dir_name: str = "packed_val"
    packed_test_dir_name: str = "packed_test"
    use_packed_training_data: bool = True
    use_packed_evaluation_data: bool = True
    packed_format_version: int = 1
    graph_cache_dir_name: str = "graph_topology_cache"
    use_graph_topology_cache: bool = True
    graph_cache_format_version: int = 2
    volume_shape: Tuple[int, int, int] = (128, 128, 128)
    train_size: int = 180
    val_size: int = 20
    test_size: int = 20
    batch_size: int = 1
    num_workers: int = 0
    random_seed: int = 2026

    # 网络：3D-UNet3+先输出较宽共享特征，再投影为关系嵌入和边界。
    input_channels: int = 1
    reused_embedding_dim: int = 16
    embedding_dim: int = 6
    projection_hidden_dim: int = 16
    boundary_gradient_gate_enabled: bool = True
    initial_relation_scale: float = 8.0
    initial_relation_bias: float = 0.0
    initial_boundary_penalty: float = 2.0

    # 三阶段课程：共识核心 -> 区域扩展 -> 稳定精修。
    max_epochs: int = 100
    warmup_epochs: int = 30
    progressive_end_epoch: int = 80
    loss_ramp_end_epoch: int = 60
    region_acceptance_end_epoch: int = 100
    validation_interval: int = 10
    progressive_graph_interval: int = 5
    stable_graph_interval: int = 5
    learning_rate: float = 3e-4
    progressive_early_learning_rate: float = 2e-4
    progressive_late_learning_rate: float = 1e-4
    stable_learning_rate: float = 3e-5
    final_learning_rate: float = 1e-5
    progressive_lr_decay_epoch: int = 61
    final_lr_epoch: int = 91
    weight_decay: float = 1e-5
    # 约1000个batch（约5.5轮）的有效平均窗口，与渐进期图刷新间隔同量级。
    ema_decay: float = 0.999
    # False 仅用于消融：Teacher 每个 batch 直接复制 Student，不做 EMA。
    use_ema_teacher: bool = True
    use_amp: bool = True
    strong_augmentation_ramp_epochs: int = 10

    # C2R 显式拥有全部增强强度，禁止再从旧 DSR 全局 CFG 隐式继承。
    strong_point_dropout_max: float = 0.15
    strong_block_dropout_probability: float = 0.50
    strong_block_size_fraction_min: float = 0.10
    strong_block_size_fraction_max: float = 0.25
    strong_foreground_noise_std: float = 0.03
    consensus_boundary_dropout_scale: float = 0.25
    consensus_core_dropout_scale: float = 0.25
    intersection_hard_dropout_scale: float = 0.50
    structure_aware_block_dropout: bool = True
    max_core_group_block_dropout_fraction: float = 0.35
    stable_point_dropout_max_final: float = 0.05
    stable_block_dropout_probability_final: float = 0.20
    stable_foreground_noise_std_final: float = 0.01

    # 三个阶段始终保留12,288个Seed点对，接近bridge03的共识回放强度；
    # 二、三阶段另加4,096个Region点对。明确不恢复Teacher困难Seed。
    # 三类Seed点对始终保持local:same-long:diff-long=2:1:1。
    local_pair_count: int = 6144
    consensus_boundary_pair_count: int = 1536
    crossing_consensus_boundary_pair_count: int = 1024
    boundary_adjacent_same_pair_count: int = 1536
    long_same_pair_count: int = 4096
    long_different_pair_count: int = 2048
    progressive_seed_pair_count: int = 12288
    stable_seed_pair_count: int = 12288
    local_radius: int = 2

    # C2R显式固定旧采样器曾隐式继承的参数，保证超参数记录可复现。
    pair_spatial_bin_size: int = 16
    pair_uniform_anchor_fraction: float = 0.25
    pair_instance_anchor_fraction: float = 0.375
    pair_spatial_anchor_fraction: float = 0.375
    small_joint_group_voxel_threshold: int = 256
    small_group_min_local_same_pairs: int = 8
    # 共识边界通常先占1,536个local名额；剩余4,608个名额中约1,024个
    # 保留给小联合实例，余下由边界邻近和普通must-link正对填充。
    small_group_seed_budget_fraction: float = 0.2222222222222222
    long_same_endpoint_fraction: float = 0.40
    long_same_spatial_fraction: float = 0.30
    long_same_small_group_fraction: float = 0.20
    long_same_random_fraction: float = 0.10
    long_same_candidate_cache_size: int = 64

    # 每个体素每轮最多参与8个静态共识Seed点对。Teacher产生的反馈
    # 只允许经区域记忆进入L_region，避免同一动态判断重复监督L_seed。
    maximum_pairs_per_endpoint: int = 8
    # 普通局部cannot-link不再另占预算：局部负监督由1,024个多方向交叉
    # 共识边界和512个普通共识边界承担，剩余local预算全部保护连续性。
    local_different_budget_fraction: float = 0.0

    # 严格共识核心。A/B 标签编号不需要相同，只按三维实例重叠匹配。
    strict_consensus_min_iou: float = 0.50
    # 非核心点只在采样端执行一次渐进门控；被选中后依靠0.70软目标控制
    # 可靠度，不再在L_seed中重复乘同一个系数。
    noncore_consensus_weight: float = 0.35
    seed_core_target_reliability: float = 0.95
    seed_noncore_target_reliability: float = 0.70

    # binary几何外缘只从边界负样本中排除，不直接充当实例边界正监督。
    binary_boundary_max_foreground_neighbors: int = 12
    # A/B共同跨实例方向越多，越接近真正交叉区域，正样本权重越高。
    boundary_crossing_saturation_directions: int = 2

    # 拓扑缓存缺失时父类回退会静默换用另一套采样分布。默认保留回退以
    # 兼容现有流程；确认 pool_misses 长期为 0 后置为 True 改为显式失败。
    topology_cache_strict: bool = True

    # 稀疏有符号图。只在 binary 前景上建立局部边。
    graph_spatial_radius: int = 2
    graph_positive_probability: float = 0.75
    graph_negative_probability: float = 0.25
    graph_relaxed_must_probability: float = 0.55
    graph_source_must_bonus: float = 0.10
    graph_source_cannot_penalty: float = 0.20
    seed_min_voxels: int = 8
    candidate_min_voxels: int = 16
    new_instance_min_voxels: int = 32
    # 训练集最大前景体 syn_0133 为253,677点。保留约18%的工程
    # 余量，同时继续阻止异常全前景体无界建立稀疏图。
    maximum_graph_nodes: int = 300_000

    # 区域审计只负责未解析点附着和渐进期新区域建立，不再桥接已有碎片。
    # 渐进阶段是基线；稳定阶段只给差量，避免同一个阈值在两处各填一遍。
    progressive_region_policy: RegionDecisionPolicy = RegionDecisionPolicy(
        relation_probability=0.78,
        margin=0.10,
        maximum_cannot_link_ratio=0.10,
        reliable_separation_cannot_link_ratio=0.25,
        acceptance_quota=0.25,
        allow_new_instances=True,
        new_instance_internal_probability=0.80,
        new_instance_external_probability_max=0.40,
    )
    # 逐步收紧：提高关系阈值与margin、压低cannot-link容忍度与接纳配额。
    stable_region_policy: StageDelta = StageDelta(
        relation_probability=0.85,
        margin=0.15,
        maximum_cannot_link_ratio=0.05,
        reliable_separation_cannot_link_ratio=0.35,
        acceptance_quota=0.05,
        allow_new_instances=False,
    )

    # 附着、新实例两类跨刷新确认次数当前取值相同，合一为单一常量。
    persistence_refreshes: int = 2
    candidate_match_iou: float = 0.30
    candidate_expiry_refreshes: int = 4

    # 三项核心损失。冲突点只有在区域状态机接纳后才进入region监督。
    # 第一阶段总预算12,288；二、三阶段为12,288 Seed + 4,096 Region。
    # Region内部仍优先覆盖已裁决的A/B冲突关系，不恢复训练期碎片桥接。
    lambda_seed: float = 1.0
    lambda_boundary: float = 0.20
    lambda_region_max: float = 1.0
    progressive_region_pair_count: int = 4096
    stable_region_pair_count: int = 4096
    # Region固定五池课程。第二阶段同时学习冲突裁决与连续性；第三阶段
    # 不再提高分离压力，而是把更多预算转给区域瓶颈正关系。
    progressive_region_conflict_positive_fraction: float = 0.25
    progressive_region_conflict_negative_fraction: float = 0.25
    progressive_region_bottleneck_positive_fraction: float = 0.25
    progressive_region_replay_same_fraction: float = 0.125
    progressive_region_replay_different_fraction: float = 0.125
    stable_region_conflict_positive_fraction: float = 0.20
    stable_region_conflict_negative_fraction: float = 0.20
    stable_region_bottleneck_positive_fraction: float = 0.35
    stable_region_replay_same_fraction: float = 0.125
    stable_region_replay_different_fraction: float = 0.125
    region_conflict_negative_min_confidence: float = 0.85
    region_candidate_nearest_neighbors: int = 8
    region_endpoint_maximum_reuse: int = 6
    region_coverage_sampling_fraction: float = 0.50
    region_hard_sampling_fraction: float = 0.30
    region_random_sampling_fraction: float = 0.20
    # 不新增第四项总损失；传递一致性作为 L_region 内部的结构正则。
    region_transitivity_weight: float = 0.10
    maximum_region_transitivity_triplets: int = 512
    pair_one_visible_weight: float = 0.50
    pair_none_visible_weight: float = 0.10

    # 推理只使用 binary、网络关系和稀疏图，不要求伪标签。
    # 推理：高置信核心 -> 局部传播/填充 -> 最终PCA几何簇合并。
    # 直接接口二次合并要求多边支持；初始核心连通仍由高阈值边构成。
    inference_core_relation_probability: float = 0.85
    inference_core_max_boundary_probability: float = 0.50
    inference_relation_probability: float = 0.72
    inference_attach_margin: float = 0.08
    inference_min_support_edges: int = 2
    inference_propagation_steps: int = 8
    inference_min_instance_voxels: int = 8
    inference_component_merge_min_support_fraction: float = 0.50
    inference_component_merge_steps: int = 2
    # 旧项目保留接口合并；Minimal明确移除此推理阶段。
    inference_component_merge_enabled: bool = True
    inference_interface_probability_weight: float = 0.50
    inference_single_candidate_probability: float = 0.85
    inference_flip_tta: bool = True
    inference_final_fill_probability: float = 0.60
    inference_final_fill_margin: float = 0.04
    inference_final_fill_steps: int = 4

    # 最终几何后处理：遍历所有簇，只计算各簇全局PCA法向。两个簇的
    # 法向夹角足够小，且重心差在共同法向上的投影足够短时才合并。
    inference_pca_merge_enabled: bool = True
    # 25°约等于|cosine|>=0.906；3个体素是128^3体数据上的保守经验值。
    inference_pca_merge_max_normal_angle_degrees: float = 25.0
    inference_pca_merge_max_centroid_normal_projection: float = 3.0
    inference_pca_merge_min_cluster_voxels: int = 8
    inference_pca_merge_maximum_global_samples: int = 2048
    inference_pca_merge_max_planarity_ratio: float = 0.35
    # 默认关闭，避免改变其他C2R实验；共识项目单独启用。启用后，模型给出
    # 明确低关系概率时可以否决几何上看似可合并的两个簇。
    inference_pca_merge_relation_veto_enabled: bool = False

    # 四个列联表指标先取均值，再与几何mIoU等权，避免实际形成4:1权重。
    selection_geometry_weight: float = 0.50
    selection_instance_ratio_penalty: float = 0.05
    selection_primary_tolerance: float = 0.003

    def validate(self) -> None:
        if self.batch_size != 1:
            raise ValueError("第一版区域记忆按单体刷新，batch_size 必须为 1")
        if not (0 < self.warmup_epochs < self.progressive_end_epoch < self.max_epochs):
            raise ValueError("三阶段 epoch 边界不合法")
        # 物化两份具体策略后再校验，顺带验证「基线+差量」的合成结果合法。
        policies = (self.region_policy(False), self.region_policy(True))
        quotas = tuple(policy.acceptance_quota for policy in policies)
        if any(not 0.0 < value <= 1.0 for value in quotas):
            raise ValueError("区域接纳配额必须位于 (0,1]")
        if not self.warmup_epochs < self.loss_ramp_end_epoch <= self.progressive_end_epoch:
            raise ValueError("loss_ramp_end_epoch 必须位于渐进阶段")
        if not self.warmup_epochs < self.region_acceptance_end_epoch <= self.max_epochs:
            raise ValueError("region_acceptance_end_epoch 必须位于warmup之后且不超过总epoch")
        probabilities = (
            self.graph_positive_probability,
            self.graph_negative_probability,
            self.inference_relation_probability,
            self.inference_core_relation_probability,
            self.inference_core_max_boundary_probability,
            self.graph_relaxed_must_probability,
            self.inference_single_candidate_probability,
            *(policy.relation_probability for policy in policies),
            *(
                value
                for policy in policies
                for value in (
                    policy.new_instance_internal_probability,
                    policy.new_instance_external_probability_max,
                )
            ),
        )
        if any(not 0.0 <= value <= 1.0 for value in probabilities):
            raise ValueError("概率阈值必须位于 [0,1]")
        if self.graph_negative_probability >= self.graph_positive_probability:
            raise ValueError("图负关系阈值必须低于正关系阈值")
        # 附着、新实例共用同一确认次数，避免一次Teacher判断直接硬化。
        if self.persistence_refreshes < 2:
            raise ValueError("跨刷新确认次数至少为2")
        for policy in policies:
            if policy.margin < 0.0:
                raise ValueError("区域裁决margin不能为负")
            if not 0.0 <= policy.maximum_cannot_link_ratio <= 1.0:
                raise ValueError("区域cannot-link比例阈值必须位于[0,1]")
            if not 0.0 <= policy.reliable_separation_cannot_link_ratio <= 1.0:
                raise ValueError("可靠分离cannot-link比例必须位于[0,1]")
        if not self.progressive_region_policy.allow_new_instances:
            raise ValueError("渐进阶段必须允许建立经过审计的新实例")
        if self.stable_region_policy.allow_new_instances:
            raise ValueError("稳定阶段禁止建立新实例")
        if self.embedding_dim < 2:
            raise ValueError("embedding_dim 至少为 2")
        if self.reused_embedding_dim < self.embedding_dim:
            raise ValueError("共享特征维数不能小于最终实例嵌入维数")
        reliabilities = (
            self.seed_core_target_reliability,
            self.seed_noncore_target_reliability,
        )
        if any(not 0.0 <= value <= 1.0 for value in reliabilities):
            raise ValueError("Seed软目标可靠度必须位于 [0,1]")
        pair_budgets = (
            self.progressive_seed_pair_count,
            self.stable_seed_pair_count,
            self.progressive_region_pair_count,
            self.stable_region_pair_count,
        )
        if any(value <= 0 for value in pair_budgets):
            raise ValueError("各阶段Seed/Region点对预算必须为正整数")
        warmup_seed_pairs = (
            self.local_pair_count
            + self.long_same_pair_count
            + self.long_different_pair_count
        )
        if self.progressive_seed_pair_count != warmup_seed_pairs:
            raise ValueError("渐进阶段必须保留与第一阶段相同的完整Seed预算")
        if self.stable_seed_pair_count != warmup_seed_pairs:
            raise ValueError("稳定阶段必须保留与第一阶段相同的完整Seed预算")
        for stable_mode in (False, True):
            region_fractions = self.region_sampling_fractions(stable_mode)
            if any(not 0.0 <= value <= 1.0 for value in region_fractions.values()):
                raise ValueError("Region五池预算比例必须位于[0,1]")
            if abs(sum(region_fractions.values()) - 1.0) > 1e-6:
                raise ValueError("Region五池预算比例之和必须为1")
        if not 0.0 <= self.region_conflict_negative_min_confidence <= 1.0:
            raise ValueError("Region冲突负关系最低置信度必须位于[0,1]")
        if self.region_candidate_nearest_neighbors <= 0:
            raise ValueError("Region候选近邻区域数必须为正整数")
        if self.region_endpoint_maximum_reuse <= 0:
            raise ValueError("Region单端点最大复用次数必须为正整数")
        region_mixture = (
            self.region_coverage_sampling_fraction,
            self.region_hard_sampling_fraction,
            self.region_random_sampling_fraction,
        )
        if any(not 0.0 <= value <= 1.0 for value in region_mixture):
            raise ValueError("Region覆盖/困难/随机采样比例必须位于[0,1]")
        if abs(sum(region_mixture) - 1.0) > 1e-6:
            raise ValueError("Region覆盖/困难/随机采样比例之和必须为1")
        if self.region_transitivity_weight < 0.0:
            raise ValueError("区域传递一致性权重不能为负")
        if self.maximum_region_transitivity_triplets <= 0:
            raise ValueError("区域传递一致性三元组数必须为正整数")
        if self.inference_core_relation_probability < self.inference_relation_probability:
            raise ValueError("推理核心关系阈值不能低于传播关系阈值")
        if self.inference_attach_margin < 0.0:
            raise ValueError("推理附着margin不能小于0")
        if self.inference_min_support_edges <= 0 or self.inference_propagation_steps <= 0:
            raise ValueError("推理支持边数和传播轮数必须为正整数")
        if not 0.0 <= self.inference_component_merge_min_support_fraction <= 1.0:
            raise ValueError("组件合并接口支持比例必须位于[0,1]")
        if self.inference_component_merge_steps <= 0:
            raise ValueError("组件合并轮数必须为正整数")
        if not (
            0.0 <= self.inference_final_fill_probability
            <= self.inference_relation_probability
        ):
            raise ValueError("最终填充阈值必须位于[0,常规传播阈值]")
        if self.inference_final_fill_margin < 0.0:
            raise ValueError("最终填充margin不能为负")
        if self.inference_final_fill_steps <= 0:
            raise ValueError("最终填充轮数必须为正整数")
        if not 0.0 <= self.inference_pca_merge_max_normal_angle_degrees <= 90.0:
            raise ValueError("PCA全局法向最大夹角必须位于[0°,90°]")
        if self.inference_pca_merge_max_centroid_normal_projection <= 0.0:
            raise ValueError("PCA重心法向投影距离阈值必须为正数")
        if self.inference_pca_merge_min_cluster_voxels < 3:
            raise ValueError("PCA后处理最小簇体素数至少为3")
        if self.inference_pca_merge_maximum_global_samples < 3:
            raise ValueError("PCA全局最大采样点数至少为3")
        if not 0.0 <= self.inference_pca_merge_max_planarity_ratio <= 1.0:
            raise ValueError("PCA平面性比值阈值必须位于[0,1]")
        if self.selection_primary_tolerance < 0.0:
            raise ValueError("模型选择主分数容差不能为负")
        if not 0.0 <= self.selection_geometry_weight <= 1.0:
            raise ValueError("模型选择几何权重必须位于[0,1]")
        if self.selection_instance_ratio_penalty < 0.0:
            raise ValueError("实例数比例惩罚不能为负")
        if not 0 <= self.boundary_adjacent_same_pair_count <= self.local_pair_count:
            raise ValueError("边界邻近同实例点对预算必须包含在local预算内")
        if not 0.0 <= self.pair_none_visible_weight <= self.pair_one_visible_weight <= 1.0:
            raise ValueError("点对可见性权重必须满足 0<=none<=one<=1")
        anchor_fractions = (
            self.pair_uniform_anchor_fraction,
            self.pair_instance_anchor_fraction,
            self.pair_spatial_anchor_fraction,
        )
        if (
            any(value < 0.0 for value in anchor_fractions)
            or abs(sum(anchor_fractions) - 1.0) > 1e-6
        ):
            raise ValueError("三种点对锚点采样比例必须非负且和为1")
        if self.pair_spatial_bin_size <= 0:
            raise ValueError("点对空间分箱大小必须为正整数")
        if self.small_joint_group_voxel_threshold <= 0:
            raise ValueError("小联合实例阈值必须为正整数")
        if self.small_group_min_local_same_pairs < 0:
            raise ValueError("小实例最低局部同类点对数不能为负")
        if not 0.0 <= self.small_group_seed_budget_fraction <= 1.0:
            raise ValueError("小实例Seed预算比例必须位于[0,1]")
        if self.maximum_pairs_per_endpoint <= 0:
            raise ValueError("单端点最大点对参与次数必须为正整数")
        if not 0.0 <= self.local_different_budget_fraction <= 1.0:
            raise ValueError("局部异实例预算比例必须位于[0,1]")
        if not 0 <= self.crossing_consensus_boundary_pair_count <= self.consensus_boundary_pair_count:
            raise ValueError("多方向交叉共识边界预算必须包含在共识边界预算内")
        long_same_fractions = (
            self.long_same_endpoint_fraction,
            self.long_same_spatial_fraction,
            self.long_same_small_group_fraction,
            self.long_same_random_fraction,
        )
        if any(not 0.0 <= value <= 1.0 for value in long_same_fractions):
            raise ValueError("长程同实例四类采样比例必须位于[0,1]")
        if abs(sum(long_same_fractions) - 1.0) > 1e-6:
            raise ValueError("长程同实例四类采样比例之和必须为1")
        if self.long_same_candidate_cache_size <= 0:
            raise ValueError("长程同实例候选缓存容量必须为正整数")
        if self.strong_augmentation_ramp_epochs <= 0:
            raise ValueError("强增强渐入轮数必须为正整数")
        if (
            self.warmup_epochs + self.strong_augmentation_ramp_epochs
            > self.progressive_end_epoch
        ):
            raise ValueError("强增强渐入必须在渐进阶段结束前完成")
        augmentation_probabilities = (
            self.strong_point_dropout_max,
            self.strong_block_dropout_probability,
            self.consensus_boundary_dropout_scale,
            self.consensus_core_dropout_scale,
            self.intersection_hard_dropout_scale,
            self.max_core_group_block_dropout_fraction,
            self.stable_point_dropout_max_final,
            self.stable_block_dropout_probability_final,
        )
        if any(not 0.0 <= value <= 1.0 for value in augmentation_probabilities):
            raise ValueError("C2R增强概率与缩放必须位于[0,1]")
        if not (
            0.0 < self.strong_block_size_fraction_min
            <= self.strong_block_size_fraction_max <= 1.0
        ):
            raise ValueError("C2R块增强尺寸范围不合法")
        if self.strong_foreground_noise_std < 0.0:
            raise ValueError("C2R前景噪声不能为负")
        if not (
            self.stable_point_dropout_max_final <= self.strong_point_dropout_max
            and self.stable_block_dropout_probability_final
            <= self.strong_block_dropout_probability
            and self.stable_foreground_noise_std_final
            <= self.strong_foreground_noise_std
        ):
            raise ValueError("stable最终增强强度不能高于渐进期强度")
        if not 0.0 <= self.inference_interface_probability_weight <= 1.0:
            raise ValueError("推理接口概率权重必须位于[0,1]")
        interface_threshold = (
            self.inference_interface_probability_weight
            * self.inference_core_relation_probability
            + (1.0 - self.inference_interface_probability_weight)
            * self.inference_relation_probability
        )
        if self.inference_single_candidate_probability < interface_threshold:
            raise ValueError("推理唯一候选阈值不能低于普通接口合并阈值")
        if self.graph_source_must_bonus < 0.0 or self.graph_source_cannot_penalty < 0.0:
            raise ValueError("图来源奖励/惩罚必须为非负数")

    def stage(self, epoch: int) -> str:
        if epoch <= self.warmup_epochs:
            return "consensus_warmup"
        if epoch <= self.progressive_end_epoch:
            return "region_progressive"
        return "stable_refinement"

    def learning_rate_for_epoch(self, epoch: int) -> float:
        if epoch >= self.final_lr_epoch:
            return self.final_learning_rate
        if epoch > self.progressive_end_epoch:
            return self.stable_learning_rate
        if epoch >= self.progressive_lr_decay_epoch:
            return self.progressive_late_learning_rate
        if epoch > self.warmup_epochs:
            return self.progressive_early_learning_rate
        return self.learning_rate

    def graph_refresh_due(self, epoch: int) -> bool:
        if (
            epoch <= self.warmup_epochs
            or epoch > self.max_epochs
            or epoch > self.region_acceptance_end_epoch
        ):
            return False
        if epoch <= self.progressive_end_epoch:
            progressive_start = self.warmup_epochs + 1
            return (
                epoch == self.progressive_end_epoch
                or (epoch - progressive_start) % self.progressive_graph_interval == 0
            )
        stable_start = self.progressive_end_epoch + 1
        return (
            epoch == self.max_epochs
            or (epoch - stable_start) % self.stable_graph_interval == 0
        )

    def validation_due(self, epoch: int) -> bool:
        """常规十轮验证，并额外观察两次阶段切换后的即时表现。"""
        return (
            epoch % self.validation_interval == 0
            or epoch == self.warmup_epochs + min(6, self.progressive_graph_interval + 1)
            or epoch == self.progressive_end_epoch + 1
        )

    def progressive_fraction(self, epoch: int) -> float:
        if epoch <= self.warmup_epochs:
            return 0.0
        span = max(self.loss_ramp_end_epoch - self.warmup_epochs, 1)
        return min(max((epoch - self.warmup_epochs) / span, 0.0), 1.0)

    def boundary_backbone_gradient_scale(self, epoch: int) -> float:
        """边界头始终训练，但其共享主干梯度在渐进阶段逐步关闭。"""
        if not self.boundary_gradient_gate_enabled:
            return 1.0
        return 1.0 - self.progressive_fraction(epoch)

    def warmup_seed_pair_count(self) -> int:
        return (
            self.local_pair_count
            + self.long_same_pair_count
            + self.long_different_pair_count
        )

    def seed_pair_count(self, epoch: int) -> int:
        stage = self.stage(epoch)
        if stage == "consensus_warmup":
            return self.warmup_seed_pair_count()
        if stage == "region_progressive":
            return self.progressive_seed_pair_count
        return self.stable_seed_pair_count

    def seed_pair_components(self, epoch: int) -> Tuple[int, int, int]:
        """按显式基线比例拆分local/长程同类/长程异类预算。"""
        total = self.seed_pair_count(epoch)
        baseline = max(self.warmup_seed_pair_count(), 1)
        local = int(round(total * self.local_pair_count / baseline))
        long_same = int(round(total * self.long_same_pair_count / baseline))
        long_different = total - local - long_same
        return local, long_same, long_different

    def region_pair_count(self, epoch: int) -> int:
        stage = self.stage(epoch)
        if stage == "consensus_warmup":
            return 0
        if stage == "region_progressive":
            return self.progressive_region_pair_count
        return self.stable_region_pair_count

    def region_sampling_fractions(self, stable_mode: bool) -> Dict[str, float]:
        prefix = "stable" if stable_mode else "progressive"
        return {
            "conflict_positive": float(getattr(
                self, f"{prefix}_region_conflict_positive_fraction"
            )),
            "conflict_negative": float(getattr(
                self, f"{prefix}_region_conflict_negative_fraction"
            )),
            "bottleneck_positive": float(getattr(
                self, f"{prefix}_region_bottleneck_positive_fraction"
            )),
            "replay_same": float(getattr(
                self, f"{prefix}_region_replay_same_fraction"
            )),
            "replay_different": float(getattr(
                self, f"{prefix}_region_replay_different_fraction"
            )),
        }

    def region_policy(self, stable_mode: bool) -> RegionDecisionPolicy:
        """返回当前阶段完整的区域裁决策略。

        渐进阶段直接返回基线；稳定阶段只叠加 :class:`StageDelta` 的差量。
        阶段差异因此只存在于 StageDelta 一处，不必比对两份完整元组。
        """
        if not stable_mode:
            return self.progressive_region_policy
        delta = self.stable_region_policy
        return replace(
            self.progressive_region_policy,
            relation_probability=delta.relation_probability,
            margin=delta.margin,
            maximum_cannot_link_ratio=delta.maximum_cannot_link_ratio,
            reliable_separation_cannot_link_ratio=(
                delta.reliable_separation_cannot_link_ratio
            ),
            acceptance_quota=delta.acceptance_quota,
            allow_new_instances=delta.allow_new_instances,
        )

    def loss_weights(self, epoch: int) -> Dict[str, float]:
        progress = self.progressive_fraction(epoch)
        region_weight = self.lambda_region_max * progress
        return {
            "seed": self.lambda_seed,
            "boundary": self.lambda_boundary,
            "region": region_weight,
        }

    def with_updates(self, **updates: Any) -> "C2RConfig":
        config = replace(self, **updates)
        config.validate()
        return config

    def as_serializable_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        for key, value in tuple(result.items()):
            if isinstance(value, Path):
                result[key] = str(value)
        return result


CFG = C2RConfig()
CFG.validate()


def run_self_test() -> None:
    assert CFG.stage(30) == "consensus_warmup"
    assert CFG.stage(31) == "region_progressive"
    assert CFG.stage(80) == "region_progressive"
    assert CFG.stage(81) == "stable_refinement"
    assert CFG.stage(100) == "stable_refinement"
    refresh_epochs = [
        epoch for epoch in range(1, CFG.max_epochs + 1)
        if CFG.graph_refresh_due(epoch)
    ]
    assert refresh_epochs[:3] == [31, 36, 41]
    assert refresh_epochs[-3:] == [91, 96, 100]
    assert len(refresh_epochs) == 16
    expected_learning_rates = {
        30: 3e-4, 31: 2e-4, 60: 2e-4, 61: 1e-4,
        80: 1e-4, 81: 3e-5, 90: 3e-5, 91: 1e-5, 100: 1e-5,
    }
    for epoch, expected in expected_learning_rates.items():
        assert CFG.learning_rate_for_epoch(epoch) == expected
    assert CFG.progressive_fraction(30) == 0.0
    assert CFG.progressive_fraction(60) == 1.0
    assert CFG.boundary_backbone_gradient_scale(30) == 1.0
    assert CFG.boundary_backbone_gradient_scale(45) == 0.5
    assert CFG.boundary_backbone_gradient_scale(60) == 0.0
    assert CFG.boundary_backbone_gradient_scale(100) == 0.0
    assert CFG.loss_weights(60)["region"] == 1.0
    assert CFG.loss_weights(100)["region"] == 1.0
    assert CFG.validation_due(36) and CFG.validation_due(81)
    assert set(CFG.loss_weights(60)) == {"seed", "boundary", "region"}
    total_pair_budget = CFG.warmup_seed_pair_count()
    assert total_pair_budget == 12_288
    assert CFG.seed_pair_count(30) == 12_288
    assert CFG.seed_pair_count(31) == 12_288
    assert CFG.seed_pair_count(81) == 12_288
    assert CFG.region_pair_count(30) == 0
    assert CFG.region_pair_count(31) == 4_096
    assert CFG.region_pair_count(81) == 4_096
    assert CFG.seed_pair_components(81) == (6_144, 4_096, 2_048)
    assert CFG.long_same_pair_count == 4_096
    assert CFG.long_different_pair_count == 2_048
    import math
    assert abs(math.cos(math.radians(
        CFG.inference_pca_merge_max_normal_angle_degrees
    )) - math.cos(math.radians(25.0))) < 1e-8
    assert CFG.inference_pca_merge_max_centroid_normal_projection == 3.0
    assert (
        CFG.consensus_boundary_pair_count <= CFG.local_pair_count
    )
    print("C2R 100-epoch schedule self-test passed.")
    print("stages: 1-30 / 31-80 / 81-100")
    print("graph refreshes:", refresh_epochs)
    print("seed pair budget:", total_pair_budget)
    print("post-warmup combined budget:", (
        CFG.seed_pair_count(60) + CFG.region_pair_count(60)
    ))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "self-test":
        run_self_test()
    else:
        raise SystemExit("用法：python c2r_config.py self-test")
