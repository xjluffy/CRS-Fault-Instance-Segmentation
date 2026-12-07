from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from consensus_base import BASE_C2R_DIR
from c2r_config import CFG as BASE_CFG, C2RConfig


PROJECT_ROOT = BASE_C2R_DIR.parent.parent

# 两阶段Seed点对总预算。渐进切换期间也必须守恒，否则点对预算会随
# 课程漂移，实验结果不再可比。
SEED_PAIR_BUDGET = 12288


@dataclass(frozen=True)
class ConsensusConfig:
    """100轮严格双源共识训练的独立配置。

    未在这里重新定义的网络、数据与推理参数只读继承当前C2R基线，
    训练阶段、损失、学习率、增强和采样课程则由本项目独立拥有。
    """

    base: C2RConfig = field(
        default_factory=lambda: BASE_CFG.with_updates(
            # 更保守的核心建图、传播与边界放行阈值，只影响验证/测试推理。
            inference_core_relation_probability=0.88,
            inference_relation_probability=0.75,
            # 保留边界过滤，避免少量交叉误连使整片断层合并。
            inference_core_max_boundary_probability=0.4,
            inference_component_merge_enabled=False,
            # 原接口合并前后各8步；合并为一次传播，保持总步数预算。
            inference_propagation_steps=16,
            use_ema_teacher=False,
            inference_pca_merge_relation_veto_enabled=False,
        ),
        repr=False,
    )
    project_name: str = "C2R_Consensus_FIS_Minimal"
    # v13：最佳Student；边界只辅助点对概率；正对有限间隔；可靠危险负边混合采样。
    # v12：取消关系标量硬冻结，保留取值约束；其余沿用v11。
    # v11：第20轮后冻结Student/Teacher关系标量；L_sep改为交叉负对专用
    # Huber间隔；困难同实例项改为local/long分别Top-K后等权。
    # v10：L_sep改为交叉负对/长程负对逐类等权，避免容易的长程负对
    # 掩盖交叉区域仍未分开的事实；关闭早停以完整观察100轮训练。
    # v9：加入直接嵌入分离、余弦困难同实例约束和交叉候选一圈扩展。
    # v8：提高边界损失权重、补足严格共识交叉负对，推理采用更保守阈值并
    # 允许模型低关系概率否决PCA几何合并；训练只保留可逆空间变换。
    # v7：100轮统一使用固定混合点对分布；epoch只改变随机抽样结果，
    # 不再改变local/long或正/负关系比例。
    # v6：修正Seed正/负侧归一化与困难同实例可见性加权，并把边界几何
    # 排除改为26邻域密度+相反方向成对支撑的联合判定。旧版本检查点拒绝
    # 静默续训。
    # 先前版本还包含针对consensus01后期过分割的优化（五类Seed软目标、困难同实例
    # 尾部、瓶颈点对、负对复用上限、关系参数约束、核心受限软标签边界、
    # 学习率提前下降+渐变课程、早停）。旧版本检查点拒绝静默续训。
    consensus_design_version: int = 15
    output_root: Path = PROJECT_ROOT / "net_result" / "C2R_Consensus_FIS_Minimal"

    max_epochs: int = 100
    weak_end_epoch: int = 30
    light_end_epoch: int = 70
    validation_interval: int = 10

    weak_learning_rate: float = 3e-4
    light_learning_rate: float = 1e-4
    strong_learning_rate: float = 3e-5
    lambda_seed: float = 1.0
    lambda_boundary: float = 0.75
    lambda_separation: float = 0.20
    separation_cosine_margin: float = 0.20

    # 学习率时间轴与采样/增强时间轴解耦。证据：best_epoch=20，而
    # 旧课程的学习率、采样、增强同时在31轮切换，无法做因果归因。
    learning_rate_decay_epochs: Tuple[int, int] = (20, 60)
    # 仅供关闭strong_augmentation_from_start后的增强回退课程使用；
    # Seed采样不再读取这个值。
    curriculum_transition_epochs: int = 10
    # 0表示关闭早停：本实验固定完整运行100轮，用于观察后半程趋势。
    early_stopping_patience_epochs: int = 30

    # 1-100轮固定混合预算：local内部固定预留1024个近距离负对，
    # 等分为交叉cannot-link与普通cannot-link；总目标约10240正/2048负。
    fixed_local_pair_count: int = 5120
    fixed_long_same_pair_count: int = 6144
    fixed_long_different_pair_count: int = 1024
    fixed_local_different_pair_count: int = 1024

    # True时先保证交叉负对配额；False时从交叉/普通cannot-link合并池
    # 随机抽取，仍保留每条点对的crossing/ordinary类型。
    prioritize_crossing_negative_pairs: bool = True

    # 明确取消普通点对的单端点复用硬上限；None会写入超参数作为可审计事实。
    maximum_pairs_per_endpoint: Optional[int] = None

    # 但困难局部负点对必须限制端点复用。证据：取消上限后第31轮起
    # maximum_endpoint_reuse从9.9升到15.2，端点覆盖率反而从14.76%降到14.20%，
    # 少数边界端点被反复当作切割证据。
    local_different_endpoint_reuse_cap: Optional[int] = 6
    # 点对监督消融：False允许核心外A/B一致关系；边界监督独立控制。
    seed_core_only: bool = True
    supervision_mode: str = "consensus"
    relation_ablation_mode: str = "legacy"
    # 共同A/B一致候选池上的核心筛选/数量匹配对照，与关系尺度消融互斥。
    core_ablation_mode: str = "legacy"

    # 狭窄连接（连通瓶颈）处的同实例点对预算。局部同实例度为1或2的
    # must-link边即单个体素宽的颈部，断掉它就等于把一个断层切成两段。
    # 默认回到主基线；瓶颈去除实验通过CLI显式传入0。
    fixed_bottleneck_same_pair_count: int = 512
    bottleneck_max_instance_degree: int = 2

    # 五类Seed软目标可靠度。target = 0.5 + reliability*(hard_target-0.5)。
    # 默认值来自40体对clean的实测（net_result/C2R_PSEUDO_PAIR_RELATION_ANALYSIS）：
    #   local_strict_core_same      99.74% 正确
    #   long_strict_core_same       98.23% 正确
    #   local_strict_crossing_diff  91.71% 正确 -> 目标 p_same = 0.14
    #   local_strict_ordinary_diff  87.40% 正确 -> 目标 p_same = 0.18
    #   long_strict_core_different  99.42% 正确
    # 局部负关系不是"几乎一定错"，而是约1/8会与clean冲突，因此不能再给0.025。
    seed_target_reliability_local_same: float = 0.95
    seed_target_reliability_long_same: float = 0.95
    seed_target_reliability_local_crossing_different: float = 0.72
    seed_target_reliability_local_ordinary_different: float = 0.64
    seed_target_reliability_long_different: float = 0.95

    # 五类关系的损失权重。正侧合计1.0、负侧合计1.0，保持
    # 原先的正负等权；真正的改变来自软目标本身。
    seed_class_weight_local_same: float = 0.50
    seed_class_weight_long_same: float = 0.50
    seed_class_weight_local_crossing_different: float = 0.30
    seed_class_weight_local_ordinary_different: float = 0.20
    seed_class_weight_long_different: float = 0.50

    # 高可靠同实例点对的困难尾部均值，专门保护连通瓶颈。
    seed_hard_same_weight: float = 0.25
    seed_hard_same_top_fraction: float = 0.15
    # 仅约束尚未达到足够相似性的正对；BCE仍监督其关系概率。
    seed_positive_cosine_margin: float = 0.80
    # 原有交叉配额不变；仅普通局部负预算的一半用于可靠易误连负边。

    # 关系全局参数 s、b、gamma 的取值约束与冻结。证据：epoch20->100
    # 三者从 (7.300, -0.756, 2.459) 漂移到 (5.917, -2.131, 3.327)，
    # 全部关系概率整体下移，固定的推理阈值因此拒绝越来越多同实例边。
    # 全程学习三个关系标量，仍在每次优化后投影回原有取值区间。
    relation_parameter_freeze_epoch: Optional[int] = None
    relation_constraint_mode: str = "baseline"
    relation_bias_min: float = -1.5
    relation_bias_max: float = 2.0
    relation_scale_min: float = 4.0
    relation_scale_max: float = 12.0
    boundary_penalty_min: float = 0.5
    boundary_penalty_max: float = 3.0

    # 边界监督限制到严格共识核心。实测20个训练体：只有78.7%的共识
    # 边界正体素落在核心内，核心膨胀1圈后恢复到96.5%，故默认膨胀1圈。
    boundary_core_only: bool = True
    boundary_core_dilation: int = 1
    # 软边界标签，替代硬性1/0。边界正体素每体仅约115个，硬标签方差极高。
    boundary_positive_target: float = 0.85
    boundary_negative_target: float = 0.10
    # L_boundary内部先分别归一化边界/内部体素，再按7:3组合。
    boundary_positive_loss_weight: float = 0.70
    boundary_negative_loss_weight: float = 0.30
    # 边界邻域不确定带宽度（体素），带内既不做正样本也不做负样本。
    boundary_ignore_band: int = 1
    # 几何端部必须同时满足3x3x3密度偏低，以及26邻域内相反方向的
    # 成对支撑较少。后者比只数六邻接轴更能兼容倾斜薄面。
    geometry_boundary_max_bidirectional_pairs: int = 1

    # 破坏性增强全部关闭；保留这些兼容字段是为了复用DSRTrainAugmentor
    # 的接口。实际训练只应用轴置换和翻转这两类可逆空间变换。
    light_point_dropout_max: float = 0.0
    light_block_dropout_probability: float = 0.0
    light_foreground_noise_std: float = 0.0
    strong_point_dropout_max: float = 0.0
    strong_block_dropout_probability: float = 0.0
    strong_foreground_noise_std: float = 0.0
    strong_augmentation_from_start: bool = True

    def __getattr__(self, name: str) -> Any:
        # copy.deepcopy重建模型时会先探测魔术属性，此时base字段可能还
        # 没写回对象。必须直接使用object访问，避免__getattr__递归。
        try:
            base = object.__getattribute__(self, "base")
        except AttributeError as error:
            raise AttributeError(name) from error
        return getattr(base, name)

    @property
    def warmup_epochs(self) -> int:
        """本项目没有按epoch切换的采样/可见性warmup。"""
        return 0

    def stage(self, epoch: int) -> str:
        if not 1 <= epoch <= self.max_epochs:
            raise ValueError(f"epoch必须位于[1,{self.max_epochs}]，得到{epoch}")
        if epoch <= self.weak_end_epoch:
            return "consensus_weak"
        if epoch <= self.light_end_epoch:
            return "consensus_light"
        return "consensus_strong"

    def _transition(self, epoch: int, boundary: int) -> float:
        """从boundary+1开始的线性渐变进度，0表示尚未开始、1表示已完成。"""
        span = max(int(self.curriculum_transition_epochs), 1)
        progress = (int(epoch) - int(boundary)) / float(span)
        return min(max(progress, 0.0), 1.0)

    def learning_rate_stage(self, epoch: int) -> str:
        first, second = (
            int(value) for value in self.learning_rate_decay_epochs
        )
        if epoch <= first:
            return "consensus_weak"
        if epoch <= second:
            return "consensus_light"
        return "consensus_strong"

    def learning_rate_for_epoch(self, epoch: int) -> float:
        stage = self.learning_rate_stage(epoch)
        if stage == "consensus_weak":
            return self.weak_learning_rate
        if stage == "consensus_light":
            return self.light_learning_rate
        return self.strong_learning_rate

    def validation_due(self, epoch: int) -> bool:
        return epoch % self.validation_interval == 0

    def seed_pair_components(self, epoch: int) -> Tuple[int, int, int]:
        self.stage(epoch)
        return (
            self.fixed_local_pair_count,
            self.fixed_long_same_pair_count,
            self.fixed_long_different_pair_count,
        )

    def seed_pair_count(self, epoch: int) -> int:
        return sum(self.seed_pair_components(epoch))

    def warmup_seed_pair_count(self) -> int:
        return sum(self.seed_pair_components(1))

    def progressive_fraction(self, epoch: int) -> float:
        # 本项目永不放入A/B关系冲突或非严格核心Seed。
        return 0.0

    def boundary_backbone_gradient_scale(self, epoch: int) -> float:
        self.stage(epoch)
        return 1.0

    def loss_weights(self, epoch: int) -> Dict[str, float]:
        self.stage(epoch)
        return {
            "seed": self.lambda_seed,
            "boundary": self.lambda_boundary,
            "separation": self.lambda_separation,
        }

    def augmentation_parameters(self, epoch: int) -> Dict[str, float]:
        self.stage(epoch)
        return {
            "point_dropout_max": 0.0,
            "block_dropout_probability": 0.0,
            "foreground_noise_std": 0.0,
            "ramp_progress": 0.0,
            "anneal_progress": 0.0,
        }

    def validate(self) -> None:
        if self.core_ablation_mode not in (
            "legacy", "strict_core", "ab_agreement", "random_matched",
        ):
            raise ValueError("未知核心筛选对照模式")
        if self.core_ablation_mode != "legacy":
            if self.relation_ablation_mode != "legacy" or self.supervision_mode != "consensus":
                raise ValueError("核心筛选对照不能与关系尺度或单源监督消融混用")
            if self.seed_core_only or not self.boundary_core_only:
                raise ValueError("核心对照由独立采样器筛选点对，要求seed_core_only=False且保留核心边界监督")
            if any((self.consensus_boundary_pair_count,
                    self.crossing_consensus_boundary_pair_count,
                    self.small_group_seed_budget_fraction)):
                raise ValueError("核心对照仅使用五类关系；请通过core_ablation.py构造实验配置")
        if self.relation_ablation_mode not in (
            "legacy", "full", "local", "local_long_same",
            "local_long_different", "local_same",
        ):
            raise ValueError("未知关系类型消融模式")
        if self.relation_constraint_mode not in ("baseline", "no_bias", "no_gamma", "none"):
            raise ValueError("未知的关系参数约束模式")
        if not (0 < self.weak_end_epoch < self.light_end_epoch < self.max_epochs):
            raise ValueError("增强课程必须满足0<weak_end<light_end<max_epochs")
        if self.validation_interval <= 0:
            raise ValueError("validation_interval必须为正整数")
        if not (
            self.weak_learning_rate
            > self.light_learning_rate
            > self.strong_learning_rate
            > 0.0
        ):
            raise ValueError("三段学习率必须严格递减且大于0")
        first, second = (int(value) for value in self.learning_rate_decay_epochs)
        if not (0 < first < second < self.max_epochs):
            raise ValueError("学习率下降点必须满足0<first<second<max_epochs")
        if self.curriculum_transition_epochs < 0:
            raise ValueError("课程渐变轮数不能为负")
        if self.early_stopping_patience_epochs < 0:
            raise ValueError("早停耐心轮数不能为负")
        if self.lambda_seed <= 0 or min(self.lambda_boundary, self.lambda_separation) < 0:
            raise ValueError("Seed必须为正，边界与分离权重允许为0以进行消融")
        if not 0.0 < self.separation_cosine_margin <= 1.0:
            raise ValueError("嵌入分离余弦间隔必须位于(0,1]")
        if not self.separation_cosine_margin < self.seed_positive_cosine_margin < 1.0:
            raise ValueError("正余弦间隔必须大于负间隔且小于1")
        fixed = self.seed_pair_components(1)
        if any(value < 0 for value in fixed):
            raise ValueError("点对预算不能为负")
        if sum(fixed) != SEED_PAIR_BUDGET:
            raise ValueError(f"固定Seed点对总预算必须为{SEED_PAIR_BUDGET}")
        if self.fixed_local_different_pair_count > fixed[0]:
            raise ValueError("固定局部负点对预算不能超过local预算")
        if self.fixed_bottleneck_same_pair_count > fixed[0]:
            raise ValueError("瓶颈同实例点对预算不能超过local预算")
        if not isinstance(self.prioritize_crossing_negative_pairs, bool):
            raise ValueError("交叉负对优先开关必须为bool")
        if not isinstance(self.seed_core_only, bool):
            raise ValueError("Seed核心筛选开关必须为bool")
        if self.supervision_mode not in ("consensus", "pseudo_a", "pseudo_b", "joint"):
            raise ValueError("未知监督模式")
        if self.local_different_endpoint_reuse_cap is not None:
            if self.local_different_endpoint_reuse_cap <= 0:
                raise ValueError("困难负点对端点复用上限必须为正整数")
        if self.bottleneck_max_instance_degree <= 0:
            raise ValueError("瓶颈同实例度阈值必须为正整数")
        reliabilities = (
            self.seed_target_reliability_local_same,
            self.seed_target_reliability_long_same,
            self.seed_target_reliability_local_crossing_different,
            self.seed_target_reliability_local_ordinary_different,
            self.seed_target_reliability_long_different,
        )
        if any(not 0.0 < value <= 1.0 for value in reliabilities):
            raise ValueError("Seed软目标可靠度必须位于(0,1]")
        class_weights = (
            self.seed_class_weight_local_same,
            self.seed_class_weight_long_same,
            self.seed_class_weight_local_crossing_different,
            self.seed_class_weight_local_ordinary_different,
            self.seed_class_weight_long_different,
        )
        if any(value < 0.0 for value in class_weights):
            raise ValueError("Seed分类权重不能为负")
        if sum(class_weights) <= 0.0:
            raise ValueError("Seed分类权重合计必须为正")
        if not 0.0 <= self.seed_hard_same_weight <= 2.0:
            raise ValueError("困难同实例权重必须位于[0,2]")
        if not 0.0 < self.seed_hard_same_top_fraction <= 1.0:
            raise ValueError("困难同实例TopK比例必须位于(0,1]")
        if self.relation_parameter_freeze_epoch is not None and not (
            0 < self.relation_parameter_freeze_epoch <= self.max_epochs
        ):
            raise ValueError("关系参数冻结轮次必须位于[1,max_epochs]")
        if not self.relation_bias_min < self.relation_bias_max:
            raise ValueError("关系偏置上下界不合法")
        if not 0.0 < self.relation_scale_min < self.relation_scale_max:
            raise ValueError("关系缩放上下界不合法")
        if not 0.0 <= self.boundary_penalty_min < self.boundary_penalty_max:
            raise ValueError("边界惩罚上下界不合法")
        # 初始关系参数必须落在约束区间内，否则第1步就会被投影拽动。
        if not (
            self.relation_scale_min
            <= self.initial_relation_scale
            <= self.relation_scale_max
        ):
            raise ValueError("初始关系缩放必须位于约束区间内")
        if not (
            self.relation_bias_min
            <= self.initial_relation_bias
            <= self.relation_bias_max
        ):
            raise ValueError("初始关系偏置必须位于约束区间内")
        if not (
            self.boundary_penalty_min
            <= self.initial_boundary_penalty
            <= self.boundary_penalty_max
        ):
            raise ValueError("初始边界惩罚必须位于约束区间内")
        if self.boundary_core_dilation < 0 or self.boundary_ignore_band < 0:
            raise ValueError("边界膨胀与忽略带宽度不能为负")
        if not 0 <= self.geometry_boundary_max_bidirectional_pairs <= 13:
            raise ValueError("几何边界最大双向支撑对数必须位于[0,13]")
        if not 0.0 < self.boundary_positive_target < 1.0:
            raise ValueError("边界正目标必须位于(0,1)")
        if not 0.0 < self.boundary_negative_target < self.boundary_positive_target:
            raise ValueError("边界负目标必须位于(0,正目标)")
        boundary_loss_weights = (
            self.boundary_positive_loss_weight,
            self.boundary_negative_loss_weight,
        )
        if any(value < 0.0 for value in boundary_loss_weights):
            raise ValueError("边界内部正负权重不能为负")
        if abs(sum(boundary_loss_weights) - 1.0) > 1e-6:
            raise ValueError("边界内部正负权重之和必须为1")
        probabilities = (
            self.light_point_dropout_max,
            self.light_block_dropout_probability,
            self.strong_point_dropout_max,
            self.strong_block_dropout_probability,
        )
        if any(not 0.0 <= value < 1.0 for value in probabilities):
            raise ValueError("增强丢弃概率必须位于[0,1)")
        if not (
            self.light_point_dropout_max <= self.strong_point_dropout_max
            and self.light_block_dropout_probability
            <= self.strong_block_dropout_probability
            and self.light_foreground_noise_std
            <= self.strong_foreground_noise_std
        ):
            raise ValueError("轻量增强不能强于强增强")

    def with_updates(self, **updates: Any) -> "ConsensusConfig":
        own_names = {item.name for item in fields(self)} - {"base"}
        own_updates = {key: value for key, value in updates.items() if key in own_names}
        base_updates = {key: value for key, value in updates.items() if key not in own_names}
        updated_base = self.base.with_updates(**base_updates) if base_updates else self.base
        config = replace(self, base=updated_base, **own_updates)
        config.validate()
        return config

    def as_serializable_dict(self) -> Dict[str, Any]:
        result = self.base.as_serializable_dict()
        inactive_keys = {
            "inference_component_merge_steps",
            "inference_component_merge_min_support_fraction",
            "inference_interface_probability_weight",
            "inference_single_candidate_probability",
            "warmup_epochs", "progressive_end_epoch", "loss_ramp_end_epoch",
            "region_acceptance_end_epoch", "progressive_graph_interval",
            "stable_graph_interval", "learning_rate",
            "progressive_early_learning_rate", "progressive_late_learning_rate",
            "stable_learning_rate", "final_learning_rate",
            "progressive_lr_decay_epoch", "final_lr_epoch",
            "strong_augmentation_ramp_epochs",
            "stable_point_dropout_max_final",
            "stable_block_dropout_probability_final",
            "stable_foreground_noise_std_final",
            "progressive_seed_pair_count", "stable_seed_pair_count",
            "local_pair_count", "long_same_pair_count",
            "long_different_pair_count", "local_different_budget_fraction",
            "progressive_region_policy", "stable_region_policy",
            "persistence_refreshes", "candidate_match_iou",
            "candidate_expiry_refreshes", "progressive_region_pair_count",
            "stable_region_pair_count", "region_conflict_negative_min_confidence",
            "region_candidate_nearest_neighbors", "region_endpoint_maximum_reuse",
            "region_coverage_sampling_fraction", "region_hard_sampling_fraction",
            "region_random_sampling_fraction", "region_transitivity_weight",
            "maximum_region_transitivity_triplets", "lambda_region_max",
            "loss_design_version",
        }
        for key in tuple(result):
            if (
                key in inactive_keys
                or key.startswith("progressive_region_")
                or key.startswith("stable_region_")
            ):
                result.pop(key, None)
        result.update({
            "project_name": self.project_name,
            "training_mode": (
                "core_control_" + self.core_ablation_mode
                if self.core_ablation_mode != "legacy" else
                ("strict_consensus_only" if self.seed_core_only else "ab_agreement_pairs")
                if self.supervision_mode == "consensus" else "supervision_" + self.supervision_mode
            ),
            "supervision_mode": self.supervision_mode,
            "core_ablation_mode": self.core_ablation_mode,
            "core_ablation_protocol": (
                "legacy" if self.core_ablation_mode == "legacy" else
                "shared_ab_proposal_5class_count_match_v1"
            ),
            "relation_ablation_mode": self.relation_ablation_mode,
            "relation_ablation_budget_policy": (
                "legacy" if self.relation_ablation_mode == "legacy" else
                "12288_unique; per-body paired negative availability; local_same positive-only"
            ),
            "supervision_valid_domain": "binary_foreground_and_both_sources_labelled",
            "supervision_topology_policy": "reuse_geometry_recompute_mode_relations",
            "seed_core_only": self.seed_core_only,
            "consensus_design_version": self.consensus_design_version,
            "consensus_loss_design_version": 10,
            "inference_model_source": "student",
            "boundary_decision": "pair_probability_only",
            "seed_positive_cosine_margin": self.seed_positive_cosine_margin,
            "output_root": str(self.output_root),
            "max_epochs": self.max_epochs,
            "weak_end_epoch": self.weak_end_epoch,
            "light_end_epoch": self.light_end_epoch,
            "validation_interval": self.validation_interval,
            "weak_learning_rate": self.weak_learning_rate,
            "light_learning_rate": self.light_learning_rate,
            "strong_learning_rate": self.strong_learning_rate,
            "learning_rate_decay_epochs": list(self.learning_rate_decay_epochs),
            "curriculum_transition_epochs": self.curriculum_transition_epochs,
            "early_stopping_patience_epochs": self.early_stopping_patience_epochs,
            "lambda_seed": self.lambda_seed,
            "lambda_boundary": self.lambda_boundary,
            "lambda_separation": self.lambda_separation,
            "separation_cosine_margin": self.separation_cosine_margin,
            "lambda_region": 0.0,
            "strong_point_dropout_max": self.strong_point_dropout_max,
            "strong_block_dropout_probability": (
                self.strong_block_dropout_probability
            ),
            "strong_foreground_noise_std": self.strong_foreground_noise_std,
            "strong_augmentation_from_start": (
                self.strong_augmentation_from_start
            ),
            "light_point_dropout_max": self.light_point_dropout_max,
            "light_block_dropout_probability": (
                self.light_block_dropout_probability
            ),
            "light_foreground_noise_std": self.light_foreground_noise_std,
            "fixed_seed_pair_components": list(self.seed_pair_components(1)),
            "fixed_local_different_pair_count": (
                self.fixed_local_different_pair_count
            ),
            "prioritize_crossing_negative_pairs": (
                self.prioritize_crossing_negative_pairs
            ),
            "fixed_bottleneck_same_pair_count": (
                self.fixed_bottleneck_same_pair_count
            ),
            "bottleneck_max_instance_degree": (
                self.bottleneck_max_instance_degree
            ),
            "maximum_pairs_per_endpoint": None,
            "local_different_endpoint_reuse_cap": (
                self.local_different_endpoint_reuse_cap
            ),
            "seed_target_reliability_local_same": (
                self.seed_target_reliability_local_same
            ),
            "seed_target_reliability_long_same": (
                self.seed_target_reliability_long_same
            ),
            "seed_target_reliability_local_crossing_different": (
                self.seed_target_reliability_local_crossing_different
            ),
            "seed_target_reliability_local_ordinary_different": (
                self.seed_target_reliability_local_ordinary_different
            ),
            "seed_target_reliability_long_different": (
                self.seed_target_reliability_long_different
            ),
            "seed_class_weight_local_same": self.seed_class_weight_local_same,
            "seed_class_weight_long_same": self.seed_class_weight_long_same,
            "seed_class_weight_local_crossing_different": (
                self.seed_class_weight_local_crossing_different
            ),
            "seed_class_weight_local_ordinary_different": (
                self.seed_class_weight_local_ordinary_different
            ),
            "seed_class_weight_long_different": (
                self.seed_class_weight_long_different
            ),
            "seed_hard_same_weight": self.seed_hard_same_weight,
            "seed_hard_same_top_fraction": self.seed_hard_same_top_fraction,
            "relation_parameter_freeze_epoch": (
                self.relation_parameter_freeze_epoch
            ),
            "relation_bias_min": self.relation_bias_min,
            "relation_constraint_mode": self.relation_constraint_mode,
            "relation_bias_max": self.relation_bias_max,
            "relation_scale_min": self.relation_scale_min,
            "relation_scale_max": self.relation_scale_max,
            "boundary_penalty_min": self.boundary_penalty_min,
            "boundary_penalty_max": self.boundary_penalty_max,
            "boundary_core_only": self.boundary_core_only,
            "boundary_core_dilation": self.boundary_core_dilation,
            "boundary_positive_target": self.boundary_positive_target,
            "boundary_negative_target": self.boundary_negative_target,
            "boundary_positive_loss_weight": self.boundary_positive_loss_weight,
            "boundary_negative_loss_weight": self.boundary_negative_loss_weight,
            "boundary_ignore_band": self.boundary_ignore_band,
            "geometry_boundary_max_bidirectional_pairs": (
                self.geometry_boundary_max_bidirectional_pairs
            ),
            "boundary_backbone_gradient_scale": 1.0,
            "augmentation_curriculum": {
                "weak": self.augmentation_parameters(1),
                "light": self.augmentation_parameters(self.weak_end_epoch),
                "strong": self.augmentation_parameters(
                    self.light_end_epoch
                    + self.curriculum_transition_epochs
                ),
            },
        })
        return result


CFG = ConsensusConfig()
CFG.validate()


def run_self_test() -> None:
    assert CFG.stage(1) == CFG.stage(30) == "consensus_weak"
    assert CFG.stage(31) == CFG.stage(70) == "consensus_light"
    assert CFG.stage(71) == CFG.stage(100) == "consensus_strong"
    assert [CFG.learning_rate_for_epoch(epoch) for epoch in (1, 20, 21, 60, 61)] == [
        3e-4, 3e-4, 1e-4, 1e-4, 3e-5
    ]
    assert CFG.seed_pair_components(1) == (5120, 6144, 1024)
    assert CFG.seed_pair_components(30) == (5120, 6144, 1024)
    assert CFG.seed_pair_components(40) == (5120, 6144, 1024)
    assert CFG.seed_pair_components(100) == (5120, 6144, 1024)
    # 全程预算与类别比例固定。
    for epoch in range(1, 101):
        assert CFG.seed_pair_components(epoch) == (5120, 6144, 1024), epoch
    assert CFG.boundary_backbone_gradient_scale(100) == 1.0
    assert CFG.loss_weights(100) == {
        "seed": 1.0, "boundary": 0.75, "separation": 0.20,
    }
    assert CFG.maximum_pairs_per_endpoint is None
    assert CFG.local_different_endpoint_reuse_cap == 6
    # v3优化：五类软目标可靠度与类权重、困难尾部、关系参数约束、早停。
    # v5：块丢弃概率由0.50降为0.15，与点丢弃对齐（用户指定 2026-09-03）。
    assert CFG.consensus_design_version == 15
    assert CFG.separation_cosine_margin == 0.20
    assert CFG.relation_parameter_freeze_epoch is None
    assert not CFG.use_ema_teacher
    assert CFG.inference_core_max_boundary_probability == 0.4
    assert CFG.strong_point_dropout_max == 0.0
    assert CFG.strong_block_dropout_probability == 0.0
    seed_targets = {
        "local_same": 0.5 + 0.5 * CFG.seed_target_reliability_local_same,
        "long_same": 0.5 + 0.5 * CFG.seed_target_reliability_long_same,
        "local_crossing_different": (
            0.5 - 0.5 * CFG.seed_target_reliability_local_crossing_different
        ),
        "local_ordinary_different": (
            0.5 - 0.5 * CFG.seed_target_reliability_local_ordinary_different
        ),
        "long_different": (
            0.5 - 0.5 * CFG.seed_target_reliability_long_different
        ),
    }
    expected_targets = {
        "local_same": 0.975,
        "long_same": 0.975,
        "local_crossing_different": 0.14,
        "local_ordinary_different": 0.18,
        "long_different": 0.025,
    }
    assert all(
        abs(seed_targets[key] - expected) < 1e-9
        for key, expected in expected_targets.items()
    ), seed_targets
    assert (
        CFG.seed_class_weight_local_same
        + CFG.seed_class_weight_long_same
    ) == 1.0
    assert (
        CFG.seed_class_weight_local_crossing_different
        + CFG.seed_class_weight_local_ordinary_different
        + CFG.seed_class_weight_long_different
    ) == 1.0
    assert 0.0 < CFG.seed_hard_same_top_fraction <= 1.0
    assert CFG.relation_scale_min <= CFG.initial_relation_scale <= CFG.relation_scale_max
    assert CFG.relation_bias_min <= CFG.initial_relation_bias <= CFG.relation_bias_max
    assert (
        CFG.boundary_penalty_min
        <= CFG.initial_boundary_penalty
        <= CFG.boundary_penalty_max
    )
    assert CFG.boundary_core_only and CFG.boundary_core_dilation == 1
    assert CFG.boundary_positive_target == 0.85
    assert CFG.boundary_negative_target == 0.10
    assert CFG.boundary_positive_loss_weight == 0.70
    assert CFG.boundary_negative_loss_weight == 0.30
    assert CFG.boundary_ignore_band == 1
    assert CFG.geometry_boundary_max_bidirectional_pairs == 1
    assert CFG.early_stopping_patience_epochs == 30
    assert [epoch for epoch in range(1, 101) if CFG.validation_due(epoch)] == list(
        range(10, 101, 10)
    )
    # v8：所有破坏性增强归零，只剩DSRTrainAugmentor的可逆空间变换。
    for epoch in (1, 30, 31, 40, 70, 71, 80, 100):
        profile = CFG.augmentation_parameters(epoch)
        assert profile["point_dropout_max"] == 0.0
        assert profile["block_dropout_probability"] == 0.0
        assert profile["foreground_noise_std"] == 0.0
        assert profile["ramp_progress"] == 0.0
        assert profile["anneal_progress"] == 0.0
    print("Consensus-only config self-test passed.")
    print("stages: 1-30 weak / 31-70 light / 71-100 strong (仅学习率与点对课程)")
    print("augmentation   : invertible spatial transforms only")
    print("learning rates: 3e-4 (<=20) / 1e-4 (21-60) / 3e-5 (>60)")
    print("fixed pair components:", CFG.seed_pair_components(1))
    print("relation params   : freeze_epoch =", CFG.relation_parameter_freeze_epoch,
          "| s in", (CFG.relation_scale_min, CFG.relation_scale_max),
          "| b in", (CFG.relation_bias_min, CFG.relation_bias_max),
          "| gamma in", (CFG.boundary_penalty_min, CFG.boundary_penalty_max))
    print("boundary supervision: core_only =", CFG.boundary_core_only,
          "dilation =", CFG.boundary_core_dilation,
          "targets =", (CFG.boundary_positive_target, CFG.boundary_negative_target),
          "ignore_band =", CFG.boundary_ignore_band)
    print("early stopping patience:", CFG.early_stopping_patience_epochs, "epochs")


if __name__ == "__main__":
    run_self_test()
