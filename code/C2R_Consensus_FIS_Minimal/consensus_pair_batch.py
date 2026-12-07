"""共识项目专用的点对批次。

基础 `SparsePairBatch` 只携带 `pair_type`，无法区分"多方向交叉 cannot-link"
与"普通局部 cannot-link"。实测两者对 clean 的正确率分别为 91.71% 与 87.40%，
需要不同的软目标，因此这里补充一个额外字段而不是改动被只读复用的 DSR 类。

`to()` 必须重写：父类的 `to()` 只搬运它自己认识的字段，附加字段会被丢弃。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import torch

from consensus_base import BASE_C2R_DIR
from c2r_reuse import SparsePairBatch


# 局部负点对子类型。0=普通近距离cannot-link，1=多方向交叉cannot-link。
LOCAL_DIFFERENT_ORDINARY = 0
LOCAL_DIFFERENT_CROSSING = 1
LOCAL_DIFFERENT_DANGEROUS = 2  # 可靠性筛选后按当前Student误连概率挖掘


@dataclass
class ConsensusPairBatch(SparsePairBatch):
    local_different_kind: torch.Tensor

    def to(self, device: torch.device) -> "ConsensusPairBatch":
        moved = super().to(device)
        return ConsensusPairBatch(
            batch_index=moved.batch_index,
            index_i=moved.index_i,
            index_j=moved.index_j,
            relation_a=moved.relation_a,
            relation_b=moved.relation_b,
            source_target=moved.source_target,
            source_confidence=moved.source_confidence,
            core_pair_mask=moved.core_pair_mask,
            visibility_weight=moved.visibility_weight,
            visible_endpoint_count=moved.visible_endpoint_count,
            pair_type=moved.pair_type,
            spatial_shape=moved.spatial_shape,
            statistics=moved.statistics,
            local_different_kind=self.local_different_kind.to(device),
        )

    def validate(self) -> None:
        super().validate()
        if self.local_different_kind.numel() != len(self):
            raise ValueError("local_different_kind 长度与点对数不一致")


def run_self_test() -> None:
    batch = ConsensusPairBatch(
        batch_index=torch.zeros(3, dtype=torch.long),
        index_i=torch.tensor([0, 1, 2]),
        index_j=torch.tensor([1, 2, 3]),
        relation_a=torch.tensor([1.0, 0.0, 0.0]),
        relation_b=torch.tensor([1.0, 0.0, 0.0]),
        source_target=torch.tensor([1.0, 0.0, 0.0]),
        source_confidence=torch.ones(3),
        core_pair_mask=torch.ones(3),
        visibility_weight=torch.ones(3),
        visible_endpoint_count=torch.full((3,), 2),
        pair_type=torch.tensor([0, 1, 1], dtype=torch.long),
        spatial_shape=(8, 8, 8),
        statistics=[{}],
        local_different_kind=torch.tensor([0, 1, 0], dtype=torch.long),
    )
    batch.validate()
    moved = batch.to(torch.device("cpu"))
    assert isinstance(moved, ConsensusPairBatch)
    moved.validate()
    assert torch.equal(moved.local_different_kind, batch.local_different_kind)
    # 附加字段必须真的被搬运，否则损失端会静默退化成"全部按普通负对处理"。
    assert moved.local_different_kind.numel() == 3
    print("Consensus pair batch self-test passed.")
    print("local_different_kind:", moved.local_different_kind.tolist())


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "self-test":
        run_self_test()
    else:
        raise SystemExit("用法：python consensus_pair_batch.py self-test")
