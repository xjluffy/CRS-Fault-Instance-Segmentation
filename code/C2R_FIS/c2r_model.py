from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from c2r_config import CFG, C2RConfig
from c2r_reuse import DSRUNet3Plus, SparsePairBatch


@dataclass
class C2ROutput:
    embedding: torch.Tensor
    boundary_logits: torch.Tensor

    @property
    def boundary_probability(self) -> torch.Tensor:
        return torch.sigmoid(self.boundary_logits)


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(max(float(value), 1e-6)))


class C2RUNet3Plus(nn.Module):
    """
    共享 3D-UNet3+ 主干 + 单位嵌入头 + 边界头。

    关系不依赖实例编号，也不使用手工距离间隔。边界概率只对局部关系
    提供可学习的抑制证据；Seed/Region关系损失读取它时默认截断梯度，
    边界头本身由显式边界损失训练。关系公式为
    relation_logit = s·cos(emb_i, emb_j) + b - gamma·B_ij·(1-0.5cos)，
    其中 s、gamma 经 softplus 保证为正。
    """

    def __init__(self, config: C2RConfig = CFG):
        super().__init__()
        self.config = config
        self.backbone = DSRUNet3Plus(
            input_channels=config.input_channels,
            embedding_dim=config.reused_embedding_dim,
            norm_type="group",
        )
        hidden = config.projection_hidden_dim
        groups = max(1, min(8, hidden))
        while hidden % groups != 0:
            groups -= 1
        self.projection = nn.Sequential(
            nn.Conv3d(config.reused_embedding_dim, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(groups, hidden),
            nn.SiLU(inplace=True),
            nn.Conv3d(hidden, config.embedding_dim, kernel_size=1, bias=True),
        )
        self.boundary_head = nn.Sequential(
            nn.Conv3d(config.reused_embedding_dim, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(groups, hidden),
            nn.SiLU(inplace=True),
            nn.Conv3d(hidden, 1, kernel_size=1, bias=True),
        )
        self.raw_relation_scale = nn.Parameter(torch.tensor(
            _inverse_softplus(config.initial_relation_scale), dtype=torch.float32
        ))
        self.relation_bias = nn.Parameter(torch.tensor(
            config.initial_relation_bias, dtype=torch.float32
        ))
        self.raw_boundary_penalty = nn.Parameter(torch.tensor(
            _inverse_softplus(config.initial_boundary_penalty), dtype=torch.float32
        ))

    @property
    def relation_scale(self) -> torch.Tensor:
        return F.softplus(self.raw_relation_scale) + 1e-4

    @property
    def boundary_penalty(self) -> torch.Tensor:
        return F.softplus(self.raw_boundary_penalty)

    def forward(
        self,
        inputs: torch.Tensor,
        boundary_backbone_gradient_scale: float = 1.0,
    ) -> C2ROutput:
        gradient_scale = float(boundary_backbone_gradient_scale)
        if not 0.0 <= gradient_scale <= 1.0:
            raise ValueError("边界分支的共享主干梯度比例必须位于[0,1]")
        shared_features = self.backbone(inputs)
        embedding = F.normalize(
            self.projection(shared_features), p=2, dim=1, eps=1e-6
        )
        detached_features = shared_features.detach()
        boundary_features = detached_features + gradient_scale * (
            shared_features - detached_features
        )
        boundary_logits = self.boundary_head(boundary_features)
        return C2ROutput(
            embedding=embedding,
            boundary_logits=boundary_logits,
        )

    @staticmethod
    def _gather_scalar_volume(
        volume: torch.Tensor,
        pairs: SparsePairBatch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if volume.ndim == 5 and volume.shape[1] == 1:
            volume = volume[:, 0]
        if volume.ndim != 4:
            raise ValueError("标量体必须为 [B,1,D,H,W] 或 [B,D,H,W]")
        flat = volume.reshape(volume.shape[0], -1)
        return (
            flat[pairs.batch_index, pairs.index_i],
            flat[pairs.batch_index, pairs.index_j],
        )

    def relation_logits(
        self,
        output: C2ROutput,
        pairs: SparsePairBatch,
        detach_boundary: bool = False,
    ) -> torch.Tensor:
        embedding_i, embedding_j = pairs.gather_embeddings(output.embedding)
        boundary_logit_i, boundary_logit_j = self._gather_scalar_volume(
            output.boundary_logits, pairs
        )
        return self.relation_logits_from_nodes(
            embedding_i,
            embedding_j,
            torch.sigmoid(boundary_logit_i),
            torch.sigmoid(boundary_logit_j),
            detach_boundary=detach_boundary,
        )

    def relation_logits_from_nodes(
        self,
        embedding_i: torch.Tensor,
        embedding_j: torch.Tensor,
        boundary_i: torch.Tensor,
        boundary_j: torch.Tensor,
        detach_boundary: bool = False,
    ) -> torch.Tensor:
        cosine = (embedding_i * embedding_j).sum(dim=-1).clamp(-1.0, 1.0)
        mean_boundary = 0.5 * (boundary_i + boundary_j)
        if detach_boundary:
            mean_boundary = mean_boundary.detach()
        boundary_modulation = 1.0 - 0.5 * cosine
        return (
            self.relation_scale * cosine
            + self.relation_bias
            - self.boundary_penalty * mean_boundary * boundary_modulation
        )

    def relation_probability_from_nodes(
        self,
        embedding_i: torch.Tensor,
        embedding_j: torch.Tensor,
        boundary_i: torch.Tensor,
        boundary_j: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.relation_logits_from_nodes(
            embedding_i, embedding_j, boundary_i, boundary_j
        )
        return torch.sigmoid(logits)


def run_self_test() -> None:
    torch.manual_seed(7)
    config = CFG.with_updates(volume_shape=(16, 16, 16))
    model = C2RUNet3Plus(config)
    inputs = torch.randn(1, 1, 16, 16, 16, requires_grad=True)
    output = model(inputs)
    assert output.embedding.shape == (1, config.embedding_dim, 16, 16, 16)
    assert output.boundary_logits.shape == (1, 1, 16, 16, 16)
    pairs = SparsePairBatch(
        batch_index=torch.zeros(2, dtype=torch.long),
        index_i=torch.tensor([0, 1]), index_j=torch.tensor([1, 2]),
        relation_a=torch.ones(2), relation_b=torch.ones(2),
        source_target=torch.ones(2), source_confidence=torch.ones(2),
        core_pair_mask=torch.ones(2), visibility_weight=torch.ones(2),
        visible_endpoint_count=torch.full((2,), 2),
        pair_type=torch.ones(2, dtype=torch.long),
        spatial_shape=(16, 16, 16), statistics=[],
    )
    assert torch.isfinite(model.relation_logits(output, pairs)).all()
    norms = torch.linalg.vector_norm(output.embedding, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=2e-5)
    loss = output.embedding.square().mean() + output.boundary_logits.square().mean()
    loss.backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert not any(isinstance(module, nn.BatchNorm3d) for module in model.modules())
    assert model.projection[0].in_channels == config.reused_embedding_dim == 16
    # 同等边界概率下，同向嵌入logit高、反向嵌入logit低。
    a = torch.ones(1, config.embedding_dim)
    b = torch.ones(1, config.embedding_dim)
    c = -torch.ones(1, config.embedding_dim)
    boundary = torch.full((1,), 0.5)
    aligned = model.relation_logits_from_nodes(a, b, boundary, boundary)
    opposed = model.relation_logits_from_nodes(a, c, boundary, boundary)
    assert float(aligned.detach()) > float(opposed.detach())
    # 梯度门控只切断边界损失到共享主干的路径，边界头仍正常更新。
    model.zero_grad(set_to_none=True)
    isolated = model(inputs.detach(), boundary_backbone_gradient_scale=0.0)
    isolated.boundary_logits.square().mean().backward()
    assert all(
        parameter.grad is None or not torch.count_nonzero(parameter.grad)
        for parameter in model.backbone.parameters()
    )
    assert model.boundary_head[-1].weight.grad is not None
    print("C2RUNet3Plus self-test passed.")
    print("shared feature dim:", config.reused_embedding_dim)
    print("embedding shape :", tuple(output.embedding.shape))
    print("boundary shape  :", tuple(output.boundary_logits.shape))
    print("relation scale  :", float(model.relation_scale.detach()))
    print("boundary penalty:", float(model.boundary_penalty.detach()))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "self-test":
        run_self_test()
    else:
        raise SystemExit("用法：python c2r_model.py self-test")
