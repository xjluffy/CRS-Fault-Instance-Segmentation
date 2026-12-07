import argparse
from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dsr_config import CFG
from dsr_layers import (
    ConvNormAct3D,
    FullScaleFusion3D,
    UNetConvBlock3D,
)


def resize_feature_3d(
    feature: torch.Tensor,
    target_size: Sequence[int],
) -> torch.Tensor:
    """
    将三维特征调整到指定空间大小。

    下采样：
        自适应最大池化，对应原始 UNet3+ 的 MaxPool3d。

    上采样：
        三线性插值，对应原始 UNet3+ 的 trilinear Upsample。

    实例标签不会经过这个函数，只有连续特征会插值。
    """
    source_size = tuple(feature.shape[-3:])
    target_size = tuple(int(value) for value in target_size)

    if source_size == target_size:
        return feature

    is_downsampling = all(
        source >= target
        for source, target in zip(
            source_size,
            target_size,
        )
    )

    if is_downsampling:
        return F.adaptive_max_pool3d(
            feature,
            output_size=target_size,
        )

    return F.interpolate(
        feature,
        size=target_size,
        mode="trilinear",
        align_corners=False,
    )


class ScaleProjection3D(nn.Module):
    """
    将任意尺度特征调整到目标尺寸，再投影到统一通道数。

    每条 UNet3+ 全尺度连接都使用一个独立的投影模块。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_type: str = "group",
    ):
        super().__init__()

        self.projection = ConvNormAct3D(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            norm_type=norm_type,
            requested_groups=CFG.group_norm_groups,
            use_activation=True,
        )

    def forward(
        self,
        feature: torch.Tensor,
        target_size: Sequence[int],
    ) -> torch.Tensor:
        resized = resize_feature_3d(
            feature,
            target_size,
        )

        return self.projection(resized)


class UNet3PlusBackbone3D(nn.Module):
    """
    轻量三维 UNet3+ 主干。

    输出：
        [B,16,D,H,W]

    该类只负责特征提取，不包含实例标签和损失函数。
    """

    def __init__(
        self,
        input_channels: int = 1,
        output_channels: int = 16,
        norm_type: str = "group",
    ):
        super().__init__()

        self.input_channels = input_channels
        self.output_channels = output_channels
        self.norm_type = norm_type

        # 与原 3D-UNet3+ 完全一致的编码器通道。
        self.encoder_channels: Tuple[int, ...] = (
            16,
            32,
            64,
            128,
            256,
        )

        self.cat_channels = self.encoder_channels[0]
        self.cat_blocks = 5
        self.fusion_channels = (
            self.cat_channels * self.cat_blocks
        )

        # --------------------------------------------------
        # Encoder
        # --------------------------------------------------
        self.encoder1 = UNetConvBlock3D(
            in_channels=input_channels,
            out_channels=self.encoder_channels[0],
            number_of_convolutions=2,
            norm_type=norm_type,
        )

        self.encoder2 = UNetConvBlock3D(
            in_channels=self.encoder_channels[0],
            out_channels=self.encoder_channels[1],
            number_of_convolutions=2,
            norm_type=norm_type,
        )

        self.encoder3 = UNetConvBlock3D(
            in_channels=self.encoder_channels[1],
            out_channels=self.encoder_channels[2],
            number_of_convolutions=2,
            norm_type=norm_type,
        )

        self.encoder4 = UNetConvBlock3D(
            in_channels=self.encoder_channels[2],
            out_channels=self.encoder_channels[3],
            number_of_convolutions=2,
            norm_type=norm_type,
        )

        self.encoder5 = UNetConvBlock3D(
            in_channels=self.encoder_channels[3],
            out_channels=self.encoder_channels[4],
            number_of_convolutions=2,
            norm_type=norm_type,
        )

        self.max_pool = nn.MaxPool3d(
            kernel_size=2,
            stride=2,
        )

        # --------------------------------------------------
        # Decoder stage hd4
        #
        # h1、h2、h3、h4、hd5 -> hd4
        # --------------------------------------------------
        self.h1_to_hd4 = ScaleProjection3D(
            self.encoder_channels[0],
            self.cat_channels,
            norm_type,
        )

        self.h2_to_hd4 = ScaleProjection3D(
            self.encoder_channels[1],
            self.cat_channels,
            norm_type,
        )

        self.h3_to_hd4 = ScaleProjection3D(
            self.encoder_channels[2],
            self.cat_channels,
            norm_type,
        )

        self.h4_to_hd4 = ScaleProjection3D(
            self.encoder_channels[3],
            self.cat_channels,
            norm_type,
        )

        self.hd5_to_hd4 = ScaleProjection3D(
            self.encoder_channels[4],
            self.cat_channels,
            norm_type,
        )

        self.fusion_hd4 = FullScaleFusion3D(
            input_channels=self.fusion_channels,
            output_channels=self.fusion_channels,
            norm_type=norm_type,
        )

        # --------------------------------------------------
        # Decoder stage hd3
        #
        # h1、h2、h3、hd4、hd5 -> hd3
        # --------------------------------------------------
        self.h1_to_hd3 = ScaleProjection3D(
            self.encoder_channels[0],
            self.cat_channels,
            norm_type,
        )

        self.h2_to_hd3 = ScaleProjection3D(
            self.encoder_channels[1],
            self.cat_channels,
            norm_type,
        )

        self.h3_to_hd3 = ScaleProjection3D(
            self.encoder_channels[2],
            self.cat_channels,
            norm_type,
        )

        self.hd4_to_hd3 = ScaleProjection3D(
            self.fusion_channels,
            self.cat_channels,
            norm_type,
        )

        self.hd5_to_hd3 = ScaleProjection3D(
            self.encoder_channels[4],
            self.cat_channels,
            norm_type,
        )

        self.fusion_hd3 = FullScaleFusion3D(
            input_channels=self.fusion_channels,
            output_channels=self.fusion_channels,
            norm_type=norm_type,
        )

        # --------------------------------------------------
        # Decoder stage hd2
        #
        # h1、h2、hd3、hd4、hd5 -> hd2
        # --------------------------------------------------
        self.h1_to_hd2 = ScaleProjection3D(
            self.encoder_channels[0],
            self.cat_channels,
            norm_type,
        )

        self.h2_to_hd2 = ScaleProjection3D(
            self.encoder_channels[1],
            self.cat_channels,
            norm_type,
        )

        self.hd3_to_hd2 = ScaleProjection3D(
            self.fusion_channels,
            self.cat_channels,
            norm_type,
        )

        self.hd4_to_hd2 = ScaleProjection3D(
            self.fusion_channels,
            self.cat_channels,
            norm_type,
        )

        self.hd5_to_hd2 = ScaleProjection3D(
            self.encoder_channels[4],
            self.cat_channels,
            norm_type,
        )

        self.fusion_hd2 = FullScaleFusion3D(
            input_channels=self.fusion_channels,
            output_channels=self.fusion_channels,
            norm_type=norm_type,
        )

        # --------------------------------------------------
        # Decoder stage hd1
        #
        # h1、hd2、hd3、hd4、hd5 -> hd1
        # --------------------------------------------------
        self.h1_to_hd1 = ScaleProjection3D(
            self.encoder_channels[0],
            self.cat_channels,
            norm_type,
        )

        self.hd2_to_hd1 = ScaleProjection3D(
            self.fusion_channels,
            self.cat_channels,
            norm_type,
        )

        self.hd3_to_hd1 = ScaleProjection3D(
            self.fusion_channels,
            self.cat_channels,
            norm_type,
        )

        self.hd4_to_hd1 = ScaleProjection3D(
            self.fusion_channels,
            self.cat_channels,
            norm_type,
        )

        self.hd5_to_hd1 = ScaleProjection3D(
            self.encoder_channels[4],
            self.cat_channels,
            norm_type,
        )

        self.fusion_hd1 = FullScaleFusion3D(
            input_channels=self.fusion_channels,
            output_channels=self.fusion_channels,
            norm_type=norm_type,
        )

        # 对应原模型的 outconv1：80 -> 16。
        self.output_projection = nn.Conv3d(
            in_channels=self.fusion_channels,
            out_channels=output_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )

        self._reset_output_projection()

    def _reset_output_projection(self) -> None:
        nn.init.kaiming_normal_(
            self.output_projection.weight,
            mode="fan_out",
            nonlinearity="linear",
        )

        if self.output_projection.bias is not None:
            nn.init.zeros_(
                self.output_projection.bias
            )

    def forward_features(
        self,
        inputs: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        返回各级特征，主要用于结构检查和调试。
        """
        # --------------------------------------------------
        # Encoder
        # --------------------------------------------------
        h1 = self.encoder1(inputs)

        h2 = self.encoder2(
            self.max_pool(h1)
        )

        h3 = self.encoder3(
            self.max_pool(h2)
        )

        h4 = self.encoder4(
            self.max_pool(h3)
        )

        hd5 = self.encoder5(
            self.max_pool(h4)
        )

        # --------------------------------------------------
        # Decoder hd4
        # --------------------------------------------------
        target_hd4 = h4.shape[-3:]

        hd4 = self.fusion_hd4(
            self.h1_to_hd4(h1, target_hd4),
            self.h2_to_hd4(h2, target_hd4),
            self.h3_to_hd4(h3, target_hd4),
            self.h4_to_hd4(h4, target_hd4),
            self.hd5_to_hd4(hd5, target_hd4),
        )

        # --------------------------------------------------
        # Decoder hd3
        # --------------------------------------------------
        target_hd3 = h3.shape[-3:]

        hd3 = self.fusion_hd3(
            self.h1_to_hd3(h1, target_hd3),
            self.h2_to_hd3(h2, target_hd3),
            self.h3_to_hd3(h3, target_hd3),
            self.hd4_to_hd3(hd4, target_hd3),
            self.hd5_to_hd3(hd5, target_hd3),
        )

        # --------------------------------------------------
        # Decoder hd2
        # --------------------------------------------------
        target_hd2 = h2.shape[-3:]

        hd2 = self.fusion_hd2(
            self.h1_to_hd2(h1, target_hd2),
            self.h2_to_hd2(h2, target_hd2),
            self.hd3_to_hd2(hd3, target_hd2),
            self.hd4_to_hd2(hd4, target_hd2),
            self.hd5_to_hd2(hd5, target_hd2),
        )

        # --------------------------------------------------
        # Decoder hd1
        # --------------------------------------------------
        target_hd1 = h1.shape[-3:]

        hd1 = self.fusion_hd1(
            self.h1_to_hd1(h1, target_hd1),
            self.hd2_to_hd1(hd2, target_hd1),
            self.hd3_to_hd1(hd3, target_hd1),
            self.hd4_to_hd1(hd4, target_hd1),
            self.hd5_to_hd1(hd5, target_hd1),
        )

        backbone_output = self.output_projection(hd1)

        return {
            "h1": h1,
            "h2": h2,
            "h3": h3,
            "h4": h4,
            "hd5": hd5,
            "hd4": hd4,
            "hd3": hd3,
            "hd2": hd2,
            "hd1": hd1,
            "backbone_output": backbone_output,
        }

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_features(
            inputs
        )["backbone_output"]


class EmbeddingHead3D(nn.Module):
    """
    将 UNet3+ 的 16 通道输出转换为 6 维实例嵌入。

    结构对应原模型：

        Conv 16 -> 12
        GroupNorm
        ReLU
        Conv 12 -> 6

    最后一层不使用激活和归一化，因为损失函数依赖嵌入的
    欧氏距离和绝对尺度。
    """

    def __init__(
        self,
        in_channels: int = 16,
        hidden_channels: int = 12,
        embedding_dim: int = 6,
        norm_type: str = "group",
    ):
        super().__init__()

        self.embedding_dim = embedding_dim

        self.hidden_projection = ConvNormAct3D(
            in_channels=in_channels,
            out_channels=hidden_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            norm_type=norm_type,
            requested_groups=CFG.group_norm_groups,
            use_activation=True,
        )

        self.embedding_projection = nn.Conv3d(
            in_channels=hidden_channels,
            out_channels=embedding_dim,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        self._reset_embedding_projection()

    def _reset_embedding_projection(self) -> None:
        nn.init.kaiming_normal_(
            self.embedding_projection.weight,
            mode="fan_out",
            nonlinearity="linear",
        )

        if self.embedding_projection.bias is not None:
            nn.init.zeros_(
                self.embedding_projection.bias
            )

    def forward(
        self,
        features: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.hidden_projection(features)
        embedding = self.embedding_projection(hidden)

        return embedding


class DSRUNet3Plus(nn.Module):
    """
    DSR-FIS 使用的 Student/Teacher 网络。

    输入：
        [B,1,D,H,W] 二值断层体或增强后的断层体。

    输出：
        [B,6,D,H,W] 嵌入特征。

    注意：
        forward() 不接受标签，也不返回损失。
    """

    def __init__(
        self,
        input_channels: int = CFG.input_channels,
        embedding_dim: int = CFG.embedding_dim,
        norm_type: str = "group",
    ):
        super().__init__()

        self.input_channels = input_channels
        self.embedding_dim = embedding_dim

        self.backbone = UNet3PlusBackbone3D(
            input_channels=input_channels,
            output_channels=16,
            norm_type=norm_type,
        )

        self.embedding_head = EmbeddingHead3D(
            in_channels=16,
            hidden_channels=12,
            embedding_dim=embedding_dim,
            norm_type=norm_type,
        )

    def _validate_input(
        self,
        inputs: torch.Tensor,
    ) -> None:
        if inputs.ndim != 5:
            raise ValueError(
                "模型输入必须是 [B,C,D,H,W]，"
                f"实际形状为 {tuple(inputs.shape)}"
            )

        if inputs.shape[1] != self.input_channels:
            raise ValueError(
                f"模型要求 {self.input_channels} 个输入通道，"
                f"实际为 {inputs.shape[1]}"
            )

        if min(inputs.shape[-3:]) < 16:
            raise ValueError(
                "每个空间维度至少为 16，"
                f"实际为 {tuple(inputs.shape[-3:])}"
            )

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_input(inputs)

        features = self.backbone(inputs)
        embedding = self.embedding_head(features)

        return embedding


def count_modules(
    model: nn.Module,
    module_type: type,
) -> int:
    return sum(
        1
        for module in model.modules()
        if isinstance(module, module_type)
    )


def run_self_test() -> None:
    """
    使用 16³ 小体数据完成结构与反向传播检查。

    不直接测试 128³，避免自检阶段占用过多显存或内存。
    """
    torch.manual_seed(CFG.random_seed)

    model = DSRUNet3Plus(
        input_channels=1,
        embedding_dim=6,
        norm_type="group",
    )

    model.train()

    inputs = torch.randn(
        1,
        1,
        16,
        16,
        16,
        requires_grad=True,
    )

    embedding = model(inputs)

    expected_shape = (
        1,
        CFG.embedding_dim,
        16,
        16,
        16,
    )

    if embedding.shape != expected_shape:
        raise AssertionError(
            f"嵌入输出形状错误："
            f"{tuple(embedding.shape)} != {expected_shape}"
        )

    if not torch.isfinite(embedding).all():
        raise AssertionError(
            "嵌入输出包含 NaN 或 Inf"
        )

    loss = embedding.square().mean()
    loss.backward()

    if inputs.grad is None:
        raise AssertionError(
            "梯度没有传播回模型输入"
        )

    if not torch.isfinite(inputs.grad).all():
        raise AssertionError(
            "输入梯度包含 NaN 或 Inf"
        )

    batch_norm_count = count_modules(
        model,
        nn.BatchNorm3d,
    )

    group_norm_count = count_modules(
        model,
        nn.GroupNorm,
    )

    if batch_norm_count != 0:
        raise AssertionError(
            "DSRUNet3Plus 中仍存在 BatchNorm3d"
        )

    if group_norm_count == 0:
        raise AssertionError(
            "DSRUNet3Plus 中没有 GroupNorm"
        )

    # forward 只允许一个输入，验证模型不能接收标签。
    fake_label = torch.zeros(
        1,
        16,
        16,
        16,
        dtype=torch.long,
    )

    label_was_rejected = False

    try:
        model(inputs.detach(), fake_label)
    except TypeError:
        label_was_rejected = True

    if not label_was_rejected:
        raise AssertionError(
            "模型 forward 不应接受实例标签"
        )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("DSRUNet3Plus self-test passed.")
    print(
        "input shape          :",
        tuple(inputs.shape),
    )
    print(
        "embedding shape      :",
        tuple(embedding.shape),
    )
    print(
        "embedding dimension  :",
        model.embedding_dim,
    )
    print(
        "GroupNorm modules    :",
        group_norm_count,
    )
    print(
        "BatchNorm3d modules  :",
        batch_norm_count,
    )
    print(
        "total parameters     :",
        total_parameters,
    )
    print(
        "trainable parameters :",
        trainable_parameters,
    )
    print(
        "label input rejected :",
        label_was_rejected,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DSR 3D-UNet3+ 模型自检"
    )

    parser.add_argument(
        "action",
        choices=("self-test",),
    )

    args = parser.parse_args()

    if args.action == "self-test":
        run_self_test()


if __name__ == "__main__":
    main()