import argparse
from typing import Optional, Sequence

import torch
import torch.nn as nn

from dsr_config import CFG


SUPPORTED_NORMS = (
    "group",
    "instance",
    "batch",
    "none",
)


def choose_group_count(
    num_channels: int,
    requested_groups: int,
) -> int:
    """
    为 GroupNorm 自动选择合法分组数。

    要求：
        1. 分组数不超过 requested_groups；
        2. num_channels 能被分组数整除；
        3. 在满足条件的情况下尽量选择较大的分组数。

    示例：
        channels=16, requested=8 -> 8组
        channels=12, requested=8 -> 6组
        channels=6,  requested=8 -> 6组
    """
    if num_channels <= 0:
        raise ValueError(
            f"num_channels 必须大于 0，收到 {num_channels}"
        )

    if requested_groups <= 0:
        raise ValueError(
            "requested_groups 必须大于 0，"
            f"收到 {requested_groups}"
        )

    maximum_groups = min(
        num_channels,
        requested_groups,
    )

    for group_count in range(
        maximum_groups,
        0,
        -1,
    ):
        if num_channels % group_count == 0:
            return group_count

    # 理论上不会执行到这里，因为 1 一定是所有整数的因数。
    return 1


def make_norm_3d(
    num_channels: int,
    norm_type: str = "group",
    requested_groups: Optional[int] = None,
) -> nn.Module:
    """
    创建三维归一化层。

    DSR-FIS 默认使用 GroupNorm，因为 batch_size=1。
    """
    if norm_type not in SUPPORTED_NORMS:
        raise ValueError(
            f"norm_type 必须是 {SUPPORTED_NORMS} 之一，"
            f"收到 {norm_type}"
        )

    if requested_groups is None:
        requested_groups = CFG.group_norm_groups

    if norm_type == "group":
        group_count = choose_group_count(
            num_channels=num_channels,
            requested_groups=requested_groups,
        )

        return nn.GroupNorm(
            num_groups=group_count,
            num_channels=num_channels,
            eps=1e-5,
            affine=True,
        )

    if norm_type == "instance":
        return nn.InstanceNorm3d(
            num_features=num_channels,
            eps=1e-5,
            affine=True,
            track_running_stats=False,
        )

    if norm_type == "batch":
        return nn.BatchNorm3d(
            num_features=num_channels,
            eps=1e-5,
            momentum=0.1,
            affine=True,
            track_running_stats=True,
        )

    return nn.Identity()


class ConvNormAct3D(nn.Module):
    """
    Conv3d + Normalization + ReLU。

    这是新网络中最基础的卷积单元。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
        norm_type: str = "group",
        requested_groups: Optional[int] = None,
        use_activation: bool = True,
    ):
        super().__init__()

        if padding is None:
            padding = (
                dilation * (kernel_size - 1) // 2
            )

        # 使用归一化层时，卷积偏置没有必要。
        use_bias = norm_type == "none"

        self.conv = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=use_bias,
        )

        self.norm = make_norm_3d(
            num_channels=out_channels,
            norm_type=norm_type,
            requested_groups=requested_groups,
        )

        if use_activation:
            self.activation = nn.ReLU(
                inplace=True
            )
        else:
            self.activation = nn.Identity()

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_normal_(
            self.conv.weight,
            mode="fan_out",
            nonlinearity="relu",
        )

        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)

        if isinstance(
            self.norm,
            (
                nn.GroupNorm,
                nn.InstanceNorm3d,
                nn.BatchNorm3d,
            ),
        ):
            if self.norm.weight is not None:
                nn.init.ones_(self.norm.weight)

            if self.norm.bias is not None:
                nn.init.zeros_(self.norm.bias)

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:
        output = self.conv(inputs)
        output = self.norm(output)
        output = self.activation(output)

        return output


class UNetConvBlock3D(nn.Module):
    """
    3D-UNet 编码器的连续卷积块。

    对应原 single_layers.py 中的 unetConv2，
    但所有 BatchNorm3d 均替换为可配置归一化层。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        number_of_convolutions: int = 2,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        norm_type: str = "group",
        requested_groups: Optional[int] = None,
    ):
        super().__init__()

        if number_of_convolutions <= 0:
            raise ValueError(
                "number_of_convolutions 必须大于 0"
            )

        layers = []

        current_in_channels = in_channels

        for convolution_index in range(
            number_of_convolutions
        ):
            current_stride = (
                stride
                if convolution_index == 0
                else 1
            )

            layers.append(
                ConvNormAct3D(
                    in_channels=current_in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=current_stride,
                    padding=padding,
                    norm_type=norm_type,
                    requested_groups=requested_groups,
                    use_activation=True,
                )
            )

            current_in_channels = out_channels

        self.block = nn.Sequential(*layers)

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:
        return self.block(inputs)


class FullScaleFusion3D(nn.Module):
    """
    将多个相同空间尺寸的特征拼接并融合。

    后续 3D-UNet3+ 解码器的每一级都将收到来自多个尺度的特征，
    拼接后由该模块完成 Conv + GroupNorm + ReLU。
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        norm_type: str = "group",
        requested_groups: Optional[int] = None,
    ):
        super().__init__()

        self.fusion = ConvNormAct3D(
            in_channels=input_channels,
            out_channels=output_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            norm_type=norm_type,
            requested_groups=requested_groups,
            use_activation=True,
        )

    @staticmethod
    def _check_feature_shapes(
        features: Sequence[torch.Tensor],
    ) -> None:
        if len(features) == 0:
            raise ValueError(
                "FullScaleFusion3D 至少需要一个输入特征"
            )

        reference_shape = features[0].shape

        for index, feature in enumerate(
            features[1:],
            start=1,
        ):
            if feature.ndim != 5:
                raise ValueError(
                    f"第 {index} 个特征不是五维 Tensor"
                )

            if (
                feature.shape[0]
                != reference_shape[0]
            ):
                raise ValueError(
                    "参与融合的特征 batch size 不一致"
                )

            if (
                feature.shape[-3:]
                != reference_shape[-3:]
            ):
                raise ValueError(
                    "参与融合的特征空间尺寸不一致："
                    f"{feature.shape[-3:]} != "
                    f"{reference_shape[-3:]}"
                )

    def forward(
        self,
        *features: torch.Tensor,
    ) -> torch.Tensor:
        self._check_feature_shapes(features)

        concatenated = torch.cat(
            features,
            dim=1,
        )

        return self.fusion(concatenated)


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
    torch.manual_seed(CFG.random_seed)

    expected_groups = {
        6: 6,
        12: 6,
        16: 8,
        32: 8,
        64: 8,
        80: 8,
        256: 8,
    }

    for channels, expected in expected_groups.items():
        actual = choose_group_count(
            num_channels=channels,
            requested_groups=CFG.group_norm_groups,
        )

        if actual != expected:
            raise AssertionError(
                f"channels={channels} 时应选择 {expected} 组，"
                f"实际为 {actual} 组"
            )

    encoder_block = UNetConvBlock3D(
        in_channels=1,
        out_channels=16,
        number_of_convolutions=2,
        norm_type="group",
    )

    encoder_block.train()

    inputs = torch.randn(
        1,
        1,
        16,
        16,
        16,
        requires_grad=True,
    )

    outputs = encoder_block(inputs)

    if outputs.shape != (1, 16, 16, 16, 16):
        raise AssertionError(
            f"编码器输出形状错误：{outputs.shape}"
        )

    loss = outputs.square().mean()
    loss.backward()

    if inputs.grad is None:
        raise AssertionError(
            "梯度没有传播回输入"
        )

    if not torch.isfinite(inputs.grad).all():
        raise AssertionError(
            "输入梯度中出现 NaN 或 Inf"
        )

    batch_norm_count = count_modules(
        encoder_block,
        nn.BatchNorm3d,
    )

    group_norm_count = count_modules(
        encoder_block,
        nn.GroupNorm,
    )

    if batch_norm_count != 0:
        raise AssertionError(
            "GroupNorm 编码器中仍存在 BatchNorm3d"
        )

    if group_norm_count != 2:
        raise AssertionError(
            "两层卷积块中应包含两个 GroupNorm"
        )

    # 验证 GroupNorm 在 train/eval 下不依赖运行均值。
    encoder_block.eval()

    with torch.no_grad():
        eval_output = encoder_block(
            inputs.detach()
        )

    encoder_block.train()

    with torch.no_grad():
        train_output = encoder_block(
            inputs.detach()
        )

    if not torch.allclose(
        eval_output,
        train_output,
        atol=1e-6,
        rtol=1e-5,
    ):
        raise AssertionError(
            "GroupNorm 在 train/eval 模式下结果不一致"
        )

    # 测试 UNet3+ 的多尺度特征融合。
    fusion = FullScaleFusion3D(
        input_channels=5 * 16,
        output_channels=80,
        norm_type="group",
    )

    features = [
        torch.randn(
            1,
            16,
            8,
            8,
            8,
        )
        for _ in range(5)
    ]

    fusion_output = fusion(*features)

    if fusion_output.shape != (1, 80, 8, 8, 8):
        raise AssertionError(
            f"融合层输出形状错误：{fusion_output.shape}"
        )

    if count_modules(fusion, nn.BatchNorm3d) != 0:
        raise AssertionError(
            "融合层中仍存在 BatchNorm3d"
        )

    print("DSR layer self-test passed.")
    print(
        "encoder output shape:",
        tuple(outputs.shape),
    )
    print(
        "fusion output shape :",
        tuple(fusion_output.shape),
    )
    print(
        "GroupNorm modules   :",
        group_norm_count,
    )
    print(
        "BatchNorm3d modules :",
        batch_norm_count,
    )
    print(
        "group mapping       :",
        expected_groups,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DSR-FIS 网络基础层自检"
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