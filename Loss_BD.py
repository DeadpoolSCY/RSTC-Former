import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BoundaryLoss(nn.Module):
    """
    用于图像分割的边界损失函数。
    该损失通过计算预测边界和真实边界之间的戴斯系数（Dice Coefficient）来得到。
    边界是通过从掩码的“膨胀”版本中减去其“腐蚀”版本来创建的。
    """

    def __init__(self, dilation_width: int = 3, reduction='mean'):
        """
        初始化函数。

        参数:
            dilation_width (int): 边界带的宽度。这个值将作为最大值池化的核大小。
                                  必须是奇数。
            reduction (str): 对一个批次（batch）的损失进行聚合的方式，
                             可选值为 'mean'（平均）或 'sum'（求和）。
        """
        # 调用父类 nn.Module 的构造函数
        super(BoundaryLoss, self).__init__()

        # 校验：膨胀/腐蚀的核宽度必须是奇数，这样才能保证对称性
        if dilation_width % 2 == 0:
            raise ValueError("dilation_width (膨胀宽度) 必须是奇数。")

        # 创建用于最大值池化的内核参数
        # kernel_size 和 padding 的设置可以保证输入和输出的图像尺寸保持不变
        self.kernel_size = dilation_width
        self.padding = (self.kernel_size - 1) // 2
        self.reduction = reduction

    def _get_boundary(self, mask: torch.Tensor) -> torch.Tensor:
        """
        使用可微分的操作来计算掩码的边界。

        参数:
            mask (torch.Tensor): 输入的掩码，可以是概率图（软掩码）或二值图（硬掩码）。
                                 形状应为: (B, 1, H, W)，B是批次大小, H是高, W是宽。

        返回:
            torch.Tensor: 计算得到的边界掩码。形状为: (B, 1, H, W)。
        """
        # 膨胀（Dilation）操作: 等效于一个核大小为 kernel_size，步长为1的最大值池化
        dilated = F.max_pool2d(mask, kernel_size=self.kernel_size, stride=1, padding=self.padding)

        # 腐蚀（Erosion）操作: 可以通过对负值取最大池化再取反来实现
        # 即: erosion(x) = -max_pool(-x)
        # 这种方法巧妙地利用了现有的可微分操作来完成腐蚀
        eroded = -F.max_pool2d(-mask, kernel_size=self.kernel_size, stride=1, padding=self.padding)

        # 边界 = 膨胀结果 - 腐蚀结果
        # 这个操作会留下一个厚度约等于 kernel_size 的环状区域
        boundary = dilated - eroded
        return boundary

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """
        计算边界损失的前向传播过程。

        参数:
            pred (torch.Tensor): 模型的预测输出，必须是经过 Sigmoid 激活函数后的概率值。
                                 形状: (B, 1, H, W)。
            gt (torch.Tensor): 真实的二值掩码标签。
                               形状: (B, 1, H, W)。
        """
        # 步骤 1: 分别计算预测掩码和真实标签的边界
        pred_boundary = self._get_boundary(pred)
        # 确保真实标签是浮点数类型，因为池化操作需要浮点数张量
        gt_boundary = self._get_boundary(gt.float())

        # 步骤 2: 计算边界之间的戴斯系数（Dice Coefficient）
        # 定义一个极小值 epsilon，以防止分母为零
        epsilon = 1e-6

        # 计算交集 (Intersection)
        # 对应元素相乘后，在空间维度（高和宽）上求和
        intersection = (pred_boundary * gt_boundary).sum(dim=(2, 3))

        # 计算面积之和 (Sum of areas)
        # 分别在空间维度上求和
        sum_areas = pred_boundary.sum(dim=(2, 3)) + gt_boundary.sum(dim=(2, 3))

        # 计算批次中每个样本的戴斯系数
        # Dice = (2 * |A ∩ B|) / (|A| + |B|)
        denominator = sum_areas + epsilon
        # 使用 clamp 保证分母最小为 epsilon，从而避免负数和零
        dice_coeff = (2. * intersection + epsilon) / torch.clamp(denominator, min=epsilon)

        # 步骤 3: 戴斯损失 (Dice Loss) 定义为 1 - 戴斯系数
        # 我们的目标是最大化 Dice 系数，等价于最小化 1 - Dice
        loss = 1. - dice_coeff

        # 根据指定的 reduction 方式对批次内的损失进行聚合
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


# --- 使用示例 ---
if __name__ == '__main__':
    # 假设有一个模型的输出和真实标签
    # 形状: B(批次大小), C(通道数), H(高), W(宽)
    batch_size = 4
    height, width = 256, 256

    # 模拟模型输出（经过sigmoid激活，值为0-1之间的概率）
    # requires_grad=True 表示需要为这个张量计算梯度
    y_pred = torch.rand(batch_size, 1, height, width, requires_grad=True)

    # 模拟真实标签（二值，0或1）
    # 创建一个简单的圆形作为真实地块
    y_true = torch.zeros(batch_size, 1, height, width)
    center_x, center_y, radius = width // 2, height // 2, 50
    # 使用 numpy 创建网格来快速生成圆形掩码
    x, y = np.ogrid[:height, :width]
    mask = (x - center_y) ** 2 + (y - center_x) ** 2 <= radius ** 2
    # 将 numpy 数组转换为 PyTorch 张量并赋值给 y_true
    y_true[:, 0, :, :] = torch.from_numpy(mask.astype(np.uint8))

    # 实例化损失函数，设定边界宽度为5个像素
    boundary_loss_fn = BoundaryLoss(dilation_width=5)

    # 计算损失值
    loss = boundary_loss_fn(y_pred, y_true)

    print(f"计算得到的边界损失 (Boundary Loss): {loss.item()}")

    # 演示反向传播过程，这是在训练中必须的步骤
    loss.backward()
    print("反向传播成功，梯度已计算。")
    print(f"预测张量 y_pred 的梯度形状: {y_pred.grad.shape}")
