import torch
import torch.nn as nn
import torch.nn.functional as F
from soft_dtw_cuda import SoftDTW


class SoftDTWWaveformLoss(nn.Module):
    """
    全量可微的 DTW 边界波形损失 (纯软形态学版)

    核心逻辑：使用 F.max_pool2d 代替不可微的硬掩码切分，
    使得边界提取、波形提取、SoftDTW 匹配全程梯度通畅。
    """

    def __init__(self, target_waveform, gamma=0.1, device='cpu', epsilon=1e-8):
        super().__init__()
        self.target_waveform = target_waveform.to(device)
        self.epsilon = epsilon
        self.device = device
        self.soft_dtw = SoftDTW(use_cuda=False, gamma=gamma, normalize=False)

    def forward(self, y_prob_timeseries, image_timeseries, nir_band_idx, red_band_idx):
        B, T, C, H, W = image_timeseries.shape
        if y_prob_timeseries.shape != (B, T, H, W):
            raise ValueError(f"y_prob_timeseries的形状应为 {[B, T, H, W]}, 但得到了 {y_prob_timeseries.shape}")

        # 1. 计算 NDVI
        nir_ts = image_timeseries[:, :, nir_band_idx, :, :]
        red_ts = image_timeseries[:, :, red_band_idx, :, :]
        ndvi_timeseries = (nir_ts - red_ts) / ((nir_ts + red_ts).clamp(min=0) + self.epsilon)

        # ==========================================
        # 2. 核心大招：可微分软边界提取
        # ==========================================
        # 将 B 和 T 维度合并以适应 2D Pooling 操作 (N, C, H, W)
        soft_mask_reshaped = y_prob_timeseries.view(B * T, 1, H, W)

        # 软腐蚀 1 次：利用负数的 Max-Pool 实现 Min-Pool
        eroded_once_reshaped = -F.max_pool2d(-soft_mask_reshaped, kernel_size=3, stride=1, padding=1)
        # 软腐蚀 2 次 (相当于掏空内部 2 个像素宽)
        eroded_twice_reshaped = -F.max_pool2d(-eroded_once_reshaped, kernel_size=3, stride=1, padding=1)

        # 软边界权重图 = 原始概率图 - 腐蚀后的概率图
        # (全程保留梯度回传！)
        boundary_mask_reshaped = soft_mask_reshaped - eroded_twice_reshaped

        # 恢复形状到 [B, T, H, W]
        boundary_mask = boundary_mask_reshaped.view(B, T, H, W)

        # ==========================================
        # 3. 提取边界波形 (注意力加权平均)
        # ==========================================
        # 边界越明显的像素，权重越大
        ndvi_on_boundary = ndvi_timeseries * boundary_mask

        # 逐时相计算边界 NDVI 的加权总和
        sum_of_ndvi_on_boundary = torch.sum(ndvi_on_boundary, dim=[2, 3])

        # 逐时相计算边界权重的总和 (分母)
        num_boundary_pixels = torch.sum(boundary_mask, dim=[2, 3])

        # 加权平均得到预测的边界波形 [B, T]
        predicted_waveform = sum_of_ndvi_on_boundary / (num_boundary_pixels + self.epsilon)

        # ==========================================
        # 4. 形状相似度计算与 SoftDTW (保持不变)
        # ==========================================
        mean_pred = torch.mean(predicted_waveform, dim=1, keepdim=True)
        std_pred = torch.std(predicted_waveform, dim=1, keepdim=True).clamp(min=self.epsilon)
        normalized_pred = (predicted_waveform - mean_pred) / std_pred

        mean_target = torch.mean(self.target_waveform)
        std_target = torch.std(self.target_waveform).clamp(min=self.epsilon)
        normalized_target = (self.target_waveform - mean_target) / std_target

        normalized_pred = normalized_pred.unsqueeze(2)
        normalized_target_batch = normalized_target.unsqueeze(0).unsqueeze(2).expand(B, -1, -1)

        # SoftDTW 将误差原路返回给 predicted_waveform -> boundary_mask -> y_prob
        loss_values = self.soft_dtw(normalized_pred, normalized_target_batch)

        return torch.mean(loss_values)