import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from soft_dtw_cuda import SoftDTW

# 解决某些环境下的 OpenMP 冲突问题
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


class ImprovedDTWGuidedSegLoss(nn.Module):
    """
    重构版：DTW 注意力引导的分割损失函数 (DTW Attention Loss)

    核心逻辑：
    不再使用 DTW 生成伪标签（避免与真实 GT 冲突），而是将 DTW 相似度作为空间注意力权重。
    对于波形极度相似但网络预测错误的区域（困难样本），给予更重的惩罚。
    """

    def __init__(self, target_waveform, gamma=0.1, beta=1.0, loss_weight=1.0, attention_scale=1.0, device='cpu',
                 epsilon=1e-8):
        """
        参数:
            attention_scale (float): 注意力放大系数。设为 1.0 时，最相似的困难样本的 Loss 会被放大 2 倍 (1 + 1.0)。
        """
        super().__init__()
        if not isinstance(target_waveform, torch.Tensor):
            raise TypeError("target_waveform 必须是一个 torch.Tensor")

        self.target_waveform = target_waveform.to(device)
        self.beta = beta
        self.loss_weight = loss_weight
        self.attention_scale = attention_scale  # 新增：控制注意力惩罚的力度
        self.epsilon = epsilon
        self.device = device

        # 初始化SoftDTW
        self.soft_dtw = SoftDTW(use_cuda=False, gamma=gamma, normalize=False)

        # 预先对目标波形进行Z-score归一化
        mean_target = torch.mean(self.target_waveform)
        std_target = torch.std(self.target_waveform)
        if std_target < self.epsilon:
            self.normalized_target = torch.zeros_like(self.target_waveform)
        else:
            self.normalized_target = (self.target_waveform - mean_target) / std_target

        self.target_expanded = self.normalized_target.unsqueeze(0).unsqueeze(2)

    def forward(self, y_prob_timeseries, gt_mask, image_timeseries, nir_band_idx, red_band_idx):
        """
        前向传播
        【注意】：新增了 gt_mask 参数，这是人工标注的真实标签！
        """
        # 0. 输入有效性检查
        if torch.isnan(y_prob_timeseries).any() or torch.isinf(y_prob_timeseries).any():
            y_prob_timeseries = torch.nan_to_num(y_prob_timeseries, nan=0.0)

        if torch.isnan(image_timeseries).any() or torch.isinf(image_timeseries).any():
            image_timeseries = torch.nan_to_num(image_timeseries, nan=0.0)

        B, T, C, H, W = image_timeseries.shape

        # ==========================================
        # 阶段一：计算影像的 DTW 相似度 (作为先验知识，无需梯度)
        # ==========================================
        with torch.no_grad():
            # 1. 计算 NDVI 并清理异常值
            nir_ts = image_timeseries[:, :, nir_band_idx, :, :]
            red_ts = image_timeseries[:, :, red_band_idx, :, :]
            denominator_ndvi = (nir_ts + red_ts).clamp(min=self.epsilon)
            ndvi_timeseries = (nir_ts - red_ts) / denominator_ndvi
            ndvi_timeseries = torch.nan_to_num(ndvi_timeseries, nan=0.0, posinf=1.0, neginf=-1.0)

            # 2. Z-score 归一化
            pixel_ndvi_ts = ndvi_timeseries.permute(0, 2, 3, 1).reshape(B * H * W, T)
            mean_pred = torch.mean(pixel_ndvi_ts, dim=1, keepdim=True)
            std_pred = torch.std(pixel_ndvi_ts, dim=1, keepdim=True).clamp_(min=self.epsilon)
            normalized_pred = torch.nan_to_num((pixel_ndvi_ts - mean_pred) / std_pred, nan=0.0)

            # 3. 计算 Soft-DTW 距离
            target_expanded_batch = self.target_expanded.expand(B * H * W, -1, -1)
            dtw_scores = self.soft_dtw(normalized_pred.unsqueeze(2), target_expanded_batch)
            dtw_map = torch.nan_to_num(dtw_scores, nan=float('inf')).view(B, H, W).clamp(min=0)

            # 4. 将 DTW 距离转换为 0~1 的相似度图 (Similarity Map)
            dtw_map_flat = dtw_map.view(B, -1)
            batch_min = torch.min(dtw_map_flat, dim=1, keepdim=True)[0].view(B, 1, 1)
            batch_max = torch.max(dtw_map_flat, dim=1, keepdim=True)[0].view(B, 1, 1)
            denominator_minmax = (batch_max - batch_min).clamp(min=self.epsilon)

            normalized_dtw_map = ((dtw_map - batch_min) / denominator_minmax).clamp(0, 1)

            # 相似度图：1 代表波形和目标极度相似，0 代表完全不像
            similarity_map = (1.0 - normalized_dtw_map) ** self.beta
            similarity_map = torch.nan_to_num(similarity_map, nan=0.0)

        # ==========================================
        # 阶段二：计算加权 BCE Loss (梯度连通区)
        # ==========================================

        # 1. 提取预测概率 (保持梯度)
        pred_prob_map = torch.mean(y_prob_timeseries, dim=1)
        pred_prob_map = pred_prob_map.clamp(min=self.epsilon, max=1.0 - self.epsilon)

        # 确保 gt_mask 和 pred_prob_map 形状一致 (B, H, W)
        if gt_mask.dim() == 4:  # 如果 gt_mask 是 (B, 1, H, W)
            gt_mask = gt_mask.squeeze(1)

        # 2. 核心大招：计算基础的、绝对正确的 BCE Loss！
        # 这个操作保证了网络的优化大方向 100% 听从真实标签 GT
        base_bce_loss = F.binary_cross_entropy(pred_prob_map, gt_mask.float(), reduction='none')

        #
        # 3. 施加 DTW 注意力权重！
        # 公式: Weight = 1.0 + (相似度 * 放大系数)
        # 如果波形极其相似 (similarity_map=1)，这里的权重就会变成 1.0 + 1.0 = 2.0
        # 如果波形完全不像 (similarity_map=0)，这里的权重就是 1.0 + 0 = 1.0 (保持普通 BCE)
        attention_weight = 1.0 + (similarity_map * self.attention_scale)

        # 4. 计算加权后的最终 Loss
        weighted_bce_loss = base_bce_loss * attention_weight

        final_loss = self.loss_weight * torch.mean(weighted_bce_loss)

        return final_loss