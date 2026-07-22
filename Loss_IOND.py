import torch
import torch.nn as nn
import torch.nn.functional as F


class NDVIBoundaryLoss(nn.Module):
    """
    NDVI 四邻域边界规则损失 (梯度重连版)

    核心逻辑：在 no_grad 下执行严格的离散形态学规则，计算出物理违规的惩罚权重；
    然后将惩罚权重乘以带有梯度的预测概率，迫使网络降低违规边界的预测值。
    """

    def __init__(self, target_time_idx: int = 5, nir_band_idx: int = 3, red_band_idx: int = 2,
                 s: float = 0.1, threshold: float = 0.5):
        super(NDVIBoundaryLoss, self).__init__()
        self.target_time_idx = target_time_idx
        self.nir_band_idx = nir_band_idx
        self.red_band_idx = red_band_idx
        self.s = s
        self.threshold = threshold
        self.epsilon = 1e-8

        # 定义四邻域结构算子
        self.register_buffer('struct_kernel', torch.tensor([
            [0, 1, 0],
            [1, 1, 1],
            [0, 1, 0]
        ], dtype=torch.float32).reshape(1, 1, 3, 3))

    def _calculate_ndvi(self, image_4d):
        nir = image_4d[:, self.nir_band_idx, :, :]
        red = image_4d[:, self.red_band_idx, :, :]
        ndvi = (nir - red) / (nir + red + self.epsilon)
        return torch.clamp(ndvi, -1.0, 1.0).unsqueeze(1)  # (B, 1, H, W)

    def forward(self, pred_prob, image_series):
        device = pred_prob.device

        # 统一维度: 确保 pred_prob 是 (B, 1, H, W)
        if pred_prob.dim() == 3:
            pred_prob = pred_prob.unsqueeze(1)
        B, _, H, W = pred_prob.shape

        # ==========================================
        # 1. 规则判定区：计算物理惩罚 (脱离计算图)
        # ==========================================
        with torch.no_grad():
            img_at_t = image_series[:, self.target_time_idx]
            ndvi = self._calculate_ndvi(img_at_t)  # (B, 1, H, W)

            # 明确使用 .detach()，生成硬掩码用于寻找边界坐标
            mask_detached = (pred_prob > self.threshold).float().detach()

            def erode(x):
                return (F.conv2d(x, self.struct_kernel, padding=1) >= 5).float()

            def dilate(x):
                return (F.conv2d(x, self.struct_kernel, padding=1) >= 1).float()

            m_eroded_1 = erode(mask_detached)
            m_eroded_2 = erode(m_eroded_1)
            m_dilated_1 = dilate(mask_detached)

            l1_in = mask_detached - m_eroded_1
            l2_in = m_eroded_1 - m_eroded_2
            l1_out = m_dilated_1 - mask_detached

            def shift(x, dr, dc):
                pad = (max(0, dc), max(0, -dc), max(0, dr), max(0, -dr))
                shifted = F.pad(x, pad)[:, :, :H, :W]
                if dr == 1: return F.pad(x[:, :, :-1, :], (0, 0, 1, 0))
                if dr == -1: return F.pad(x[:, :, 1:, :], (0, 0, 0, 1))
                if dc == 1: return F.pad(x[:, :, :, :-1], (1, 0, 0, 0))
                if dc == -1: return F.pad(x[:, :, :, 1:], (0, 1, 0, 0))
                return x

            directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            diffs_stack = []

            for dr, dc in directions:
                val_p = ndvi
                val_out1 = shift(ndvi, -dr, -dc)
                val_in2 = shift(ndvi, dr, dc)

                valid_out_mask = shift(l1_out, dr, dc) * l1_in
                has_in2_mask = shift(l2_in, -dr, -dc) * valid_out_mask

                diff_a = (val_p + val_in2) / 2.0 - val_out1
                diff_b = val_p - val_out1

                current_dir_diff = torch.where(has_in2_mask > 0.5, diff_a, diff_b)
                current_dir_diff = torch.where(valid_out_mask > 0.5, current_dir_diff,
                                               torch.tensor(-99.0, device=device))
                diffs_stack.append(current_dir_diff)

            # 获取各个方向最大的违规差异
            all_dirs_diffs = torch.cat(diffs_stack, dim=1)
            max_diff, _ = torch.max(all_dirs_diffs, dim=1, keepdim=True)

            s_t = torch.tensor(self.s, device=device)
            C = (-1.0 / s_t) * torch.log(s_t)
            tanh_arg = C * (max_diff - s_t)

            # 算出物理规则惩罚力度 pointwise_penalty (0~1)
            pointwise_penalty = 0.5 - 0.5 * torch.tanh(tanh_arg)

        # ==========================================
        # 2. 梯度连通区：惩罚加权
        # ==========================================
        boundary_mask = l1_in  # 同样是没梯度的常数掩码

        # violation_mask = ((max_diff < self.s).float()) * boundary_mask #260315 2357修改

        # if not (violation_mask > 0.5).any():
        #     return torch.tensor(0.0, device=device, requires_grad=True)#260316 0004添加

        if not (boundary_mask > 0.5).any():
            return torch.tensor(0.0, device=device, requires_grad=True)

        # 惩罚系数 * 边界掩码 * 带有梯度的网络预测概率！
        # 如果某个位置规则被打破，惩罚极高，网络为了降Loss只能缩小 pred_prob
        weighted_loss_map = pointwise_penalty * pred_prob * boundary_mask

        #260315修改
        # violation_weight = pointwise_penalty * boundary_mask
        # weighted_loss_map = violation_weight * pred_prob


        # weighted_loss_map = violation_mask * pred_prob#260315 2357修改

        # 取边界像素的平均损失
        final_loss = weighted_loss_map.sum() / (boundary_mask.sum() + self.epsilon)

        return final_loss
