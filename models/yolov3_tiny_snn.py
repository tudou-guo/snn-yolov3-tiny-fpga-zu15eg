"""
YOLOv3-tiny ReLU-based Object Detection Network for SNN Conversion & FPGA Acceleration.

Specifications aligned with "An FPGA Accelerator Design of Spiking Neural Network
for Energy-Efficient Object Detection":
- Input resolution: 256 x 256 x 3
- Classes: nc = 3 (3 anchors per scale -> 3 * (5 + 3) = 24 output channels per head)
- Activation: ReLU (replacing LeakyReLU for lossless ANN-to-SNN firing-rate mapping)
- Dual-scale YOLO heads:
    * h1_out: 8 x 8 deep detection head (large objects)
    * h2_out: 16 x 16 shallow detection head (small/medium objects), fed via
      2x nearest-neighbor upsampling of route_conv concatenated with conv5 features
- Includes stride=1 MaxPool after conv6 (with asymmetric right/bottom zero-pad)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_CHANNEL_CFG: Dict[str, int] = {
    "conv1": 16,
    "conv2": 32,
    "conv3": 64,
    "conv4": 128,
    "conv5": 256,       # 16x16 feature map tapped for Concat route before pool5
    "conv6": 512,       # Followed by stride=1 MaxPool2d
    "conv7": 1024,
    "conv8": 256,       # 8x8 split point -> h1_conv and route_conv
    "h1_conv": 512,     # 8x8 head 3x3 conv
    "route_conv": 128,  # 1x1 conv prior to 2x Upsample -> Concat([up_feat, feat5])
    "h2_conv": 256,     # 16x16 head 3x3 conv (in_channels = route_conv + conv5)
}

PRUNABLE_LAYER_NAMES: Tuple[str, ...] = tuple(DEFAULT_CHANNEL_CFG.keys())

# Anchors scaled for 256x256 input resolution:
# Head 1 (8x8, stride=32): large anchors; Head 2 (16x16, stride=16): small/medium anchors
DEFAULT_ANCHORS_256 = (
    ((50.0, 56.0), (84.0, 92.0), (132.0, 140.0)),  # 8x8 head (h1_out)
    ((14.0, 18.0), (26.0, 30.0), (38.0, 44.0)),    # 16x16 head (h2_out)
)


class Stride1MaxPool2d(nn.Module):
    """
    YOLOv3-tiny layer-6 pooling: kernel_size=2, stride=1 with asymmetric zero padding
    (left=0, right=1, top=0, bottom=1) to preserve exact [B, C, 8, 8] spatial size.
    Compatible with both floating-point activations and 1-bit {0, 1} integer spikes.
    """

    def __init__(self) -> None:
        super().__init__()
        self.pad = nn.ZeroPad2d((0, 1, 0, 1))
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.pad(x))


class ConvBNReLU(nn.Module):
    """
    Modular Conv2d + BatchNorm2d + ReLU block supporting in-place or structural
    Conv+BN folding (Fold-BN) into a single biased Conv2d + ReLU.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        fused: bool = False,
    ) -> None:
        super().__init__()
        self.is_fused = fused
        if fused:
            self.conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=True,
            )
            self.bn: Optional[nn.BatchNorm2d] = None
        else:
            self.conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            )
            self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.bn is not None:
            out = self.bn(out)
        return self.act(out)


class YOLOv3TinyANN(nn.Module):
    """
    ReLU-based YOLOv3-tiny baseline network for ANN training, channel pruning,
    Conv+BN fusion, and SNN threshold calibration.

    Note on input range:
    Accepts float tensors in [0.0, 255.0] so that Layer 1 weights, biases, and
    thresholds align directly with 8-bit [0, 255] integer pixel inputs on FPGA.
    """

    def __init__(
        self,
        nc: int = 3,
        num_anchors: int = 3,
        img_size: int = 256,
        channel_cfg: Optional[Dict[str, int]] = None,
        fused: bool = False,
    ) -> None:
        super().__init__()
        self.nc = nc
        self.num_anchors = num_anchors
        self.img_size = img_size
        self.out_head_channels = num_anchors * (5 + nc)  # 3 * (5 + 3) = 24
        self.is_fused = fused

        cfg = dict(DEFAULT_CHANNEL_CFG)
        if channel_cfg is not None:
            cfg.update(channel_cfg)
        self.channel_cfg: Dict[str, int] = cfg

        # Backbone Stage 1 ~ 5
        self.conv1 = ConvBNReLU(3, cfg["conv1"], kernel_size=3, stride=1, padding=1, fused=fused)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 256 -> 128

        self.conv2 = ConvBNReLU(cfg["conv1"], cfg["conv2"], kernel_size=3, stride=1, padding=1, fused=fused)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 128 -> 64

        self.conv3 = ConvBNReLU(cfg["conv2"], cfg["conv3"], kernel_size=3, stride=1, padding=1, fused=fused)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 64 -> 32

        self.conv4 = ConvBNReLU(cfg["conv3"], cfg["conv4"], kernel_size=3, stride=1, padding=1, fused=fused)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)  # 32 -> 16

        self.conv5 = ConvBNReLU(cfg["conv4"], cfg["conv5"], kernel_size=3, stride=1, padding=1, fused=fused)
        # Note: conv5 output (feat5, 16x16) routes to Concat BEFORE pool5
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)  # 16 -> 8

        # Backbone Stage 6 ~ 8 (8x8 resolution)
        self.conv6 = ConvBNReLU(cfg["conv5"], cfg["conv6"], kernel_size=3, stride=1, padding=1, fused=fused)
        self.pool6_s1 = Stride1MaxPool2d()                  # 8 -> 8 (stride=1 MaxPool)

        self.conv7 = ConvBNReLU(cfg["conv6"], cfg["conv7"], kernel_size=3, stride=1, padding=1, fused=fused)
        self.conv8 = ConvBNReLU(cfg["conv7"], cfg["conv8"], kernel_size=1, stride=1, padding=0, fused=fused)

        # Detection Head 1 (8x8 deep head for large objects)
        self.h1_conv = ConvBNReLU(cfg["conv8"], cfg["h1_conv"], kernel_size=3, stride=1, padding=1, fused=fused)
        self.h1_out = nn.Conv2d(
            cfg["h1_conv"],
            self.out_head_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        # Upsample + Concat Route to Detection Head 2 (16x16 shallow head)
        self.route_conv = ConvBNReLU(cfg["conv8"], cfg["route_conv"], kernel_size=1, stride=1, padding=0, fused=fused)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")  # 8x8 -> 16x16

        concat_channels = cfg["route_conv"] + cfg["conv5"]
        self.h2_conv = ConvBNReLU(concat_channels, cfg["h2_conv"], kernel_size=3, stride=1, padding=1, fused=fused)
        self.h2_out = nn.Conv2d(
            cfg["h2_conv"],
            self.out_head_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 0.5)
                nn.init.zeros_(m.bias)

    def get_prunable_blocks(self) -> Dict[str, ConvBNReLU]:
        """Return ordered mapping of all 11 prunable ConvBNReLU blocks."""
        return {name: getattr(self, name) for name in PRUNABLE_LAYER_NAMES}

    def forward(
        self,
        x: torch.Tensor,
        return_intermediates: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass.
        Args:
            x: Float image tensor of shape [B, 3, 256, 256] (pixel range [0.0, 255.0]).
            return_intermediates: If True, also returns post-ReLU feature dictionary
                                  for data-based SNN threshold calibration.
        Returns:
            (out_8x8, out_16x16) or (out_8x8, out_16x16, intermediates)
        """
        feats: Dict[str, torch.Tensor] = {}

        f1 = self.conv1(x)
        feats["conv1"] = f1
        p1 = self.pool1(f1)

        f2 = self.conv2(p1)
        feats["conv2"] = f2
        p2 = self.pool2(f2)

        f3 = self.conv3(p2)
        feats["conv3"] = f3
        p3 = self.pool3(f3)

        f4 = self.conv4(p3)
        feats["conv4"] = f4
        p4 = self.pool4(f4)

        feat5 = self.conv5(p4)  # [B, C5, 16, 16] -> tapped for Concat route
        feats["conv5"] = feat5
        p5 = self.pool5(feat5)  # [B, C5, 8, 8]

        f6 = self.conv6(p5)
        feats["conv6"] = f6
        p6 = self.pool6_s1(f6)  # [B, C6, 8, 8] (stride=1 MaxPool)

        f7 = self.conv7(p6)
        feats["conv7"] = f7

        feat8 = self.conv8(f7)  # [B, C8, 8, 8]
        feats["conv8"] = feat8

        # Head 1: 8x8 detection output
        h1_feat = self.h1_conv(feat8)
        feats["h1_conv"] = h1_feat
        out_8x8 = self.h1_out(h1_feat)  # [B, 24, 8, 8]

        # Route -> 2x Upsample -> Concat([up_feat, feat5]) -> Head 2: 16x16 output
        route_feat = self.route_conv(feat8)
        feats["route_conv"] = route_feat
        up_feat = self.upsample(route_feat)                # [B, C_route, 16, 16]
        cat_feat = torch.cat([up_feat, feat5], dim=1)      # [B, C_route + C5, 16, 16]

        h2_feat = self.h2_conv(cat_feat)
        feats["h2_conv"] = h2_feat
        out_16x16 = self.h2_out(h2_feat)                   # [B, 24, 16, 16]

        if return_intermediates:
            feats["h1_out"] = out_8x8
            feats["h2_out"] = out_16x16
            return out_8x8, out_16x16, feats
        return out_8x8, out_16x16


class YOLOv3TinyLoss(nn.Module):
    """
    Multi-scale YOLOv3-tiny detection loss for 8x8 and 16x16 feature heads.
    Target format: tensor of shape [N_targets, 6] where each row is
    [batch_idx, class_id, cx_norm, cy_norm, w_norm, h_norm] in [0, 1].
    """

    def __init__(
        self,
        nc: int = 3,
        img_size: int = 256,
        anchors: Tuple[Tuple[Tuple[float, float], ...], ...] = DEFAULT_ANCHORS_256,
        lambda_box: float = 5.0,
        lambda_obj: float = 1.0,
        lambda_noobj: float = 0.5,
        lambda_cls: float = 1.0,
    ) -> None:
        super().__init__()
        self.nc = nc
        self.img_size = img_size
        self.anchors = anchors
        self.lambda_box = lambda_box
        self.lambda_obj = lambda_obj
        self.lambda_noobj = lambda_noobj
        self.lambda_cls = lambda_cls
        self.mse = nn.MSELoss(reduction="mean")
        self.bce_logits = nn.BCEWithLogitsLoss(reduction="mean")

    def forward(
        self,
        preds: Tuple[torch.Tensor, torch.Tensor],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        device = preds[0].device
        batch_size = preds[0].shape[0]
        total_loss = torch.zeros(1, device=device)

        # Pre-compute best anchor across all 6 anchors for each GT box
        all_anchors = torch.tensor(
            [a for head_a in self.anchors for a in head_a],
            dtype=torch.float32,
            device=device,
        )  # [6, 2]

        if targets.numel() > 0:
            gt_wh_px = targets[:, 4:6] * self.img_size  # [M, 2]
            inter_w = torch.min(gt_wh_px[:, None, 0], all_anchors[None, :, 0])
            inter_h = torch.min(gt_wh_px[:, None, 1], all_anchors[None, :, 1])
            inter_area = inter_w * inter_h
            gt_area = gt_wh_px[:, 0] * gt_wh_px[:, 1]
            anc_area = all_anchors[:, 0] * all_anchors[:, 1]
            anchor_ious = inter_area / (gt_area[:, None] + anc_area[None, :] - inter_area + 1e-6)
            best_anchor_global = anchor_ious.argmax(dim=1)  # [M] in 0..5
        else:
            best_anchor_global = torch.empty((0,), dtype=torch.long, device=device)

        for head_idx, pred in enumerate(preds):
            # pred: [B, A*(5+nc), G, G]
            num_anc = len(self.anchors[head_idx])
            grid_size = pred.shape[2]
            stride = self.img_size / float(grid_size)
            head_anchors = torch.tensor(
                self.anchors[head_idx], dtype=torch.float32, device=device
            ) / stride  # anchor sizes in grid units [A, 2]

            p = pred.view(batch_size, num_anc, 5 + self.nc, grid_size, grid_size)
            p = p.permute(0, 1, 3, 4, 2).contiguous()  # [B, A, G, G, 5+nc]

            pred_tx = torch.sigmoid(p[..., 0])
            pred_ty = torch.sigmoid(p[..., 1])
            pred_tw = p[..., 2]
            pred_th = p[..., 3]
            pred_obj = p[..., 4]
            pred_cls = p[..., 5:]

            obj_mask = torch.zeros((batch_size, num_anc, grid_size, grid_size), dtype=torch.bool, device=device)
            noobj_mask = torch.ones((batch_size, num_anc, grid_size, grid_size), dtype=torch.bool, device=device)
            tx_t = torch.zeros_like(pred_tx)
            ty_t = torch.zeros_like(pred_ty)
            tw_t = torch.zeros_like(pred_tw)
            th_t = torch.zeros_like(pred_th)
            cls_t = torch.zeros_like(pred_cls)

            head_anc_start = head_idx * num_anc
            head_anc_end = head_anc_start + num_anc
            matched = (best_anchor_global >= head_anc_start) & (best_anchor_global < head_anc_end)

            if matched.any():
                m_targets = targets[matched]
                m_anc = best_anchor_global[matched] - head_anc_start

                b_idx = m_targets[:, 0].long().clamp(0, batch_size - 1)
                c_idx = m_targets[:, 1].long().clamp(0, self.nc - 1)
                gx = m_targets[:, 2] * grid_size
                gy = m_targets[:, 3] * grid_size
                gw = (m_targets[:, 4] * grid_size).clamp(min=1e-3)
                gh = (m_targets[:, 5] * grid_size).clamp(min=1e-3)

                gi = gx.long().clamp(0, grid_size - 1)
                gj = gy.long().clamp(0, grid_size - 1)

                obj_mask[b_idx, m_anc, gj, gi] = True
                noobj_mask[b_idx, m_anc, gj, gi] = False

                tx_t[b_idx, m_anc, gj, gi] = (gx - gi.float()).clamp(0.0, 1.0)
                ty_t[b_idx, m_anc, gj, gi] = (gy - gj.float()).clamp(0.0, 1.0)
                tw_t[b_idx, m_anc, gj, gi] = torch.log(gw / head_anchors[m_anc, 0] + 1e-8)
                th_t[b_idx, m_anc, gj, gi] = torch.log(gh / head_anchors[m_anc, 1] + 1e-8)
                cls_t[b_idx, m_anc, gj, gi] = 0.0
                cls_t[b_idx, m_anc, gj, gi, c_idx] = 1.0

            loss_noobj = self.bce_logits(pred_obj[noobj_mask], torch.zeros_like(pred_obj[noobj_mask]))
            head_loss = self.lambda_noobj * loss_noobj

            if obj_mask.any():
                loss_x = self.mse(pred_tx[obj_mask], tx_t[obj_mask])
                loss_y = self.mse(pred_ty[obj_mask], ty_t[obj_mask])
                loss_w = self.mse(pred_tw[obj_mask], tw_t[obj_mask])
                loss_h = self.mse(pred_th[obj_mask], th_t[obj_mask])
                loss_obj = self.bce_logits(pred_obj[obj_mask], torch.ones_like(pred_obj[obj_mask]))
                loss_cls = self.bce_logits(pred_cls[obj_mask], cls_t[obj_mask])
                head_loss = (
                    head_loss
                    + self.lambda_box * (loss_x + loss_y + loss_w + loss_h)
                    + self.lambda_obj * loss_obj
                    + self.lambda_cls * loss_cls
                )

            total_loss = total_loss + head_loss

        return total_loss.squeeze(0)


def decode_yolo_predictions(
    preds: Tuple[torch.Tensor, torch.Tensor],
    nc: int = 3,
    img_size: int = 256,
    conf_thresh: float = 0.35,
    anchors: Tuple[Tuple[Tuple[float, float], ...], ...] = DEFAULT_ANCHORS_256,
) -> List[torch.Tensor]:
    """
    Decode raw float YOLO head outputs (out_8x8, out_16x16) into per-image detections
    [cx_px, cy_px, w_px, h_px, score, class_id].
    """
    batch_size = preds[0].shape[0]
    per_batch_boxes: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]

    for head_idx, pred in enumerate(preds):
        device = pred.device
        num_anc = len(anchors[head_idx])
        grid_size = pred.shape[2]
        stride = img_size / float(grid_size)
        head_anc = torch.tensor(anchors[head_idx], dtype=torch.float32, device=device)

        p = pred.float().view(batch_size, num_anc, 5 + nc, grid_size, grid_size)
        p = p.permute(0, 1, 3, 4, 2).contiguous()

        gy, gx = torch.meshgrid(
            torch.arange(grid_size, device=device, dtype=torch.float32),
            torch.arange(grid_size, device=device, dtype=torch.float32),
            indexing="ij",
        )

        cx = (torch.sigmoid(p[..., 0]) + gx[None, None, :, :]) * stride
        cy = (torch.sigmoid(p[..., 1]) + gy[None, None, :, :]) * stride
        pw = torch.exp(p[..., 2].clamp(-5.0, 5.0)) * head_anc[None, :, 0, None, None]
        ph = torch.exp(p[..., 3].clamp(-5.0, 5.0)) * head_anc[None, :, 1, None, None]
        obj_prob = torch.sigmoid(p[..., 4])
        cls_prob, cls_id = torch.sigmoid(p[..., 5:]).max(dim=-1)
        score = obj_prob * cls_prob

        for b in range(batch_size):
            mask = score[b] >= conf_thresh
            if mask.any():
                det = torch.stack(
                    [
                        cx[b][mask],
                        cy[b][mask],
                        pw[b][mask],
                        ph[b][mask],
                        score[b][mask],
                        cls_id[b][mask].float(),
                    ],
                    dim=-1,
                )
                per_batch_boxes[b].append(det)

    results: List[torch.Tensor] = []
    for b in range(batch_size):
        if per_batch_boxes[b]:
            all_det = torch.cat(per_batch_boxes[b], dim=0)
            order = all_det[:, 4].argsort(descending=True)
            results.append(all_det[order])
        else:
            results.append(torch.zeros((0, 6), device=preds[0].device))
    return results


def count_parameters(model: nn.Module) -> int:
    """Count total trainable/stored parameters in a model."""
    return sum(p.numel() for p in model.parameters())
