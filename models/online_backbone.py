import math

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba

import models
import utils


class PixelMambaPlus(nn.Module):

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.norm1 = nn.LayerNorm(d_model)
        self.mamba1 = Mamba(d_model=d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mamba2 = Mamba(d_model=d_model)
        self.mamba2.in_proj = self.mamba1.in_proj
        self.mamba2.out_proj = self.mamba1.out_proj
        self.out_fc = nn.Identity()

    def forward_mamba(self, x):
        t, c, h, w = x.shape
        assert c == self.d_model
        x1 = x.permute(0, 2, 3, 1).reshape(1, t * h * w, c)
        x1 = self.mamba1(self.norm1(x1))
        x2 = x.permute(0, 3, 2, 1).reshape(1, t * w * h, c)
        x2 = self.mamba2(self.norm2(x2))
        x2 = x2.view(t, w, h, c).permute(0, 2, 1, 3).reshape(1, t * h * w, c)
        x = self.out_fc(x1 + x2)
        x = x.reshape(t, h, w, c).permute(0, 3, 1, 2)
        return x

    def forward(self, x):
        return self.forward_mamba(x) + x


class TimeMambaPlus(nn.Module):

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.norm1 = nn.LayerNorm(d_model)
        self.mamba1 = Mamba(d_model=d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mamba2 = Mamba(d_model=d_model)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.mamba2.in_proj = self.mamba1.in_proj
        self.mamba2.out_proj = self.mamba1.out_proj
        self.out_fc = nn.Identity()

    def forward(self, x, pre=None, out=False):
        t, c, h, w = x.shape
        assert c == self.d_model
        x = self.avg(x).view(1, t, c)
        if pre is not None:
            x = x + F.interpolate(pre.unsqueeze(0), c, mode='linear', align_corners=True)
        x1 = self.mamba1(self.norm1(x))
        x2 = self.mamba2(self.norm2(torch.flip(x, dims=[1]))).flip(dims=[1])
        xo = self.out_fc(x1 + x2)
        x = F.interpolate(xo, 512, mode='linear', align_corners=True)
        return (x.squeeze(0), xo.squeeze(0)) if out else x.squeeze(0)


class MambaPlus(nn.Module):

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.norm1 = nn.LayerNorm(d_model)
        self.mamba1 = Mamba(d_model=d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mamba2 = Mamba(d_model=d_model)
        self.mamba2.in_proj = self.mamba1.in_proj
        self.mamba2.out_proj = self.mamba1.out_proj
        self.out_fc = nn.Identity()

    def forward(self, x):
        b, t, c = x.shape
        assert c == self.d_model
        x1 = self.mamba1(self.norm1(x))
        x2 = self.mamba2(self.norm2(torch.flip(x, dims=[1]))).flip(dims=[1])
        x = self.out_fc(x1 + x2)
        return x


class FeedForward(nn.Module):

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1,  activation=nn.ReLU(), is_gated: bool = False, bias1: bool = True, bias2: bool = True, bias_gate: bool = True):
        super().__init__()
        self.layer1 = nn.Linear(d_model, d_ff, bias=bias1)
        self.layer2 = nn.Linear(d_ff, d_model, bias=bias2)
        self.dropout = nn.Dropout(dropout)
        self.activation = activation
        self.is_gated = is_gated
        if is_gated:
            self.linear_v = nn.Linear(d_model, d_ff, bias=bias_gate)

    def forward(self, x: torch.Tensor):
        g = self.activation(self.layer1(x))
        if self.is_gated:
            x = g * self.linear_v(x)
        else:
            x = g
        x = self.dropout(x)
        return self.layer2(x)


class MultiModalFuserLayer(nn.Module):

    def __init__(self, d_feas=3, d_model=512, nhead=4, dropout=0.1):
        super().__init__()

        in_d_acc = d_feas
        self.imu1_acc_k_proj = nn.Linear(in_d_acc, d_model)
        self.imu1_acc_v_proj = nn.Linear(in_d_acc, d_model)
        self.imu2_acc_k_proj = nn.Linear(in_d_acc, d_model)
        self.imu2_acc_v_proj = nn.Linear(in_d_acc, d_model)
        self.imu3_acc_k_proj = nn.Linear(in_d_acc, d_model)
        self.imu3_acc_v_proj = nn.Linear(in_d_acc, d_model)
        self.imu4_acc_k_proj = nn.Linear(in_d_acc, d_model)
        self.imu4_acc_v_proj = nn.Linear(in_d_acc, d_model)

        in_d_ang = d_feas
        self.imu1_ang_k_proj = nn.Linear(in_d_ang, d_model)
        self.imu1_ang_v_proj = nn.Linear(in_d_ang, d_model)
        self.imu2_ang_k_proj = nn.Linear(in_d_ang, d_model)
        self.imu2_ang_v_proj = nn.Linear(in_d_ang, d_model)
        self.imu3_ang_k_proj = nn.Linear(in_d_ang, d_model)
        self.imu3_ang_v_proj = nn.Linear(in_d_ang, d_model)
        self.imu4_ang_k_proj = nn.Linear(in_d_ang, d_model)
        self.imu4_ang_v_proj = nn.Linear(in_d_ang, d_model)

        self.norm_acc = nn.LayerNorm(d_model)
        self.norm_ang = nn.LayerNorm(d_model)

        self.attn_acc = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm_attn_acc = nn.LayerNorm(d_model)
        self.ffn_acc = FeedForward(d_model, d_model * 4)
        self.norm_ffn_acc = nn.LayerNorm(d_model)

    def forward(self, x, accele, angle, return_inter=False):
        B, L, C = x.shape

        x = x.permute(1, 0, 2)
        x = x.unsqueeze(-1)
        x = x.view(L * B, C, 1)

        imu1_acc, imu2_acc, imu3_acc, imu4_acc = accele[0:1], accele[1:2], accele[2:3], accele[3:4]
        imu1_acc, imu2_acc, imu3_acc, imu4_acc = imu1_acc.permute(1, 0, 2), imu2_acc.permute(1, 0, 2), imu3_acc.permute(1, 0, 2), imu4_acc.permute(1, 0, 2)
        imu1_ang, imu2_ang, imu3_ang, imu4_ang = angle[0:1], angle[1:2], angle[2:3], angle[3:4]
        imu1_ang, imu2_ang, imu3_ang, imu4_ang = imu1_ang.permute(1, 0, 2), imu2_ang.permute(1, 0, 2), imu3_ang.permute(1, 0, 2), imu4_ang.permute(1, 0, 2)

        imu1_acc_k, imu2_acc_k, imu3_acc_k, imu4_acc_k = self.imu1_acc_k_proj(imu1_acc), self.imu2_acc_k_proj(imu2_acc), self.imu3_acc_k_proj(imu3_acc), self.imu4_acc_k_proj(imu4_acc)
        imu_acc_k = torch.stack([imu1_acc_k, imu2_acc_k, imu3_acc_k, imu4_acc_k], dim=2)

        imu1_acc_v, imu2_acc_v, imu3_acc_v, imu4_acc_v = self.imu1_acc_v_proj(imu1_acc), self.imu2_acc_v_proj(imu2_acc), self.imu3_acc_v_proj(imu3_acc), self.imu4_acc_v_proj(imu4_acc)
        imu_acc_v = torch.stack([imu1_acc_v, imu2_acc_v, imu3_acc_v, imu4_acc_v], dim=2)

        imu1_ang_k, imu2_ang_k, imu3_ang_k, imu4_ang_k = self.imu1_ang_k_proj(imu1_ang), self.imu2_ang_k_proj(imu2_ang), self.imu3_ang_k_proj(imu3_ang), self.imu4_ang_k_proj(imu4_ang)
        imu_ang_k = torch.stack([imu1_ang_k, imu2_ang_k, imu3_ang_k, imu4_ang_k], dim=2)

        imu1_ang_v, imu2_ang_v, imu3_ang_v, imu4_ang_v = self.imu1_ang_v_proj(imu1_ang), self.imu2_ang_v_proj(imu2_ang), self.imu3_ang_v_proj(imu3_ang), self.imu4_ang_v_proj(imu4_ang)
        imu_ang_v = torch.stack([imu1_ang_v, imu2_ang_v, imu3_ang_v, imu4_ang_v], dim=2)

        imu_acc_k = imu_acc_k.view(L * B, imu_acc_k.shape[-2], C)
        weight_acc = torch.bmm(imu_acc_k, x) / math.sqrt(C)
        weight_acc = F.softmax(weight_acc, dim=1)
        weight_acc = weight_acc.permute(0, 2, 1)

        imu_acc_v = imu_acc_v.view(L * B, imu_acc_v.shape[-2], C)
        imu_acc_emb = torch.bmm(weight_acc, imu_acc_v)
        imu_acc_emb = imu_acc_emb.view(L, B, C)
        imu_acc_emb = self.norm_acc(imu_acc_emb)

        imu_ang_k = imu_ang_k.view(L * B, imu_ang_k.shape[-2], C)
        weight_ang = torch.bmm(imu_ang_k, x) / math.sqrt(C)
        weight_ang = F.softmax(weight_ang, dim=1)
        weight_ang = weight_ang.permute(0, 2, 1)

        imu_ang_v = imu_ang_v.view(L * B, imu_ang_v.shape[-2], C)
        imu_ang_emb = torch.bmm(weight_ang, imu_ang_v)
        imu_ang_emb = imu_ang_emb.view(L, B, C)
        imu_ang_emb = self.norm_ang(imu_ang_emb)

        x = x.view(L, B, C)
        if return_inter:
            feat_img = x.clone()
            feat_acc = imu_acc_emb.clone()

        imu_acc_emb = x + self.attn_acc(x, imu_acc_emb, imu_acc_emb)[0]
        imu_acc_emb = self.norm_attn_acc(imu_acc_emb)
        imu_acc_emb = imu_acc_emb + self.ffn_acc(imu_acc_emb)
        imu_acc_emb = self.norm_ffn_acc(imu_acc_emb)

        x = torch.cat([imu_acc_emb, imu_ang_emb], dim=2)
        x = x.permute(1, 0, 2)

        if return_inter:
            return x, weight_ang, feat_img, feat_acc
        else:
            return x


class Backbone(nn.Module):

    def __init__(self, in_planes, num_classes):
        super().__init__()
        self.resnet = timm.create_model('resnet18', pretrained=True, in_chans=in_planes, num_classes=0, global_pool='')
        channels = [64, 128, 256, 512]

        self.pm1 = PixelMambaPlus(d_model=channels[0])
        self.pm2 = PixelMambaPlus(d_model=channels[1])
        self.pm3 = PixelMambaPlus(d_model=channels[2])
        self.pm4 = PixelMambaPlus(d_model=channels[3])
        self.tm1 = TimeMambaPlus(d_model=channels[0])
        self.tm2 = TimeMambaPlus(d_model=channels[1])
        self.tm3 = TimeMambaPlus(d_model=channels[2])
        self.tm4 = TimeMambaPlus(d_model=channels[3])
        self.avg = nn.AdaptiveAvgPool2d(1)

        self.fusion = MultiModalFuserLayer(3, channels[-1])
        self.mamba = MambaPlus(d_model=channels[-1] * 2)
        self.fc = nn.Linear(channels[-1] * 2, num_classes)

    def forward(self, x, accele=None, angle=None, return_inter=False):
        x = 2 * (x / 255.0) - 1.0
        b, t = x.shape[:2]
        x = x.view(b * t, *x.shape[2:])

        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.act1(x)
        x = self.resnet.maxpool(x)

        x1 = self.resnet.layer1(x)
        x1_sc, x1_la = self.tm1(x1, pre=None, out=True)
        x1 = self.pm1(x1)

        x2 = self.resnet.layer2(x1)
        x2_sc, x2_la = self.tm2(x2, pre=x1_la, out=True)
        x2 = self.pm2(x2)

        x3 = self.resnet.layer3(x2)
        x3_sc, x3_la = self.tm3(x3, pre=x2_la, out=True)
        x3 = self.pm3(x3)

        x4 = self.resnet.layer4(x3)
        x4_sc, x4_la = self.tm4(x4, pre=x3_la, out=True)
        x4 = self.pm4(x4)

        x4 = self.avg(x4).view(x4.size(0), -1)
        x = x4 + x4_sc + x3_sc + x2_sc + x1_sc

        x = x.view(b, t, *x.shape[1:])
        if return_inter:
            x, weight_ang, feat_img, feat_acc = self.fusion(x, accele, angle, return_inter=True)
        else:
            x = self.fusion(x, accele, angle, return_inter=False)

        x = self.mamba(x) + x
        x = self.fc(x)

        if return_inter:
            return x, weight_ang, feat_img, feat_acc
        else:
            return x


class Online_Backbone(models.BaseModel):

    def __init__(self, cfg, data_cfg, run, **kwargs):
        super().__init__(cfg, data_cfg, run, **kwargs)
        self.backbone = Backbone(self.data_cfg.source.channel, self.data_cfg.target.elements - 9).to(self.device)
        self.optimizer = torch.optim.Adam(self.backbone.parameters(), lr=self.run.lr, betas=self.run.betas, weight_decay=self.run.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=self.run.step_size, gamma=self.run.gamma)

    def criterion(self, real_target, fake_target):
        real_dist, real_angle = real_target.split([3, self.data_cfg.target.elements - 12], dim=-1)
        fake_dist, fake_angle = fake_target.split([3, self.data_cfg.target.elements - 12], dim=-1)

        loss_dist = F.l1_loss(real_dist, fake_dist) * 3
        loss_angle = F.l1_loss(real_angle, fake_angle) * 3
        loss_corr = utils.metric.correlation_loss(real_target, fake_target)

        loss_dict = {'loss_dist': loss_dist, 'loss_angle': loss_angle, 'loss_corr': loss_corr}

        return loss_dict

    def train(self, epoch_info, sample_dict):
        real_source = sample_dict['source'].to(self.device)
        real_target = sample_dict['target'].to(self.device)
        angle = sample_dict['imu_angle'].to(self.device).squeeze(0)
        accele = sample_dict['imu_accele'][:, :, 1:].to(self.device).squeeze(0)

        real_target = real_target[:, :-1, :-9]
        real_target[:, :, 3:] = real_target[:, :, 3:] * 100
        angle = angle * 100

        self.backbone.train()
        self.optimizer.zero_grad()
        input = torch.cat([real_source[:, :-1, ...], real_source[:, 1:, ...]], dim=2)

        fake_target = self.backbone(input, accele=accele, angle=angle)

        losses = self.criterion(real_target, fake_target)
        loss = sum(losses.values())
        loss.backward()
        self.optimizer.step()
        self.scheduler.step(epoch_info['epoch'])

        return {'loss': loss, **losses}

    def test(self, epoch_info, sample_dict):
        real_source = sample_dict['source'].to(self.device)
        real_target = sample_dict['target'].to(self.device).squeeze(0)
        angle = sample_dict['imu_angle'].to(self.device).squeeze(0)
        accele = sample_dict['imu_accele'][:, :, 1:].to(self.device).squeeze(0)

        real_series = real_target[:, -9:].view(-1, 3, 3)
        angle = angle * 100

        self.backbone.eval()
        input = torch.cat([real_source[:, :-1, ...], real_source[:, 1:, ...]], dim=2)

        fake_gaps = self.backbone(input, accele=accele, angle=angle)

        fake_gaps = fake_gaps[0, :, :]
        fake_gaps[:, 3:] /= 100

        fake_series = utils.functional.dof_to_series(real_series[0:1, :, :], fake_gaps.unsqueeze(0)).squeeze(0)
        losses = utils.metric.get_metric(real_series, fake_series)

        return losses

    def test_return_hook(self, epoch_info, return_all):
        return_info = {}
        for key, value in return_all.items():
            return_info[key] = np.sum(value) / epoch_info['batch_per_epoch']
        if return_info:
            self.logger.info_scalars('{} Epoch: {}\t', (epoch_info['log_text'], epoch_info['epoch']), return_info)
        return return_all
