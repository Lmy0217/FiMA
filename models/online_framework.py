import os

import torch
import torch.nn as nn
from info_nce import InfoNCE

import configs
import models
import utils


class MutualInformation(nn.Module):

    def __init__(self, sigma=0.1, num_bins=256, normalize=True, eps=1e-10):
        super().__init__()
        self.sigma = sigma
        self.num_bins = num_bins
        self.normalize = normalize
        self.eps = eps
        self.bins = nn.Parameter(torch.linspace(0, 255, num_bins).float(), requires_grad=False)

    def marginalPdf(self, values):
        residuals = values - self.bins.unsqueeze(0).unsqueeze(0)
        kernel_values = torch.exp(-0.5 * (residuals / self.sigma).pow(2))
        pdf = torch.mean(kernel_values, dim=1)
        normalization = torch.sum(pdf, dim=1).unsqueeze(1) + self.eps
        pdf = pdf / normalization
        return pdf, kernel_values

    def jointPdf(self, kernel_values1, kernel_values2):
        joint_kernel_values = torch.matmul(kernel_values1.transpose(1, 2), kernel_values2)
        normalization = torch.sum(joint_kernel_values, dim=(1, 2)).view(-1, 1, 1) + self.eps
        pdf = joint_kernel_values / normalization
        return pdf

    def getMutualInformation(self, input1, input2):
        input1 = input1 * 255
        input2 = input2 * 255

        B, C, H, W = input1.shape
        assert (input1.shape == input2.shape)

        x1 = input1.view(B, H * W, C)
        x2 = input2.view(B, H * W, C)

        pdf_x1, kernel_values1 = self.marginalPdf(x1)
        pdf_x2, kernel_values2 = self.marginalPdf(x2)
        pdf_x1x2 = self.jointPdf(kernel_values1, kernel_values2)

        H_x1 = -torch.sum(pdf_x1 * torch.log2(pdf_x1 + self.eps), dim=1)
        H_x2 = -torch.sum(pdf_x2 * torch.log2(pdf_x2 + self.eps), dim=1)
        H_x1x2 = -torch.sum(pdf_x1x2 * torch.log2(pdf_x1x2 + self.eps), dim=(1, 2))

        mutual_information = H_x1 + H_x2 - H_x1x2

        if self.normalize:
            mutual_information = 2 * mutual_information / (H_x1 + H_x2)

        return mutual_information

    def forward(self, input1, input2):
        return self.getMutualInformation(input1, input2)


class Online_Framework(models.BaseModel):

    def __init__(self, cfg, data_cfg, run, **kwargs):
        super().__init__(cfg, data_cfg, run, **kwargs)
        self.backbone = models.online_backbone.Backbone(self.data_cfg.source.channel, self.data_cfg.target.elements - 9).to(self.device)
        self.backbone_start_weight = torch.load(configs.env.getdir(self.cfg.backbone_weight))
        self.backbone.load_state_dict(self.backbone_start_weight)

    def train(self, epoch_info, sample_dict):
        return {}

    def criterion(self, fake_target, feat_img, feat_acc, angle=None):
        fake_dist, fake_angle = fake_target.split([3, self.data_cfg.target.elements - 12], dim=-1)
        loss_angle = utils.metric.correlation_loss(angle, fake_angle)
        loss_mi1 =  self.mi1(feat_img.squeeze(1), feat_acc.squeeze(1))
        loss_dict = {'loss_angle': loss_angle, 'loss_mi': loss_mi1}
        return loss_dict

    def test_optimize(self, epoch_info, real_source, real_target, accele, angle, epoch):
        self.backbone.load_state_dict(self.backbone_start_weight)
        self.mi1 = InfoNCE().to(self.device)

        real_gaps = real_target[0, :-1, :-9]
        real_series = real_target[0, :, -9:].view(-1, 3, 3)

        value = {'real_source': real_source, 'real_gaps': real_gaps.clone(), 'real_series': real_series.clone(), 'angle': angle.clone(), 'accele': accele.clone()}

        real_input = torch.cat([real_source[:, :-1, ...], real_source[:, 1:, ...]], dim=2)
        scaled_angle = angle * 100

        self.backbone.eval()
        fake2_gaps = self.backbone(real_input, accele=accele[:, 1:, :], angle=scaled_angle)
        fake2_gaps = fake2_gaps[0, :, :]
        fake2_gaps[:, 3:] /= 100
        fake2_series = utils.functional.dof_to_series(real_series[0:1, :, :], fake2_gaps.unsqueeze(0)).squeeze(0)
        losses2 = utils.metric.get_metric(real_series, fake2_series)
        value['fake_gaps'] = [fake2_gaps]
        value['fake_series'] = [fake2_series]
        value['loss'] = [losses2]

        self.optimizer_r = torch.optim.Adam(self.backbone.parameters(), lr=self.run.lr, betas=self.run.betas)

        with torch.enable_grad():
            for idx in range(1, epoch + 1):
                self.backbone.train()
                self.optimizer_r.zero_grad()

                fgaps, weight_ang, feat_img, feat_acc = self.backbone(real_input, accele=accele[:, 1:, :], angle=scaled_angle, return_inter=True)

                quat = torch.stack([utils.functional.quaternion_from_matrix(
                    utils.functional.euler_matrix(angle[i])
                ) for i in range(angle.shape[0])], dim=-1)
                weighted_quat = torch.bmm(quat, weight_ang.transpose(1, 2)).squeeze(-1)
                weighted_angle = utils.functional.euler_from_matrix(utils.functional.quaternion_matrix(weighted_quat)).unsqueeze(0)
                weighted_angle = weighted_angle * 100

                losses = self.criterion(fgaps, feat_img, feat_acc, angle=weighted_angle)
                loss = sum(losses.values())
                self.logger.info_scalars('Online Data {}/{} iter {}/{}\t', (epoch_info['index'].item() + 1, epoch_info['count_data'], idx, epoch), {'loss': loss, **losses})
                loss.backward()
                self.optimizer_r.step()
                torch.cuda.empty_cache()

                with torch.no_grad():
                    self.backbone.eval()
                    fake2_gaps = self.backbone(real_input, accele=accele[:, 1:, :], angle=scaled_angle)
                    fake2_gaps = fake2_gaps[0, :, :]
                    fake2_gaps[:, 3:] /= 100
                    fake2_series = utils.functional.dof_to_series(real_series[0:1, :, :], fake2_gaps.unsqueeze(0)).squeeze(0)
                    losses2 = utils.metric.get_metric(real_series, fake2_series)
                    value['fake_gaps'].append(fake2_gaps)
                    value['fake_series'].append(fake2_series)
                    value['loss'].append(losses2)

        self.backbone.eval()
        return value

    def test(self, epoch_info, sample_dict):
        if epoch_info['index'].item() < 0:
            return {}
        utils.common.set_seed(epoch_info['index'].item() * 42)
        real_source = sample_dict['source'].to(self.device)
        real_target = sample_dict['target'].to(self.device)
        angle = sample_dict['imu_angle'].to(self.device).squeeze(0)
        accele = sample_dict['imu_accele'].to(self.device).squeeze(0)

        frame_rate = sample_dict['frame_rate']
        length = min(sample_dict['info'], real_source.shape[1])

        value = self.test_optimize(epoch_info, real_source, real_target, accele, angle, epoch=self.run.ol_epochs)
        value['frame_rate'] = [frame_rate]
        value['length'] = [length]

        path = os.path.join(self.path, 'FiMA')
        if not os.path.exists(path):
            os.makedirs(path)
        source = value.pop('real_source')
        torch.save(source, os.path.join(path, 'source_' + str(epoch_info['index'].item()) + '.pth'))
        torch.save(value, os.path.join(path, 'value_' + str(epoch_info['index'].item()) + '.pth'))

        return {}
