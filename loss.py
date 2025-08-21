from __future__ import absolute_import
from __future__ import print_function
from __future__ import division
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.spatial.distance import cdist


class SP(nn.Module):

    def __init__(self):
        super(SP, self).__init__()

    def forward(self, fm_s, fm_t):
        fm_s = fm_s.view(fm_s.size(0), -1)
        G_s = torch.mm(fm_s, fm_s.t())
        norm_G_s = F.normalize(G_s, p=2, dim=1)

        fm_t = fm_t.view(fm_t.size(0), -1)
        G_t = torch.mm(fm_t, fm_t.t())
        norm_G_t = F.normalize(G_t, p=2, dim=1)

        loss = F.mse_loss(norm_G_s, norm_G_t)

        return loss


class MAD(nn.Module):
    def __init__(self):
        super(MAD, self).__init__()

    def forward(self, fm_s, fm_t, logit_t):
        fm_s = fm_s.view(fm_s.size(0), -1)
        G_s = torch.mm(fm_s, fm_s.t())
        norm_G_s = F.normalize(G_s, p=2, dim=1)

        fm_t = fm_t.view(fm_t.size(0), -1)
        G_t = torch.mm(fm_t, fm_t.t())
        norm_G_t = F.normalize(G_t, p=2, dim=1)

        loss = F.mse_loss(norm_G_s, norm_G_t, reduction='none')

        # 计算教师模型的输出的熵
        logit_t_prob = F.softmax(logit_t, dim=1)
        H_teacher = torch.sum(-logit_t_prob * torch.log(logit_t_prob), dim=1)
        H_teacher_prob = H_teacher / torch.sum(H_teacher)
        loss = torch.sum(loss * H_teacher_prob)

        return loss


# KL 散度损失
class kl_loss(nn.Module):    
    def __init__(self):
        super(kl_loss, self).__init__()

    def forward(self, teacher_logits, student_logits, temperature=3.0):

        teacher_probs = F.softmax(teacher_logits / temperature, dim=1)
        student_log_probs = F.log_softmax(student_logits / temperature, dim=1)

        loss = F.kl_div(input=student_log_probs, target=teacher_probs, reduction='batchmean') * (temperature ** 2)

        return loss

