import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import config

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class FeedForward(nn.Module):
    def __init__(self,
                 dim,
                 hidden_dim,
                 dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.net(x)
        x = self.norm(x)
        return x

class MCLSTM(nn.Module):
    def __init__(self,
                 input_size1,
                 input_size2,
                 hidden_size,
                 num_layers,
                 dropout):
        super(MCLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.linear1 = nn.Linear(input_size1, hidden_size)
        self.linear2 = nn.Linear(input_size2, hidden_size)
        self.shared_lstm = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, eeg, eye):
        eeg = self.linear1(eeg)
        eye = self.linear2(eye)

        h = torch.zeros((1, eeg.size(0), self.hidden_size), dtype=eeg.dtype, device=eeg.device)
        c_e = torch.zeros((1, eeg.size(0), self.hidden_size), dtype=eeg.dtype, device=eeg.device)
        c_f = torch.zeros((1, eye.size(0), self.hidden_size), dtype=eye.dtype, device=eye.device)

        eeg, _ = self.shared_lstm(eeg, (h, c_e))
        eye, _ = self.shared_lstm(eye, (h, c_f))

        eeg = self.dropout(eeg)
        eye = self.dropout(eye)
        return eeg, eye

class Attention(nn.Module):
    def __init__(self,
                 dim,
                 dim_head,
                 heads):
        super(Attention, self).__init__()
        self.to_Q = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_K = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_V = nn.Linear(dim, dim_head * heads, bias=False)
        self.norm = nn.LayerNorm(dim)
    def attention(self, Q, K, V):
        d_k = K.size(-1)
        scores = torch.matmul(Q, K.transpose(1, 2)) / math.sqrt(d_k)
        alpha_n = F.softmax(scores, dim=-1)
        output = torch.matmul(alpha_n, V)
        output = output.sum(1)
        return output, alpha_n

    def forward(self, x):
        Q = self.to_Q(x)
        K = self.to_K(x)    #
        V = self.to_V(x)
        out, _ = self.attention(Q, K, V)
        out = self.norm(out)
        return out


class PositionalEncoder(nn.Module):
    def __init__(self, dim_head, mlp_dim):
        super().__init__()
        self.d_model = dim_head
        pe = torch.zeros(mlp_dim, dim_head)
        position = torch.arange(0, mlp_dim, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim_head, 2).float() * (-math.log(10000.0) / dim_head))
        # 交替填充sin/cos值 [6]()
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数列
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数列
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return x


class EegSubNet(nn.Module):
    def __init__(self,
                 dropout,
                 dim,
                 heads,
                 dim_head,
                 mlp_dim):
        super(EegSubNet, self).__init__()
        self.SelfAttention = Attention(dim, heads, dim_head)
        self.FeedForward = FeedForward(dim, mlp_dim, dropout)

    def forward(self, x0):
        # x_1 = self.LayerNorm1(x0)
        x_2 = self.SelfAttention(x0)
        # x_3 = self.LayerNorm2(x_2)
        x_3 = self.FeedForward(x_2)
        x = x_2 + x_3

        return x


class FaceSubNet(nn.Module):
    def __init__(self,
                 dropout,
                 dim,
                 heads,
                 dim_head,
                 mlp_dim):
        super(FaceSubNet, self).__init__()
        self.SelfAttention = Attention(dim, heads, dim_head)
        self.FeedForward = FeedForward(dim, mlp_dim, dropout)

    def forward(self, x0):
        # x_1 = self.LayerNorm1(x0)
        x_2 = self.SelfAttention(x0)
        # x_3 = self.LayerNorm2(x_2)
        x_3 = self.FeedForward(x_2)
        x = x_2 + x_3
        return x


class TeacherNet(nn.Module):
    def __init__(self,
                 eeg_dim,
                 eye_dim,
                 hidden_size,
                 num_layers,
                 dim,
                 heads,
                 dim_head,
                 mlp_dim,
                 num_classes,
                 dropout):
        super().__init__()
        self.num_classes = num_classes
        self.mc_lstm = MCLSTM(eeg_dim, eye_dim, hidden_size, num_layers, dropout)
        self.eeg_subnet = EegSubNet(dropout, dim, heads, dim_head, mlp_dim)
        self.face_subnet = FaceSubNet(dropout, dim, heads, dim_head, mlp_dim)
        self.positional = PositionalEncoder(dim_head, mlp_dim)
        self.FeedForward = FeedForward(dim, dim, dropout)
        # self.FeedForward = FeedForward(mlp_dim, dim, dropout)
        self.fc = nn.Linear(dim, num_classes)


    def forward(self, v, label):

        eeg, eye = v
        eeg, eye = self.mc_lstm(eeg, eye)

        eeg = self.positional(eeg)
        eye = self.positional(eye)

        eeg = self.eeg_subnet(eeg)
        eye = self.face_subnet(eye)

        weight_net = nn.Sequential(
            nn.Linear(eeg.shape[1] + eye.shape[1], 2),
            nn.Softmax(dim=1)).to(device)
        weights = weight_net(torch.cat([eeg, eye], dim=1))
        fusion_feature = weights[:, 0:1] * eeg + weights[:, 1:2] * eye

        feature = self.FeedForward(fusion_feature)

        logit = self.fc(feature)

        return feature, logit


def modality_drop(eeg, eye, p):
    modality_combination = [[1, 0], [0, 1], [1, 1]]
    index_list = [x for x in range(3)]

    if p == [0, 0]:
        p = []

        prob = np.array((1 / 3, 1 / 3, 1 / 3))
        for i in range(eeg.shape[0]):
            index = np.random.choice(index_list, size=1, replace=True, p=prob)[0]
            p.append(modality_combination[index])

        p = np.array(p)
        p = torch.from_numpy(p)
        p = torch.unsqueeze(p, 2)
        p = torch.unsqueeze(p, 3)
        # p = torch.unsqueeze(p, 4)

    else:
        p = p    # [1,0]
        # print(p)
        p = [p * eeg.shape[0]]
        # print(p)
        p = np.array(p).reshape(eeg.shape[0], 2)
        p = torch.from_numpy(p)
        p = torch.unsqueeze(p, 2)
        p = torch.unsqueeze(p, 3)
        # p = torch.unsqueeze(p, 4)    # 扩展为[batchsize,3,1,1,1]
        # print(p[:, 0], p[:, 1], p[:, 2])
    p = p.float().cuda()
    # 应用模态丢弃
    eeg = eeg * p[:, 0]
    eye = eye * p[:, 1]

    return eeg, eye, p


class StudentNet(nn.Module):
    def __init__(self, eeg_dim,
                 eye_dim,
                 hidden_size,
                 num_layers,
                 dim,
                 heads,
                 dim_head,
                 mlp_dim,
                 num_classes,
                 dropout):
        super().__init__()
        self.num_classes = num_classes
        self.mc_lstm = MCLSTM(eeg_dim, eye_dim, hidden_size, num_layers, dropout)
        self.eeg_subnet = EegSubNet(dropout, dim, heads, dim_head, mlp_dim)
        self.face_subnet = FaceSubNet(dropout, dim, heads, dim_head, mlp_dim)
        self.positional = PositionalEncoder(dim_head, mlp_dim)
        # self.FeedForward = FeedForward(dim, dim, dropout)
        self.FeedForward = FeedForward(mlp_dim, dim, dropout)
        # self.fc = nn.Linear(dim, num_classes)
        self.fc = nn.Linear(mlp_dim, num_classes)
        self.p = config.p

    def forward(self, v, label):
        eeg, eye = v
        eeg, eye = self.mc_lstm(eeg, eye)
        eeg, eye, p = modality_drop(eeg, eye, self.p)

        eeg = self.positional(eeg)
        eye = self.positional(eye)

        eeg = self.eeg_subnet(eeg)
        eye = self.face_subnet(eye)

        fusion_feature = torch.cat([eeg, eye], dim=1)
        feature = self.FeedForward(fusion_feature)
        logit = self.fc(feature)

        return feature, logit, p
































