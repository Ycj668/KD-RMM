import torch
from torch.utils.data.dataset import Dataset


class Mydataset(torch.utils.data.Dataset):
    def __init__(self, eeg,  face, label):    # 输入样本 输出样本 标签的列表
        self.eeg = eeg
        self.face = face
        self.label = label

    def __getitem__(self, index):    # 获取指定索引位置的数据
        eeg = self.eeg[index]
        face = self.face[index]
        v = []
        v.append(eeg)
        v.append(face)
        label = self.label[index]
        return v, label

    def __len__(self):
        return len(self.label)