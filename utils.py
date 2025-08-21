import torch
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import os

def SetSeeds(seed):   # 确保随即结果具有可重复性
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.set_printoptions(precision=8)
    np.random.seed(seed)


class EarlyStopping:
    def __init__(self, patience=5, delta=0):
        self.patience = patience
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.delta = delta

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def Metrics(y_true, pre):
    acc, f1 = 0, 0
    try:
        ACC = accuracy_score(y_true, pre)
        F1 = f1_score(y_true, pre, average='macro')
        acc += ACC
        f1 += F1

    except ValueError as ve:
        print(ve)
        pass

    return acc, f1

class schedule(object):
    def __init__(self, optimizer):
        self.optimizer = optimizer

    def get_warm_scheduler(self, milestones, warmup_iters, gamma=0.5):
        return WarmupMultiStepLR(self.optimizer, milestones=milestones, warmup_iters=warmup_iters, gamma=gamma)

    def get_milestone_scheduler(self, milestones, gamma=0.5):
        return torch.optim.lr_scheduler.MultiStepLR(self.optimizer,  milestones=milestones, gamma=gamma, last_epoch=-1)

from bisect import bisect_right

class WarmupMultiStepLR(torch.optim.lr_scheduler._LRScheduler):
    def __init__(
            self,
            optimizer,
            milestones,  # [40,70]
            gamma=0.1,  #
            warmup_factor=0.01,
            warmup_iters=10,
            warmup_method="linear",
            last_epoch=-1,
    ):
        if not list(milestones) == sorted(milestones):
            raise ValueError(
                "Milestones should be a list of" " increasing integers. Got {}",
                milestones,
            )

        if warmup_method not in ("constant", "linear"):
            raise ValueError(
                "Only 'constant' or 'linear' warmup_method accepted",
                " but got {}".format(warmup_method)
            )

        self.milestones = milestones
        self.gamma = gamma
        self.warmup_factor = warmup_factor
        self.warmup_iters = warmup_iters
        self.warmup_method = warmup_method
        super(WarmupMultiStepLR, self).__init__(optimizer, last_epoch)

    '''
    self.last_epoch是一直变动的[0,1,2,3,,,50]
    self.warmup_iters=10固定（表示线性warm up提升10个epoch）

    '''

    def get_lr(self):
        warmup_factor = 1
        list = {}
        if self.last_epoch < self.warmup_iters:
            if self.warmup_method == "constant":
                warmup_factor = self.warmup_factor
            elif self.warmup_method == "linear":
                alpha = self.last_epoch / self.warmup_iters
                warmup_factor = self.warmup_factor * (1 - alpha) + alpha
                list = {"last_epoch": self.last_epoch, "warmup_iters": self.warmup_iters, "alpha": alpha,
                        'warmup_factor': warmup_factor}



        return [base_lr * warmup_factor * self.gamma ** bisect_right(self.milestones, self.last_epoch) for base_lr in
                self.base_lrs]  # self.base_lrs,optimizer初始学习率weight_lr=0.0003，bias_lr=0.0006


def get_file_path(root_path, file_list, dir_list):
    # 获取该目录下所有的文件名称和目录名称
    dir_or_files = os.listdir(root_path)
    for dir_file in dir_or_files:
        # 获取目录或者文件的路径
        dir_file_path = os.path.join(root_path, dir_file)
        # 判断该路径为文件还是路径
        if os.path.isdir(dir_file_path):
            dir_list.append(dir_file_path)
            # 递归获取所有文件和目录的路径
            get_file_path(dir_file_path, file_list, dir_list)
        else:
            file_list.append(dir_file_path)
    return dir_list, file_list

def get_seq_data(data_temp, label_temp):
    window = 6
    step_size = 3
    inshots = []
    outshots = []
    label = []

    start = 0
    while start + window < len(data_temp):
        inshots.append(data_temp[start:start + window])
        outshots.append(data_temp[start + window])
        label.append(label_temp[0])
        start = start + step_size
        continue
    inshot_np = np.array(inshots)
    outshot_np = np.array(outshots)
    label_np = np.array(label)

    inshots_data = torch.Tensor(inshot_np)
    outshot_data = torch.Tensor(outshot_np)
    shots_data = torch.cat((inshots_data, outshot_data.unsqueeze(1)), dim=1)
    target_label = torch.LongTensor(label_np)
    return shots_data, target_label