import torch
from utils import SetSeeds
import numpy as np
from dataset import Mydataset
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
import config
from model import TeacherNet, StudentNet
from utils import get_seq_data
import train
import pretrain
from sklearn.model_selection import train_test_split
from utils import get_file_path
import scipy.io
import time
from sklearn.model_selection import KFold

from sklearn.metrics import f1_score, recall_score, precision_score
scaler = StandardScaler()

clip_num_list = []
label = []
if __name__ == '__main__':

    start_time = time.time()
    # 教师模型的预训练
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed = 1
    print('seed is {}'.format(seed))
    print('training on:', device)
    SetSeeds(seed)

    file_eeg_list, file_eye_list, file_eeg_seq,  file_eye_seq = [], [], [], []

    train_loss_list, train_acc_list, val_acc_list, val_loss_list, F1_list, R_list = [], [], [], [], [], []

    dir_list = []
    eeg_path = '/home/rao/Code/yang/seed_iv/data/seed_iv_eeg_1'
    face_path = '/home/rao/Code/yang/seed_iv/data/seed_iv_eye_1'
    get_file_path(eeg_path, file_eeg_list, dir_list)
    get_file_path(face_path, file_eye_list, dir_list)
    file_eeg_seq.extend(file_eeg_list[6:])
    file_eeg_seq.extend(file_eeg_list[:6])

    file_eye_seq.extend(file_eye_list[6:])
    file_eye_seq.extend(file_eye_list[:6])


    for sub in range(15):
        file_eeg = file_eeg_seq[int(sub) - 1]
        file_eye = file_eye_seq[int(sub) - 1]
        eeg_data = scipy.io.loadmat(file_eeg)
        eye_data = scipy.io.loadmat(file_eye)

        all_eeg_data, all_labels, all_eye_data = [], [], []
        for i in clip_num_list:
            data_eeg = eeg_data['de_movingAve' + i]
            data_eye = eye_data['eye_' + i].reshape(-1, 31)

            data_eeg = scaler.fit_transform(data_eeg.transpose(1, 2, 0).reshape(-1, 62)).reshape(-1, 5, 62).transpose(0, 2, 1)  #
            data_eye = scaler.fit_transform(data_eye)
            label_temp = np.array(label[int(i) - 1]).repeat(data_eeg.shape[0])
            data_eeg_seq, label_seq = get_seq_data(data_eeg, label_temp)
            data_eye_seq, _ = get_seq_data(data_eye, label_temp)
            all_eeg_data.append(data_eeg_seq)
            all_labels.append(label_seq)
            all_eye_data.append(data_eye_seq)

        all_eeg_data = torch.Tensor(np.vstack(all_eeg_data))
        all_eeg_data = all_eeg_data.reshape(all_eeg_data.shape[0], all_eeg_data.shape[1], -1)
        all_labels = torch.Tensor(np.concatenate(all_labels))
        all_eye_data = torch.Tensor(np.vstack(all_eye_data))

        print('subject: ', sub)
        k = 5
        kf = KFold(n_splits=k, shuffle=True, random_state=42)

        train_loss_sub, train_acc_sub, val_acc_sub, val_loss_sub, F1_sub, R_sub = [], [], [], [], [], []

        for fold, (train_idx, val_idx) in enumerate(kf.split(all_eeg_data)):
            print(f"Fold {fold + 1}/{k}")

            X_train_eeg, X_test_eeg = all_eeg_data[train_idx], all_eeg_data[val_idx]
            X_train_eye, X_test_eye = all_eye_data[train_idx], all_eye_data[val_idx]
            y_train, y_test = all_labels[train_idx], all_labels[val_idx]

            train_ds = Mydataset(X_train_eeg, X_train_eye, y_train)
            test_ds = Mydataset(X_test_eeg, X_test_eye, y_test)
            train_loader = torch.utils.data.DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, drop_last=True)
            test_loader = torch.utils.data.DataLoader(test_ds, batch_size=config.batch_size, shuffle=False, drop_last=True)

            t_model = TeacherNet(eeg_dim=310, eye_dim=31,
                                 hidden_size=256, num_layers=1,
                                 dim=256, heads=1, dim_head=256,
                                 mlp_dim=512, num_classes=4, dropout=0.5).to(device)

            model = StudentNet(eeg_dim=310, eye_dim=31,
                               hidden_size=256, num_layers=1,
                               dim=256, heads=1, dim_head=256,
                               mlp_dim=512, num_classes=4, dropout=0.5).to(device)

            # train_acc, train_loss, val_acc, val_loss \
            #     = pretrain.train_teacher(t_model, train_loader, test_loader, device, config.epoch, sub, fold)
            train_acc, train_loss, val_acc, val_loss, F1, R\
                = train.train_distillation(model, t_model, train_loader, test_loader, device, config.epoch, sub, fold)

            train_acc_sub.append(train_acc)
            train_loss_sub.append(train_loss)
            val_acc_sub.append(val_acc)
            val_loss_sub.append(val_loss)
            F1_sub.append(F1)
            R_sub.append(R)

        aver_acc_sub = sum(val_acc_sub) / len(val_acc_sub)
        aver_loss_sub = sum(val_loss_sub) / len(val_loss_sub)
        aver_F1_sub = sum(F1_sub) / len(F1_sub)
        aver_R_sub = sum(R_sub) / len(R_sub)

        val_acc_list.append(aver_acc_sub)
        val_loss_list.append(aver_loss_sub)
        F1_list.append(aver_F1_sub)
        R_list.append(aver_R_sub)

    aver_acc = sum(val_acc_list) / len(val_acc_list)
    aver_loss = sum(val_loss_list) / len(val_loss_list)
    aver_F1 = sum(F1_list) / len(F1_list)
    aver_R = sum(R_list) / len(R_list)
    print(val_acc_list)
    print('acc', aver_acc, 'std', torch.std(torch.tensor(val_acc_list, dtype=torch.float32)))
    print('loss', aver_loss)
    print('F1', aver_F1, 'std', torch.std(torch.tensor(F1_list, dtype=torch.float32)))
    print('R', aver_R, 'std', torch.std(torch.tensor(R_list, dtype=torch.float32)))

    end_time = time.time()
    run_time = end_time - start_time
    # 将输出的秒数保留两位小数
    if int(run_time) < 60:
        print(f'训练用时为:{round(run_time, 2)}s' + '\n')
    else:
        print(f'训练用时为:{round(run_time / 60, 2)}minutes' + '\n')