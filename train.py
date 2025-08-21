import torch
import torch.nn as nn
import torch.optim as optim
from loss import MAD, kl_loss
import config
from utils import schedule
import time
import numpy as np
from scipy.io import savemat
from sklearn.metrics import f1_score, recall_score
BATCHSIZE = 8

def train_distillation(StudentNet, TeacherNet, train_loader, val_loader, device, epochs, sub, fold):

    # start_time = time.time()
    # 加载预训练教师模型 [1]()
    TeacherNet.load_state_dict(torch.load(config.save_index + '/seed_iv/Best_fold_tea/teacher_sub_' + str(sub) + '_fold_' + str(fold) + '.pt'))
    TeacherNet.eval()

    for param in TeacherNet.parameters():
        param.requires_grad = False


    optimizer = optim.Adam(StudentNet.parameters(), lr=config.lr, weight_decay=1e-5)
    schedule_lr = schedule(optimizer)
    scheduler_warm = schedule_lr.get_warm_scheduler(milestones=[], warmup_iters=len(train_loader) * 5)  #
    scheduler_step = schedule_lr.get_milestone_scheduler(milestones=[5, 10], gamma=0.5)
    criterion1 = nn.CrossEntropyLoss()
    criterion2 = MAD()
    criterion3 = kl_loss()

    best_acc, f1 = 0.0, 0.0
    train_acces, train_losses, val_acces, val_losses, f_score, RECALL_score = [], [], [], [],[],[]

    global tes_pdt_sub_log, tes_tgt_sub_log, tes_acc_sub_log, tes_loss_sub_log, out_list
    tes_tgt_sub_log, tes_pdt_sub_log, tes_acc_sub_log, tes_loss_sub_log, out_list = [], [], [], [], []



    for epoch in range(epochs):

        tes_pdt_epo_log, tes_tgt_epo_log, output = [], [], []

        StudentNet.train()
        loss_train = 0.0
        total_train = 0.0
        correct_train = 0.0

        for i, (v, labels) in enumerate(train_loader):
            optimizer.zero_grad()
            v[0] = v[0].to(device)
            v[1] = v[1].to(device)
            label = labels.view(-1).to(device)
            # 教师推理
            with torch.no_grad():
                fm_t, logit_t = TeacherNet(v, label)
            fm_s, pre_s, _ = StudentNet(v, label)

            loss1 = criterion1(pre_s, label.long())
            loss2 = criterion2(fm_s, fm_t, logit_t)
            loss3 = criterion3(logit_t, pre_s, temperature=5.0)
            loss = loss1 + loss2 + loss3

            # loss = 0.5 * loss2 + 0.4 * loss3
            loss.backward()
            if epoch < 5:
                scheduler_warm.step()
            optimizer.step()
            loss_train += loss.item()

            with torch.no_grad():
                total_train += pre_s.size(0)
                train_correct = (pre_s.argmax(1) == label).sum().item()
                correct_train += train_correct
        epoch_train_acc = correct_train / total_train
        epoch_train_loss = loss_train / total_train

        if epoch >= 5:
            scheduler_step.step()
        StudentNet.eval()
        val_loss = 0.0
        total_val = 0
        correct_val = 0
        with torch.no_grad():
            label_test = torch.zeros((BATCHSIZE))
            predicted_shot_two_test = torch.zeros((BATCHSIZE))

            for i, (v, labels) in enumerate(val_loader):

                v[0] = v[0].to(device)
                v[1] = v[1].to(device)
                label = labels.view(-1).to(device)

                fm_s, pre_test, _ = StudentNet(v, label)

                predicts = pre_test.data.cpu().numpy()
                output.append(predicts)

                loss = criterion1(pre_test, label.long())
                val_loss += loss.item()
                total_val += pre_test.size(0)
                val_correct = (pre_test.argmax(1) == label).sum().item()
                correct_val += val_correct

                tmp_pdt_tes_bth = np.argmax(pre_test.data.cpu().numpy(), axis=1)  # 8
                tmp_tgt_tes_bth = label.data.cpu().numpy()  # 8

                tes_pdt_epo_log.append(list(tmp_pdt_tes_bth))
                tes_tgt_epo_log.append(list(tmp_tgt_tes_bth))

                label_test = torch.cat((label_test, label.detach().cpu()))
                predicted_shot_two_test = torch.cat((predicted_shot_two_test, pre_test.argmax(1).detach().cpu()))

            epoch_val_acc = correct_val / total_val
            epoch_val_loss = val_loss / total_val
            f = f1_score(label_test, predicted_shot_two_test, average='macro')
            r = recall_score(label_test, predicted_shot_two_test, average='macro')


            out_list.append(output)

            if epoch_val_acc > best_acc:
                best_acc = epoch_val_acc
                # torch.save(StudentNet.state_dict(), config.save_index + '/seed_iv/best_stu_params/stu_sub_' + str(sub) + '_fold_' + str(fold) + '.pt')
                # torch.save(StudentNet.state_dict(), config.save_index + '/seed_iv/best_stu_fold/stu_sub_' + str(sub) + '_fold_' + str(fold) + '.pt')

        train_acces.append(epoch_train_acc)
        train_losses.append(epoch_train_loss)
        val_acces.append(epoch_val_acc)
        val_losses.append(epoch_val_loss)

        tes_loss_sub_log.append([epoch, epoch_val_loss])
        tes_pdt_sub_log.append([epoch, tes_pdt_epo_log])
        tes_tgt_sub_log.append([epoch, tes_tgt_epo_log])
        tes_acc_sub_log.append([epoch, epoch_val_acc])

        f_score.append(f)
        RECALL_score.append(r)

        print(f"sub:{sub} | fold [{fold + 1}] | epoch [{epoch + 1}/{epochs}] | "
              f"train Loss: {epoch_train_loss:.4f} | train_acc：{epoch_train_acc:.4f} | val loss: {epoch_val_loss:.4f} | val acc: {epoch_val_acc:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")

    train_acc = train_acces[val_acces.index(max(val_acces))]
    train_loss = train_losses[val_acces.index(max(val_acces))]
    val_acc = max(val_acces)
    val_loss = val_losses[val_acces.index(max(val_acces))]


    path_tes_acc_glo_log = './logs_fold/Sub%d_tes_acc_fold%d.mat' % (sub, fold)
    path_tes_pdt_glo_log = './logs_fold/Sub%d_tes_pdt_fold%d.mat' % (sub, fold)
    path_tes_tgt_glo_log = './logs_fold/Sub%d_tes_tgt_fold%d.mat' % (sub, fold)
    path_tes_loss_glo_log = './logs_fold/Sub%d_tes_loss_fold%d.mat' % (sub, fold)

    savemat(path_tes_acc_glo_log, {'tes_acc_sub_log': np.array(tes_acc_sub_log, dtype=object)})
    savemat(path_tes_pdt_glo_log, {'tes_pdt_sub_log': np.array(tes_pdt_sub_log, dtype=object)})
    savemat(path_tes_tgt_glo_log, {'tes_tgt_sub_log': np.array(tes_tgt_sub_log, dtype=object)})
    savemat(path_tes_loss_glo_log, {'tes_loss_sub_log': np.array(tes_loss_sub_log, dtype=object)})

    F1 = f_score[val_acces.index(max(val_acces))]
    R = RECALL_score[val_acces.index(max(val_acces))]

    return train_acc, train_loss, val_acc, val_loss, F1, R






