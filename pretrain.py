import torch
import torch.nn as nn
from utils import Metrics, schedule
import config
from utils import EarlyStopping
import time


def train_teacher(model, train_loader, val_loader, device,  epochs, sub, fold):
    # start_time = time.time()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=1e-5)
    schedule_lr = schedule(optimizer)
    scheduler_warm = schedule_lr.get_warm_scheduler(milestones=[], warmup_iters=len(train_loader) * 5)
    scheduler_step = schedule_lr.get_milestone_scheduler(milestones=[5, 10], gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    model.to(device)
    best_loss = float('inf')
    train_acces, train_losses, val_acces, val_losses = [], [], [], []

    for epoch in range(epochs):
        # 训练阶段
        model.train()
        loss_train = 0.0
        total_train = 0.0
        correct_train = 0.0

        for i, (v, labels) in enumerate(train_loader):
            optimizer.zero_grad()
            v[0] = v[0].to(device)
            v[1] = v[1].to(device)
            label = labels.view(-1).to(device)

            _, pre = model(v, label)
            loss = criterion(pre, label.long())
            loss.backward()
            if epoch < 5:
                scheduler_warm.step()
            optimizer.step()
            loss_train += loss.item()
            with torch.no_grad():
                total_train += pre.size(0)
                train_correct = (pre.argmax(1) == label).sum().item()
                correct_train += train_correct
        epoch_train_acc = correct_train / total_train
        epoch_train_loss = loss_train / total_train

        # 验证阶段
        early_stopping = EarlyStopping(patience=5)
        if epoch >= 5:
            scheduler_step.step()
        model.eval()
        val_loss = 0.0
        total_val = 0
        correct_val = 0
        with torch.no_grad():

            for i, (v, labels) in enumerate(val_loader):

                v[0] = v[0].to(device)
                v[1] = v[1].to(device)
                label = labels.view(-1).to(device)

                _, pre_test = model(v, label)
                loss = criterion(pre_test, label.long())
                val_loss += loss.item()
                total_val += pre_test.size(0)
                val_correct = (pre_test.argmax(1) == label).sum().item()
                correct_val += val_correct
            epoch_val_acc = correct_val / total_val
            epoch_val_loss = val_loss / total_val


        early_stopping(epoch_val_loss)
        if early_stopping.early_stop:
            print(f"Early stopping at epoch {epoch + 1}")
            break
        if epoch_val_loss < best_loss:
            best_loss = epoch_val_loss
            torch.save(model.state_dict(), config.save_index + '/seed_iv/Best_fold_tea/teacher_sub_' + str(sub) +'_fold_'+ str(fold) + '.pt')

        print(f"sub:{sub} | epoch [{epoch + 1}/{epochs}] | "
                  f"train Loss: {epoch_train_loss:.4f} | train_acc：{epoch_train_acc:.4f} | val loss: {epoch_val_loss:.4f} | val acc: {epoch_val_acc:.4f} | " 
                  f"LR: {optimizer.param_groups[0]['lr']:.2e}")
        train_acces.append(epoch_train_acc)
        train_losses.append(epoch_train_loss)
        val_acces.append(epoch_val_acc)
        val_losses.append(epoch_val_loss)

    train_acc = train_acces[val_acces.index(max(val_acces))]
    train_loss = train_losses[val_acces.index(max(val_acces))]
    val_acc = max(val_acces)
    val_loss = val_losses[val_acces.index(max(val_acces))]

    # end_time = time.time()
    # run_time = end_time - start_time
    # if int(run_time) < 60:
    #     print(f'训练用时为:{round(run_time, 2)}s')
    # else:
    #     print(f'训练用时为:{round(run_time / 60, 2)}minutes')

    return train_acc, train_loss, val_acc, val_loss







