from loss import *
import pickle
import numpy as np
import pandas as pd
import torch
import torch.utils.data as Data
from sklearn.model_selection import KFold
import glob
import sys
from dataset import *
from torch.utils.data import DataLoader
from early_stop import EarlyStopping
from prettytable import PrettyTable
from tqdm import tqdm
from sklearn.metrics import r2_score
import sklearn.metrics as metrics
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
from scipy import stats
from sklearn.model_selection import train_test_split
from cluster_trans_net import *
from muon import Muon
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, matthews_corrcoef
from sklearn.metrics import confusion_matrix, mean_squared_error, mean_absolute_error
import os
import argparse


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True


def compute_cls_metrics(y_true, y_prob):

    y_pred = np.array(y_prob) > 0.5

    roc_auc = roc_auc_score(y_true, y_prob)

    F1 = f1_score(y_true, y_pred, average='binary')

    mcc = matthews_corrcoef(y_true, y_pred)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return F1, roc_auc, mcc,  tn, fp, fn, tp


def compute_reg_metrics(y_true, y_prob):
    y_true = y_true.flatten().astype(float)
    y_prob = y_prob.flatten().astype(float)

    r2 = r2_score(y_true, y_prob)
    r, _ = stats.pearsonr(y_true, y_prob)
    rmse = mean_squared_error(y_true, y_prob, squared=False)
    mae = mean_absolute_error(y_true, y_prob)
    return r2, r, rmse, mae


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n

    def get_average(self):
        self.avg = self.sum / (self.count + 1e-12)

        return self.avg


'''--------'''


def get_data(dataset):
    if dataset == 'ONEIL':
        drug_smiles_file = '../Data/ONEIL-COSMIC/drug_smiles.csv'
        cline_feature_file = '../Data/ONEIL-COSMIC/cell line_gene_expression.csv'
        drug_synergy_file = '../Data/ONEIL-COSMIC/drug_synergy.csv'
        # cell_prot_emb_file = '/home/wjj/data/drugsyn/ONEIL_cell_protein_hand_embedding.pkl'
        cell_prot_emb_file1 = '/home/wjj/data/drugsyn/ONEIL_cell_protein_bert_embedding2D_whiten_mean.pkl'
        cell_prot_emb_file2 = '../embeddings/ONEIL_cell_protein_esmc_embedding2D_whiten_mean.pkl'

    else:
        drug_smiles_file = '../Data/ALMANAC-COSMIC/drug_smiles.csv'
        cline_feature_file = '../Data/ALMANAC-COSMIC/cell line_gene_expression.csv'
        drug_synergy_file = '../Data/ALMANAC-COSMIC/drug_synergy.csv'
        cell_prot_emb_file1 = '/home/wjj/data/drugsyn/ALMANAC_cell_protein_bert_embedding2D_whiten_mean.pkl'
        cell_prot_emb_file2 = '../embeddings/ALMANAC_cell_protein_esmc_embedding2D_whiten_mean.pkl'

    drug = pd.read_csv(drug_smiles_file, sep=',', header=0, index_col=[0])
#  BridgeSyn/embeddings/UniMol1_Fisd_ALMANAC.pickle
    # with open(f'../embeddings/UniMol1_{dataset}.pickle', 'rb') as f:
    #     drug_embedding_umol = pickle.load(f)

    with open(f'../embeddings/bert_{dataset}.pickle', 'rb') as f:
        drug_embedding_umol = pickle.load(f)

    gene_data = pd.read_csv(cline_feature_file, sep=',',
                            header=0, index_col=[0])

    cline_num = len(gene_data.index)

    cline2id = dict(zip(gene_data.index, range(cline_num)))

    id2cline = {val: key for key, val in cline2id.items()}

    # cline2vec = dict(zip(gene_data.index, np.array(gene_data.values, dtype='float32')))

    # with open(cell_prot_emb_file1, 'rb') as f:
    #     cline2vec = pickle.load(f)

    with open(cell_prot_emb_file1, 'rb') as f:
        cline2vec = pickle.load(f)

    # cline2vec = {key: np.concatenate([cline2vec1[key], cline2vec2[key]], axis=0) for key in cline2vec1.keys()}

    clineid2vec = {key: cline2vec[cline] for (key, cline) in id2cline.items()}

    synergy_load = pd.read_csv(drug_synergy_file, sep=',', header=0)
    synergy = [[row[0], row[1], cline2id[row[2]], float(row[3])] for index, row in
               synergy_load.iterrows()]

    drugid2smiles = dict(zip(drug['pubchemid'], drug['isosmiles']))

    return synergy, drugid2smiles, clineid2vec, drug_embedding_umol


def data_split(synergy, test_size, rd_seed=0):
    synergy = np.array(synergy)
    train_data, test_data = train_test_split(
        synergy, test_size=test_size, random_state=rd_seed)

    return train_data, test_data


def process_data(synergy, drug2smiles, cline2vec, task_name='classification'):
    processed_synergy = []
    # 将编号转化为对应的smile和细胞系向量
    for row in synergy:
        processed_synergy.append([drug2smiles[row[0]], drug2smiles[row[1]],
                                  cline2vec[row[2]],   float(row[3])])

    if task_name == 'classification':
        threshold = 30
        for row in processed_synergy:
            row[3] = 1 if row[3] >= threshold else 0

    return np.array(processed_synergy, dtype=object)


def fwd_pass(model, batch_x, y=None, criterion=None, train=False, reverse=False):
    if reverse:
        out = model(batch_x[1], batch_x[0], batch_x[2], batch_x[3], batch_x[4])
    else:
        out = model(*batch_x)
    if train:
        optimizer.zero_grad()
    loss = criterion(out.view(-1), y.view(-1))
    if train:
        loss.backward()
        optimizer.step()

    return loss, out


def run_a_train_epoch(device, epoch, num_epochs, model, data_loader, loss_criterion, optimizer, scheduler, ema):
    model.train()
    tbar = tqdm(enumerate(data_loader), total=len(data_loader))

    for id,  (*x, y) in tbar:

        for i in range(len(x)):
            x[i] = x[i].to(device)
        y = y.to(device)

        # big_x0 = torch.cat([ x[0], x[1] ], dim=0)  # 形状 [2B, ...]
        # big_x1 = torch.cat([ x[1], x[0] ], dim=0)  # 形状 [2B, ...]
        # big_c  = torch.cat([ x[2], x[2] ], dim=0)  # 形状 [2B, ...]
        # big_y  = torch.cat([ y,    y    ], dim=0)  # 形状 [2B]

        # loss_a, pred_a = fwd_pass(model, x, y, loss_criterion, True)
        # # x[0], x[1] = x[1], x[0]
        # loss_b, pred_b = fwd_pass(model, x, y, loss_criterion, True, True)
        # loss = (loss_a + loss_b)/2

        optimizer.zero_grad()
        output = model(*x)
        main_loss = loss_criterion(output.view(-1), y.view(-1))
        # aux_loss = aux_loss_criterion(features, y)
        loss = main_loss  # + aux_loss
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(model.parameters(), 1)

        optimizer.step()
        # if scheduler is not None:
        #     scheduler.step()
        tbar.set_description(
            f' * Train Epoch {epoch} Loss={loss.item()  :.3f}')
        # tbar.set_description(f' * Train Epoch {epoch} Loss={loss.item()  :.3f}  DSLoss={main_loss.item()  :.3f}  AUX_loss={aux_loss.item()  :.3f} ')
        # ema.update(model)


def run_an_eval_epoch(model, data_loader, task_name, criterion, epoch=1):
    model.eval()
    running_loss = AverageMeter()

    with torch.no_grad():
        preds = torch.Tensor()
        trues = torch.Tensor()
        for batch_id, (*x, y) in tqdm(enumerate(data_loader)):
            for i in range(len(x)):
                x[i] = x[i].to(device)
            y = y.to(device)
            # B = x[0].size(0)

            # big_x0 = torch.cat([ x[0], x[1] ], dim=0)  # 形状 [2B, ...]
            # big_x1 = torch.cat([ x[1], x[0] ], dim=0)  # 形状 [2B, ...]
            # big_c  = torch.cat([ x[2], x[2] ], dim=0)  # 形状 [2B, ...]
            # big_y  = torch.cat([ y,    y    ], dim=0)  # 形状 [2B]

            # loss_a, pred_a = fwd_pass(model, x, y, loss_criterion, False)
            # # x[0], x[1] = x[1], x[0]
            # loss_b, pred_b = fwd_pass(model, x, y, loss_criterion, False, True)
            # loss = (loss_a + loss_b)/2
            # logits = (pred_a + pred_b)/2

            logits = model(*x)
            loss = loss_criterion(logits.view(-1), y.view(-1))
            if task_name == 'classification':
                logits = torch.sigmoid(logits)
            preds = torch.cat((preds, logits.cpu()), 0)
            # preds1 = torch.cat((preds1, logits1.cpu()), 0)
            # preds2 = torch.cat((preds2, logits2.cpu()), 0)
            trues = torch.cat((trues, y.view(-1, 1).cpu()), 0)
            running_loss.update(loss.item(), y.size(0))
        preds, trues = preds.numpy().flatten(), trues.numpy().flatten()
    val_loss = running_loss.get_average()

    return preds, trues, val_loss


def ptable_to_csv(table, filename, headers=True):
    """Save PrettyTable results to a CSV file.

    Adapted from @AdamSmith https://stackoverflow.com/questions/32128226

    :param PrettyTable table: Table object to get data from.
    :param str filename: Filepath for the output CSV.
    :param bool headers: Whether to include the header row in the CSV.
    :return: None
    """
    raw = table.get_string()
    data = [tuple(filter(None, map(str.strip, splitline)))
            for line in raw.splitlines()
            for splitline in [line.split('|')] if len(splitline) > 1]
    if table.title is not None:
        data = data[1:]
    if not headers:
        data = data[1:]
    with open(filename, 'w') as f:
        for d in data:
            f.write('{}\n'.format(','.join(d)))


def init_weights(m):
    if type(m) == nn.Linear:
        torch.nn.init.xavier_normal_(m.weight)

        # nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
        # torch.nn.init.kaiming_normal_(m.weight)


def get_optimizer(optimizer_name, model, lr=1e-3, wd=0.1):
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.95)
        )
    elif optimizer_name == "muon":
        muon_params = [
            p
            for name, p in model.named_parameters()
            if p.ndim == 2
        ]
        adamw_params = [
            p
            for name, p in model.named_parameters()
            if not p.ndim == 2
        ]

        return Muon(
            lr=lr,
            wd=wd,
            muon_params=muon_params,
            adamw_params=adamw_params,
        )
    else:
        assert 0, "optimizer not supported"


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Multiple Expert DTI')

    # 添加一个可选参数，使用 -v 或 --verbose 来表示
    parser.add_argument('-m', '--mode',
                        action='store')
    parser.add_argument('-d', '--device_id', action='store')
    parser.add_argument('-c', '--cv_model', action='store')

    # 解析命令行参数
    args = parser.parse_args()
    cv_model = int(args.cv_model)
    mode = int(args.mode)
    if mode == 1:
        dataset_name = 'ALMANAC'  # or ONEIL or # ALMANAC-COSMIC
        print(dataset_name)
        task_name = 'regression'  # regression classification
        cv_mode_ls = [cv_model]
    else:
        dataset_name = 'ONEIL'  # or ONEIL or # ALMANAC-COSMIC
        print(dataset_name)
        task_name = 'regression'  # regression classification
        cv_mode_ls = [cv_model]

    device = torch.device("cuda:"+str(args.device_id)
                          if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 128

    seed = 42
    setup_seed(seed)
    for cv_mode in cv_mode_ls:
        # 切分训练集和测试集
        synergy, drugid2smiles, clineid2vec, drug_embedding_umol = get_data(
            dataset_name)

        lr = 1e-4

        if task_name == 'classification':
            t_tables = PrettyTable(
                ['method', 'F1', 'AUC', 'MCC', 'TP', 'TN', 'FP', 'FN'])
        else:
            t_tables = PrettyTable(['method',   'R2', 'R', 'RMSE', 'MAE'])

        t_tables.float_format = '.3'

        synergy_data, independent_test = data_split(
            synergy, test_size=0.1, rd_seed=seed)

        if cv_mode == 1:  # random split
            cv_data = synergy_data
        elif cv_mode == 2:  # leave_cline
            cv_data = np.unique(synergy_data[:, 2])
        else:  # leave_comb
            cv_data = np.unique(
                np.vstack([synergy_data[:, 0], synergy_data[:, 1]]), axis=1).T

        # leave_out操作在测试集上进行
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        for test_fold, (cv_index, test_index) in enumerate(kf.split(cv_data)):

            if cv_mode == 1:
                synergy_cv, synergy_test = cv_data[cv_index], cv_data[test_index]
            elif cv_mode == 2:
                cline_cv, cline_test = cv_data[cv_index], cv_data[test_index]
                synergy_cv = np.array(
                    [i for i in synergy_data if i[2] in cline_cv])
                synergy_test = np.array(
                    [i for i in synergy_data if i[2] in cline_test])
            else:
                pair_cv, pair_test = cv_data[cv_index], cv_data[test_index]
                synergy_cv = np.array(
                    [j for i in pair_cv for j in synergy_data if (i[0] == j[0]) and (i[1] == j[1])])
                synergy_test = np.array(
                    [j for i in pair_test for j in synergy_data if (i[0] == j[0]) and (i[1] == j[1])])

            synergy_cv = process_data(synergy_cv, drug2smiles=drugid2smiles,
                                      cline2vec=clineid2vec,   task_name=task_name)
            synergy_test = process_data(synergy_test, drug2smiles=drugid2smiles,
                                        cline2vec=clineid2vec,   task_name=task_name)

            ind_synergy_test = process_data(independent_test, drug2smiles=drugid2smiles,
                                            cline2vec=clineid2vec,   task_name=task_name)

            synergy_train, synergy_validation = data_split(
                synergy_cv, test_size=0.1, rd_seed=seed)

            # trn_ds = ClusterTrmDataset(synergy_train[:,0], synergy_train[:,1], synergy_train[:,2], synergy_train[:,3],    drug_embedding_umol, drug_embedding_bert )
            # val_ds = ClusterTrmDataset(synergy_validation[:,0], synergy_validation[:,1], synergy_validation[:,2], synergy_validation[:,3],  drug_embedding_umol, drug_embedding_bert)
            # test_ds = ClusterTrmDataset(synergy_test[:,0], synergy_test[:,1], synergy_test[:,2], synergy_test[:,3],    drug_embedding_umol, drug_embedding_bert)

            trn_ds = ClusterTrmDatasetV2(
                synergy_train[:, 0], synergy_train[:, 1], synergy_train[:, 2], synergy_train[:, 3],    drug_embedding_umol)
            val_ds = ClusterTrmDatasetV2(
                synergy_validation[:, 0], synergy_validation[:, 1], synergy_validation[:, 2], synergy_validation[:, 3],  drug_embedding_umol)
            test_ds = ClusterTrmDatasetV2(
                synergy_test[:, 0], synergy_test[:, 1], synergy_test[:, 2], synergy_test[:, 3],    drug_embedding_umol)
            ind_test_ds = ClusterTrmDatasetV2(
                ind_synergy_test[:, 0], ind_synergy_test[:, 1], ind_synergy_test[:, 2], ind_synergy_test[:, 3],    drug_embedding_umol)

            train_loader = DataLoader(
                trn_ds, batch_size=BATCH_SIZE,   shuffle=True, num_workers=12)
            test_loader = DataLoader(
                test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=8)
            valid_loader = DataLoader(
                val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=8)
            ind_test_loader = DataLoader(
                ind_test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=8)

            # train_loader = DataLoader(trn_ds, batch_size= BATCH_SIZE,   shuffle=True, num_workers=8, collate_fn = trn_ds.collate_fn )
            # test_loader = DataLoader(test_ds, batch_size= BATCH_SIZE, shuffle=False, num_workers=8, collate_fn = trn_ds.collate_fn  )
            # valid_loader = DataLoader(val_ds, batch_size= BATCH_SIZE, shuffle=False, num_workers=8, collate_fn = trn_ds.collate_fn )

            model = LQDDSModel().to(device)
            # model.apply(init_weights)

            # + list(multitaskloss_instance.parameters())
            params = list(model.parameters())

            # optimizer = torch.optim.AdamW(params, lr )
            optimizer = get_optimizer('muon', model, lr=lr, wd=0.1)
            ema = None  # EMA(model, decay=0.99)
            stopper = EarlyStopping(
                mode='lower', patience=25, filename='../models/bert-bert-' + task_name + dataset_name+str(cv_mode))
            num_epochs = 1000
            if task_name == 'classification':
                loss_criterion = nn.BCEWithLogitsLoss()
            else:
                loss_criterion = nn.MSELoss()

            scheduler = None
            # scheduler = WarmupStableDecayLR(
            #     optimizer,
            #     warmup_steps=1000,
            #     stable_steps=5000,
            #     decay_steps=10000,
            #     eta_min=1e-6
            # )
            # print(scheduler.get_lr(),'----------')
            for epoch in range(num_epochs):
                # Train
                # multitaskloss_instance.train()
                run_a_train_epoch(device, epoch, num_epochs, model,
                                  train_loader, loss_criterion, optimizer, scheduler, ema)
                # Validation and early stop
                val_pred, val_true, val_loss = run_an_eval_epoch(
                    model, valid_loader, task_name, loss_criterion, epoch)

                if task_name == 'classification':
                    e_tables = PrettyTable(
                        ['epoch', 'F1', 'AUC', 'MCC', 'TP', 'TN', 'FP', 'FN'])
                    F1, roc_auc, mcc,  tn, fp, fn, tp = compute_cls_metrics(
                        val_true, val_pred)
                    row = [epoch, F1, roc_auc, mcc,  tp, tn, fp, fn]
                else:
                    e_tables = PrettyTable(
                        ['epoch-'+str(cv_mode),  'R2', 'R', 'RMSE', 'MAE'])
                    r2, r, rmse, mae = compute_reg_metrics(val_true, val_pred)
                    row = [epoch, r2, r, rmse, mae]

                early_stop = stopper.step(val_loss, model)
                e_tables.float_format = '.3'

                e_tables.add_row(row)
                print(e_tables)
                if early_stop:
                    break
            stopper.load_checkpoint(model)
            print('---------------------------------------------------Test---------------------------------------------------')
            test_pred, test_y, test_loss = run_an_eval_epoch(
                model, test_loader, task_name, loss_criterion)

            if task_name == 'classification':
                F1, roc_auc, mcc,  tn, fp, fn, tp = compute_cls_metrics(
                    test_y, test_pred)
                row = ['test', F1, roc_auc, mcc,  tp, tn, fp, fn]
            else:
                r2, r, rmse, mae = compute_reg_metrics(test_y, test_pred)
                row = ['test', r2, r, rmse, mae]

            t_tables.add_row(row)

            test_pred, test_y, test_loss = run_an_eval_epoch(
                model, ind_test_loader, task_name, loss_criterion)

            if task_name == 'classification':
                F1, roc_auc, mcc,  tn, fp, fn, tp = compute_cls_metrics(
                    test_y, test_pred)
                row = ['ind_test', F1, roc_auc, mcc,  tp, tn, fp, fn]
            else:
                r2, r, rmse, mae = compute_reg_metrics(test_y, test_pred)
                row = ['ind_test', r2, r, rmse, mae]

            t_tables.add_row(row)

            print(t_tables)

            print('---------------------------------------------------Test---------------------------------------------------')
        results_filename = '../result/bert-bert-' + task_name + \
            '-' + dataset_name + '-' + str(cv_mode) + '.csv'
        ptable_to_csv(t_tables, results_filename)

        df = pd.read_csv(results_filename)

        grouped = df.groupby("method").agg(['mean', 'std']).round(4)

        # 3. 重建一个扁平 DataFrame，方便写入原文件
        rows = []
        for method in grouped.index:
            mean_row = grouped.loc[method].xs('mean', level=1)
            mean_row['method'] = f"{method}-mean"
            rows.append(mean_row)

            std_row = grouped.loc[method].xs('std', level=1)
            std_row['method'] = f"{method}-std"
            rows.append(std_row)

        summary_df = pd.DataFrame(rows)

        # 4. 统一列顺序（与原文件一致）
        summary_df = summary_df[['method', 'R2', 'R', 'RMSE', 'MAE']]

        # 5. 追加到原文件
        df_out = pd.concat([df, summary_df], ignore_index=True)
        df_out.to_csv(results_filename, index=False)

        # columns_to_calculate = ['R2', 'R', 'RMSE', 'MAE']
        # means = df[columns_to_calculate].mean()
        # variances = df[columns_to_calculate].var()
        # means = means.round(3)
        # variances = variances.round(3)
        # stats_df = pd.DataFrame({
        #     'method': ['均值', '方差'],
        #     'R2': [means['R2'], variances['R2']],
        #     'R': [means['R'], variances['R']],
        #     'RMSE': [means['RMSE'], variances['RMSE']],
        #     'MAE': [means['MAE'], variances['MAE']]
        # })
        # combined_df = pd.concat([df, stats_df], ignore_index=True)
        # combined_df.to_csv(results_filename, index=False)
