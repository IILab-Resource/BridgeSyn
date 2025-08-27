from torch.utils.data import Dataset
import numpy as np
from tqdm import tqdm
import torch
import pandas as pd
from torch.utils.data import DataLoader
from torch_geometric.data import Batch


class BridgeSynDataset(Dataset):
    def __init__(self,  smiles1, smiles2, celllines, labels, drug2embedding_img, drug2embedding_umol):
        self.labels = labels
        self.length = len(self.labels)
        self.smiles1 = smiles1
        self.smiles2 = smiles2
        self.celllines = celllines
        self.drug2embedding_img = drug2embedding_img
        self.drug2embedding_umol = drug2embedding_umol


    def pack_emb(self, pro_seq_emb, max_len):
        if pro_seq_emb.shape[0] < max_len:
            pro_seq_emb = np.concatenate((pro_seq_emb, np.zeros(
                (max_len-pro_seq_emb.shape[0], pro_seq_emb.shape[1]))), 0)
        else:
            pro_seq_emb = pro_seq_emb[:max_len, :]
        return pro_seq_emb

    def __getitem__(self, idx):
        label = self.labels[idx]
        cell_features = torch.FloatTensor(self.celllines[idx])
        drug1_smiles = self.smiles1[idx]
        drug2_smiles = self.smiles2[idx]

        drug1_img = torch.FloatTensor(self.drug2embedding_img[drug1_smiles])
        drug2_img = torch.FloatTensor(self.drug2embedding_img[drug2_smiles])


        drug1_unimol = torch.FloatTensor(self.pack_emb(
            self.drug2embedding_umol[self.smiles1[idx]], 64))
        drug2_unimol = torch.FloatTensor(self.pack_emb(
            self.drug2embedding_umol[self.smiles2[idx]], 64))

        # print(drug1_img.size(), drug2_img.size())


        return drug1_img, drug2_img, drug1_unimol, drug2_unimol, cell_features, torch.FloatTensor([label])

    def __len__(self):
        return self.length





class ClusterTrmDataset(Dataset):
    def __init__(self,  smiles1, smiles2, celllines, labels, drug2embeddings):
        self.labels = labels
        self.length = len(self.labels)
        self.smiles1 = smiles1
        self.smiles2 = smiles2
        self.celllines = celllines
        self.drug2embeddings = drug2embeddings

    def pack_emb(self, pro_seq_emb, max_len):
        if pro_seq_emb.shape[0] < max_len:
            pro_seq_emb = np.concatenate((pro_seq_emb, np.zeros(
                (max_len-pro_seq_emb.shape[0], pro_seq_emb.shape[1]))), 0)
        else:
            pro_seq_emb = pro_seq_emb[:max_len, :]
        return pro_seq_emb

    def __getitem__(self, idx):
        label = self.labels[idx]
        cell_features = torch.FloatTensor(self.celllines[idx])
        drug1_emb = torch.FloatTensor(self.pack_emb(
            self.drug2embeddings[self.smiles1[idx]], 64))
        drug2_emb = torch.FloatTensor(self.pack_emb(
            self.drug2embeddings[self.smiles2[idx]], 64))

        return drug1_emb, drug2_emb, cell_features, torch.FloatTensor([label])

    def __len__(self):
        return self.length



CHARISOSMISET = {"#": 29, "%": 30, ")": 31, "(": 1, "+": 32, "-": 33, "/": 34, ".": 2,
                 "1": 35, "0": 3, "3": 36, "2": 4, "5": 37, "4": 5, "7": 38, "6": 6,
                 "9": 39, "8": 7, "=": 40, "A": 41, "@": 8, "C": 42, "B": 9, "E": 43,
                 "D": 10, "G": 44, "F": 11, "I": 45, "H": 12, "K": 46, "M": 47, "L": 13,
                 "O": 48, "N": 14, "P": 15, "S": 49, "R": 16, "U": 50, "T": 17, "W": 51,
                 "V": 18, "Y": 52, "[": 53, "Z": 19, "]": 54, "\\": 20, "a": 55, "c": 56,
                 "b": 21, "e": 57, "d": 22, "g": 58, "f": 23, "i": 59, "h": 24, "m": 60,
                 "l": 25, "o": 61, "n": 26, "s": 62, "r": 27, "u": 63, "t": 28, "y": 64}


def label_smiles(line, MAX_SMI_LEN=128, smi_ch_ind=CHARISOSMISET):
    X = np.zeros(MAX_SMI_LEN)
    for i, ch in enumerate(line[:MAX_SMI_LEN]):  # x, smi_ch_ind, y
        X[i] = smi_ch_ind[ch]

    return X

class ClusterTrmDatasetV2(Dataset):
    def __init__(self,  smiles1, smiles2, celllines, labels, drug2embeddings):
        self.labels = labels
        self.length = len(self.labels)
        self.smiles1 = smiles1
        self.smiles2 = smiles2
        self.celllines = celllines
        self.drug2embeddings = drug2embeddings

    def pack_emb(self, pro_seq_emb, max_len):
        if pro_seq_emb.shape[0] < max_len:
            pro_seq_emb = np.concatenate((pro_seq_emb, np.zeros(
                (max_len-pro_seq_emb.shape[0], pro_seq_emb.shape[1]))), 0)
        else:
            pro_seq_emb = pro_seq_emb[:max_len, :]
        return pro_seq_emb

    def __getitem__(self, idx):
        label = self.labels[idx]
        cell_features = torch.FloatTensor(self.celllines[idx])
        drug1_emb = torch.FloatTensor(self.pack_emb(
            self.drug2embeddings[self.smiles1[idx]], 64))
        drug2_emb = torch.FloatTensor(self.pack_emb(
            self.drug2embeddings[self.smiles2[idx]], 64))


        drug_SMILES1 = torch.LongTensor( label_smiles(self.smiles1[idx]) )
        drug_SMILES2 = torch.LongTensor( label_smiles(self.smiles2[idx]) )

        return drug1_emb, drug2_emb, cell_features, drug_SMILES1, drug_SMILES2, torch.FloatTensor([label])

    def __len__(self):
        return self.length
