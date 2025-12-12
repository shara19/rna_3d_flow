from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from .flow_objects import Sampleable
import pandas as pd

data_path = '/rna_3d_folding'
train_seq_path = f'{data_path}/train_sequences.csv'
train_label_path = f'{data_path}/train_labels.csv'

MAXLEN = 64

nuc_to_idx = {
    'A': 0,
    'C': 1,
    'G': 2,
    'T': 3,
    'U': 3,
}


class TrainData(Dataset):
    def __init__(self):
        self.training_data = pd.read_csv(train_seq_path)
        self.train_label = pd.read_csv(train_label_path)
        self.train_label['target_id'] = self.train_label['ID'].apply(lambda s: s.rsplit('_', 1)[0])
        self.train_label = self.train_label.groupby('target_id').filter(lambda x: x.notna().all().all())
        self.training_data = self.training_data[self.training_data.target_id.isin(self.train_label.target_id)]

    def __len__(self):
        return len(self.training_data)

    def __getitem__(self, idx):
        # print(idx, int(idx))
        rna_id = self.training_data.iloc[int(idx)].target_id
        sequence = self.training_data.iloc[int(idx)].sequence
        seq_len = len(sequence)

        label = self.train_label[self.train_label['ID'].str.contains(rna_id)][:MAXLEN]
        positions_3d = torch.tensor(label[['x_1', 'y_1', 'z_1']].values).T
        positions_3d = torch.nn.functional.pad(positions_3d, (0, max(MAXLEN - seq_len, 0)), value=0).T

        sequence_idx = [nuc_to_idx[char] if char in nuc_to_idx else 4 for char in sequence[:MAXLEN]]
        sequence_idx = torch.LongTensor(sequence_idx + [5] * max((MAXLEN - seq_len, 0)))
        return rna_id, positions_3d.unsqueeze(dim=0), sequence_idx.unsqueeze(dim=0)


class RNASampler(nn.Module, Sampleable):
    """
    Sampleable wrapper for the MNIST dataset
    """

    def __init__(self):
        super().__init__()
        self.dataset = TrainData()
        self.dummy = nn.Buffer(torch.zeros(1))  # Will automatically be moved when self.to(...) is called...

    def sample(self, num_samples: int, shuffle=True) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            - num_samples: the desired number of samples
        Returns:
            - samples: shape (batch_size, c, h, w)
            - labels: shape (batch_size, label_dim)
        """
        if num_samples > len(self.dataset):
            raise ValueError(f"num_samples exceeds dataset size: {len(self.dataset)}")
        if shuffle:
            indices = torch.randperm(len(self.dataset))[:num_samples]
        else:
            indices = torch.range(0, num_samples - 1)
        ids, samples, labels = zip(*[self.dataset[i] for i in indices])
        samples = torch.stack(samples).to(self.dummy)
        labels = torch.stack(labels).to(self.dummy)
        return ids, samples, labels

