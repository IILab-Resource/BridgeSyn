from torch import nn
import numpy as np
import torch
import torch.nn.functional as F
from einops.layers.torch import Rearrange, Reduce
from einops import rearrange, repeat
import torch
from torch import einsum

import math
from transformers.activations import ACT2FN
import math
from perceiver import *
from torch_geometric.nn import HypergraphConv, GATv2Conv, Set2Set, GCNConv, GATConv, SAGPooling, global_add_pool, TransformerConv, global_mean_pool, GlobalAttention, BatchNorm, global_max_pool, JumpingKnowledge, APPNP
from torch_geometric.utils import to_dense_batch
import torch_geometric


def cluster_dpc_knn(token_dict, cluster_num, k=5, token_mask=None):
    """Cluster tokens with DPC-KNN algorithm.
    Return:
        idx_cluster (Tensor[B, N]): cluster index of each token.
        cluster_num (int): actual cluster number. The same with
            input cluster number
    Args:
        token_dict (dict): dict for token information
        cluster_num (int): cluster number
        k (int): number of the nearest neighbor used for local density.
        token_mask (Tensor[B, N]): mask indicate the whether the token is
            padded empty token. Non-zero value means the token is meaningful,
            zero value means the token is an empty token. If set to None, all
            tokens are regarded as meaningful.
    """
    with torch.no_grad():
        x = token_dict["x"]
        B, N, C = x.shape

        dist_matrix = torch.cdist(x.float(), x.float()) / (C ** 0.5)

        if token_mask is not None:
            token_mask = token_mask > 0
            # in order to not affect the local density, the distance between empty tokens
            # and any other tokens should be the maximal distance.
            dist_matrix = dist_matrix * token_mask[:, None, :] + \
                (dist_matrix.max() + 1) * (~token_mask[:, None, :])

        # get local density

        dist_nearest, index_nearest = torch.topk(
            dist_matrix, k=k, dim=-1, largest=False)
        density = (-(dist_nearest ** 2).mean(dim=-1)).exp()
        # add a little noise to ensure no tokens have the same density.
        density = density + torch.rand(
            density.shape, device=density.device, dtype=density.dtype) * 1e-6

        if token_mask is not None:
            # the density of empty token should be 0
            density = density * token_mask

        # get distance indicator
        mask = density[:, None, :] > density[:, :, None]
        mask = mask.type(x.dtype)
        dist_max = dist_matrix.flatten(1).max(dim=-1)[0][:, None, None]
        dist, index_parent = (dist_matrix * mask +
                              dist_max * (1 - mask)).min(dim=-1)

        # select clustering center according to score
        score = dist * density
        _, index_down = torch.topk(score, k=cluster_num, dim=-1)

        # assign tokens to the nearest center
        dist_matrix = index_points(dist_matrix, index_down)

        idx_cluster = dist_matrix.argmin(dim=1)

        # make sure cluster center merge to itself
        idx_batch = torch.arange(B, device=x.device)[
            :, None].expand(B, cluster_num)
        idx_tmp = torch.arange(cluster_num, device=x.device)[
            None, :].expand(B, cluster_num)
        idx_cluster[idx_batch.reshape(-1),
                    index_down.reshape(-1)] = idx_tmp.reshape(-1)

    return idx_cluster, cluster_num


def merge_tokens(token_dict, idx_cluster, cluster_num, token_weight=None):
    """Merge tokens in the same cluster to a single cluster.
    Implemented by torch.index_add(). Flops: B*N*(C+2)
    Return:
        out_dict (dict): dict for output token information

    Args:
        token_dict (dict): dict for input token information
        idx_cluster (Tensor[B, N]): cluster index of each token.
        cluster_num (int): cluster number
        token_weight (Tensor[B, N, 1]): weight for each token.
    """

    x = token_dict['x']
    idx_token = token_dict['idx_token']
    agg_weight = token_dict['agg_weight']

    B, N, C = x.shape
    if token_weight is None:
        token_weight = x.new_ones(B, N, 1)

    idx_batch = torch.arange(B, device=x.device)[:, None]
    idx = idx_cluster + idx_batch * cluster_num

    all_weight = token_weight.new_zeros(B * cluster_num, 1)
    all_weight.index_add_(dim=0, index=idx.reshape(B * N),
                          source=token_weight.reshape(B * N, 1))
    all_weight = all_weight + 1e-6
    norm_weight = token_weight / all_weight[idx]

    # average token features
    x_merged = x.new_zeros(B * cluster_num, C)
    source = x * norm_weight

    x_merged.index_add_(dim=0, index=idx.reshape(B * N),
                        source=source.reshape(B * N, C).type(x.dtype))
    x_merged = x_merged.reshape(B, cluster_num, C)

    idx_token_new = index_points(idx_cluster[..., None], idx_token).squeeze(-1)
    weight_t = index_points(norm_weight, idx_token)
    agg_weight_new = agg_weight * weight_t
    agg_weight_new / agg_weight_new.max(dim=1, keepdim=True)[0]

    out_dict = {}
    out_dict['x'] = x_merged
    out_dict['token_num'] = cluster_num
    out_dict['idx_token'] = idx_token_new
    out_dict['agg_weight'] = agg_weight_new
    out_dict['mask'] = None
    return out_dict


def index_points(points, idx):
    """Sample features following the index.
    Returns:
        new_points:, indexed points data, [B, S, C]

    Args:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(
        device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


class CTM(nn.Module):
    def __init__(self, sample_ratio, k=5):
        super().__init__()
        self.sample_ratio = sample_ratio
        self.k = k

    def forward(self, token_dict, sample_ratio=None):
        x = token_dict["x"]
        B, N, C = x.shape

        token_weight = x.new_ones(B, N)

        if token_dict["mask"] is not None:
            token_weight.masked_fill_(
                (1 - token_dict["mask"]).to(torch.bool), float("-inf"))
        token_weight = token_weight.unsqueeze(2)
        token_dict['x'] = x

        if sample_ratio is not None:
            cluster_num = max(math.ceil(N * sample_ratio), 1)
        elif self.sample_ratio > 1:
            cluster_num = max(math.ceil(self.sample_ratio), 1)
        else:
            cluster_num = max(math.ceil(N * self.sample_ratio), 1)

        k = min(3, max(cluster_num//2, 1)) if self.k > cluster_num else self.k
        idx_cluster, cluster_num = cluster_dpc_knn(
            token_dict, cluster_num, k, token_mask=token_dict["mask"])

        down_dict = merge_tokens(
            token_dict, idx_cluster, cluster_num, token_weight)
        return down_dict, token_dict


class DynamicAdaptiveProjection(nn.Module):
    """
    动态可适应投影层：
      1. 使用一个两层 MLP 对输入进行投影。
      2. 同时通过一个超网络从输入中生成动态的缩放因子和偏置，
         用于调制投影输出，使其自适应地对齐不同模态的特征。
      3. 当输入和输出维度不同，可额外采用残差连接调整。
    """

    def __init__(self, in_dim, out_dim, hidden_dim=None, dropout=0.1):
        """
        Args:
            in_dim (int): 输入特征维度
            out_dim (int): 输出特征维度
            hidden_dim (int): 投影网络中间层的维度，默认为 out_dim
            dropout (float): Dropout 概率
        """
        super(DynamicAdaptiveProjection, self).__init__()
        if hidden_dim is None:
            hidden_dim = out_dim

        # 基础投影网络
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            # Highway(out_dim),
            # GroupSE(out_dim)
        )

    def forward(self, x):
        """
        Args:
            x: 输入特征张量，形状 (batch_size, in_dim)
        Returns:
            输出特征张量，形状 (batch_size, out_dim)
        """
        proj_out = self.proj(x)  # 基础投影输出
        return proj_out


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.GELU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (batch, channels, seq_len)

        b, c, _ = x.size()
        y = self.pool(x).view(b, c)         # (batch, channels)
        y = self.fc(y).view(b, c, 1)        # (batch, channels, 1)
        return x * y.expand_as(x)          # 通道重标定


class GroupSE(nn.Module):
    def __init__(self, channels, groups=4, reduction=16):
        super(GroupSE, self).__init__()
        assert channels % groups == 0
        self.groups = groups
        self.group_ch = channels // groups
        self.se_blocks = nn.ModuleList([
            SEBlock(self.group_ch, reduction=reduction) for _ in range(groups)
        ])

    def forward(self, x):
        # x: (batch, channels, seq_len)
        x = Rearrange('b c l -> b l c')(x)
        splits = torch.split(x, self.group_ch, dim=1)
        outs = []
        for idx, part in enumerate(splits):
            outs.append(self.se_blocks[idx](part))
        x = torch.cat(outs, dim=1)
        x = Rearrange('b l c -> b c l')(x)
        return x


class Highway(nn.Module):
    """Highway网络层实现"""

    def __init__(self, input_size, num_layers=1, activation=F.gelu):
        super(Highway, self).__init__()
        self.input_size = input_size
        self.num_layers = num_layers
        self.activation = activation

        # 创建多个Highway层
        self.transform_gates = nn.ModuleList([
            nn.Linear(input_size, input_size) for _ in range(num_layers)
        ])

        self.carry_gates = nn.ModuleList([
            nn.Linear(input_size, input_size) for _ in range(num_layers)
        ])

        # 初始化权重和偏置
        for i in range(num_layers):
            # 对transform gate的偏置进行初始化，使其初始输出接近0
            nn.init.constant_(self.transform_gates[i].bias, -2.0)

    def forward(self, x):
        """Highway网络的前向传播"""
        for i in range(self.num_layers):
            # 计算transform gate
            transform = self.transform_gates[i](x)
            transform = torch.sigmoid(transform)

            # 计算carry gate (1 - transform)
            carry = 1.0 - transform

            # 计算非线性变换
            nonlinear = self.activation(self.carry_gates[i](x))

            # 合并两部分
            x = transform * nonlinear + carry * x

        return x


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.GELU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (batch, channels, seq_len)
        b, c, _ = x.size()
        y = self.pool(x).view(b, c)         # (batch, channels)
        y = self.fc(y).view(b, c, 1)        # (batch, channels, 1)
        return x * y.expand_as(x)          # 通道重标定


class GroupSE(nn.Module):
    def __init__(self, channels, groups=4, reduction=16):
        super(GroupSE, self).__init__()
        assert channels % groups == 0
        self.groups = groups
        self.group_ch = channels // groups
        self.se_blocks = nn.ModuleList([
            SEBlock(self.group_ch, reduction=reduction) for _ in range(groups)
        ])

    def forward(self, x):
        # x: (batch, channels, seq_len)
        splits = torch.split(x, self.group_ch, dim=1)
        outs = []
        for idx, part in enumerate(splits):
            outs.append(self.se_blocks[idx](part))
        return torch.cat(outs, dim=1)


class DWConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super(DWConv1D, self).__init__()
        padding = (kernel_size - 1)//2 * dilation
        self.dw = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size,
                            groups=in_channels, dilation=dilation, padding=padding, bias=False)
        self.pw = nn.Conv1d(in_channels, out_channels,
                            kernel_size=1, bias=False)
        self.bn_relu = nn.Sequential(
            nn.BatchNorm1d(out_channels),
            nn.GELU()
        )
        self.gs = GroupSE(in_channels)

    def forward(self, x):
        x = Rearrange('b c t -> b t c')(x)
        out = self.dw(x)
        out = self.pw(out)
        out = self.gs(out)
        out = self.bn_relu(out)
        out = F.max_pool1d(out, kernel_size=3, stride=2, padding=1)
        out = Rearrange('b t c -> b c t')(out)

        return out


class BrigeSynModel(nn.Module):
    def __init__(self):
        super().__init__()
        hidden_dim = 1024
        self.ctm = CTM(sample_ratio=32)
        self.cl_proj = DynamicAdaptiveProjection(1024, hidden_dim)
        self.umol_proj = DynamicAdaptiveProjection(512, hidden_dim)
        self.img_proj = DynamicAdaptiveProjection(768, hidden_dim)

        num_fusion_tkns = 30
        self.reparam = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, (num_fusion_tkns//5)*hidden_dim))
        self.num_fusion_tkns = num_fusion_tkns

        self.layers = nn.ModuleList([])
        depth = 3

        for ind in range(depth):
            self.layers.append(nn.ModuleList([
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=4,  head_dim=32, n_latents=64),
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=4,  head_dim=32, n_latents=64),
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=4,  head_dim=32, n_latents=64),
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=4,  head_dim=32, n_latents=64),
            ]))

        self.final_fnet = nn.Sequential(
            nn.BatchNorm1d(hidden_dim*6),
            nn.Linear(hidden_dim*6, 1024),
            nn.GELU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 1024),
            nn.GELU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 1024),
            nn.GELU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 1024),
            nn.GELU(),
            # nn.BatchNorm1d(1024),
            nn.Linear(1024, 1)
        )

    def forward(self, drug1_emb_img, drug2_emb_img, drug1_emb_mol, drug2_emb_mol,  cell_gene):
        cell_gene = Rearrange("b d n ->b n d")(cell_gene)

        # cell_gene = cell_gene.unsqueeze(2)

        token_dict = {'x': cell_gene,
                      'token_num': cell_gene.size(1),
                      'idx_token': torch.arange(cell_gene.size(1))[None, :].repeat(cell_gene.size(0), 1),
                      'agg_weight': cell_gene.new_ones(cell_gene.size(0), cell_gene.size(1), 1), 'mask': None}

        token_dict, _ = self.ctm(token_dict)
        cell_gene = token_dict['x']
        cell_gene = self.cl_proj(cell_gene.contiguous())

        drug1_emb_umol = self.umol_proj(drug1_emb_mol)
        drug2_emb_umol = self.umol_proj(drug2_emb_mol)

        drug1_emb_img = self.img_proj(drug1_emb_img)
        drug2_emb_img = self.img_proj(drug2_emb_img)

        reduction_ops = 'max'

        global_d1_umol = Reduce("b n d ->b d", reduction=reduction_ops)(drug1_emb_umol) + \
            Reduce("b n d ->b d", reduction='mean')(drug1_emb_umol)
        global_d2_umol = Reduce("b n d ->b d", reduction=reduction_ops)(drug2_emb_umol) + \
            Reduce("b n d ->b d", reduction='mean')(drug2_emb_umol)
        global_c = Reduce("b n d ->b d", reduction=reduction_ops)(cell_gene) + \
            Reduce("b n d ->b d", reduction='mean')(cell_gene)
        global_d1_img = Reduce("b n d ->b d", reduction=reduction_ops)(drug1_emb_img) + \
            Reduce("b n d ->b d", reduction='mean')(drug1_emb_img)
        global_d2_img = Reduce("b n d ->b d", reduction=reduction_ops)(drug2_emb_img) + \
            Reduce("b n d ->b d", reduction='mean')(drug2_emb_img)

        x_fusion = torch.stack(
            (global_d1_umol, global_d2_umol, global_d1_img, global_d2_img, global_c), 1)
        x_fusion = self.reparam(x_fusion)

        x_fusion = x_fusion.reshape(x_fusion.size(
            0), self.num_fusion_tkns, drug1_emb_umol.size(2))

        for i, (df_layer_umol, df_layer_img, cf_layer, lf_layer) in enumerate(self.layers):
            drug1_emb_umol = df_layer_umol(drug1_emb_umol, x_fusion)
            drug2_emb_umol = df_layer_umol(drug2_emb_umol, x_fusion)
            drug1_emb_img = df_layer_img(drug1_emb_img, x_fusion)
            drug2_emb_img = df_layer_img(drug2_emb_img, x_fusion)
            cell_gene = cf_layer(cell_gene, x_fusion)
            full_features = torch.cat(
                [drug1_emb_umol, drug2_emb_umol, drug1_emb_img, drug2_emb_img, cell_gene], dim=1)
            x_fusion = lf_layer(x_fusion, full_features)

        global_x = Reduce("b n d ->b d", reduction=reduction_ops)(x_fusion) + \
            Reduce("b n d ->b d", reduction=reduction_ops)(x_fusion)
        global_d1_umol = Reduce("b n d ->b d", reduction=reduction_ops)(drug1_emb_umol) + \
            Reduce("b n d ->b d", reduction=reduction_ops)(drug1_emb_umol)
        global_d2_umol = Reduce("b n d ->b d", reduction=reduction_ops)(drug2_emb_umol) + \
            Reduce("b n d ->b d", reduction=reduction_ops)(drug2_emb_umol)
        global_c = Reduce("b n d ->b d", reduction=reduction_ops)(cell_gene) + \
            Reduce("b n d ->b d", reduction=reduction_ops)(cell_gene)
        global_d1_img = Reduce("b n d ->b d", reduction=reduction_ops)(drug1_emb_img) + \
            Reduce("b n d ->b d", reduction=reduction_ops)(drug1_emb_img)
        global_d2_img = Reduce("b n d ->b d", reduction=reduction_ops)(drug2_emb_img) + \
            Reduce("b n d ->b d", reduction=reduction_ops)(drug2_emb_img)

        global_f = torch.cat((global_c, global_d1_umol, global_d2_umol,
                             global_d1_img, global_d2_img, global_x), 1)

        pred = self.final_fnet(global_f)

        return pred


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float(
        ) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1)]
        return x


class VAEDecoderTransformer(nn.Module):
    def __init__(self,
                 latent_dim: int,
                 vocab_size: int,
                 d_model: int = 512,
                 nhead: int = 8,
                 num_layers: int = 6,
                 dim_feedforward: int = 2048,
                 dropout: float = 0.1,
                 max_seq_len: int = 128,
                 pad_token_id: int = 0):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.pad_token_id = pad_token_id

        # project latent z -> decoder memory
        self.latent_to_mem = nn.Linear(latent_dim, d_model)
        # embeddings + positional encoding
        self.token_emb = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_seq_len)

        # transformer decoder stack with batch_first
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model,
                                                   nhead=nhead,
                                                   dim_feedforward=dim_feedforward,
                                                   dropout=dropout,
                                                   batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer,
                                                         num_layers=num_layers)
        # output projection
        self.output_proj = nn.Linear(d_model, vocab_size)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self,
                mu: torch.Tensor,
                logvar: torch.Tensor,
                tgt_seq: torch.LongTensor) -> torch.Tensor:
        # sample latent and build memory: (batch, 1, d_model)
        z = self.reparameterize(mu, logvar)
        memory = self.latent_to_mem(z).unsqueeze(1)

        # embedding + positional encoding: (batch, seq, d_model)
        tgt_emb = self.token_emb(tgt_seq) * (self.d_model ** 0.5)
        tgt_emb = self.pos_enc(tgt_emb)

        # masks
        tgt_len = tgt_seq.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt_len).to(tgt_seq.device)

        pad_mask = (tgt_seq == self.pad_token_id)

        # decode with batch_first
        dec = self.transformer_decoder(tgt=tgt_emb,
                                       memory=memory,
                                       tgt_mask=tgt_mask,
                                       tgt_key_padding_mask=pad_mask)
        logits = self.output_proj(dec)  # (batch, seq, vocab)
        return logits

    def compute_loss(self,
                     logits: torch.Tensor,
                     tgt_seq: torch.LongTensor,
                     mu: torch.Tensor,
                     logvar: torch.Tensor):
        """
        Reconstruction + KL divergence loss
        logits: (batch, seq_len, vocab)
        tgt_seq: (batch, seq_len)
        mu, logvar: (batch, latent_dim)
        """
        # shift targets for loss (predict next token)
        pred_logits = logits[:, :-1, :]
        tgt_labels = tgt_seq[:, 1:]

        # reconstruction loss
        recon_loss = F.cross_entropy(pred_logits.reshape(-1, pred_logits.size(-1)),
                                     tgt_labels.reshape(-1),
                                     ignore_index=self.pad_token_id)
        # KL divergence
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) -
                               logvar.exp(), dim=1).mean()
        return recon_loss + kld, recon_loss, kld

    @torch.no_grad()
    def generate(self,
                 mu: torch.Tensor,
                 logvar: torch.Tensor,
                 sos_token_id: int,
                 eos_token_id: int,
                 max_len: int = 128) -> torch.LongTensor:
        """
        Autoregressive generation from latent z
        Returns: generated sequences (batch, seq_len)
        """
        z = self.reparameterize(mu, logvar)
        memory = self.latent_to_mem(z).unsqueeze(1)
        batch_size = mu.size(0)

        seq = torch.full((batch_size, 1), sos_token_id,
                         dtype=torch.long, device=mu.device)
        for _ in range(max_len - 1):
            tgt_emb = self.pos_enc(self.token_emb(seq) * (self.d_model ** 0.5))
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                seq.size(1), device=seq.device)

            dec = self.transformer_decoder(tgt=tgt_emb,
                                           memory=memory,
                                           tgt_mask=tgt_mask)
            logits = self.output_proj(dec)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, next_token], dim=1)
            if (next_token.squeeze() == eos_token_id).all():
                break
        return seq


class GlobalAttentionPooling1D(nn.Module):
    """全局注意力池化模块，处理B×L×D格式的序列输入"""

    def __init__(self, input_dim, reduction_ratio=16, activation=nn.ReLU):
        """
        初始化全局注意力池化模块

        参数:
            input_dim: 输入特征的维度(D)
            reduction_ratio: 注意力机制中隐藏层的降维比例
            activation: 使用的激活函数类型
        """
        super(GlobalAttentionPooling1D, self).__init__()

        # 注意力机制的网络层
        self.attention = nn.Sequential(
            # 全局平均池化，计算每个特征维度的平均值
            nn.AdaptiveAvgPool1d(1),
            # 第一个全连接层，降维
            nn.Conv1d(input_dim, input_dim // reduction_ratio,
                      kernel_size=1, bias=False),
            activation(inplace=True),
            # 第二个全连接层，升维回原始维度
            nn.Conv1d(input_dim // reduction_ratio,
                      input_dim, kernel_size=1, bias=False),
            nn.Sigmoid()  # 输出注意力权重(0-1之间)
        )

    def forward(self, x):
        """
        前向传播过程

        参数:
            x: 输入序列特征，形状为[batch_size, sequence_length, feature_dim]

        返回:
            经过注意力加权后的特征向量，形状为[batch_size, feature_dim]
        """
        # 调整输入形状为[batch_size, feature_dim, sequence_length]
        x_permuted = x.permute(0, 2, 1)

        # 获取注意力权重
        attn_weights = self.attention(x_permuted)

        # 应用注意力权重
        weighted_features = x_permuted * attn_weights

        # 全局求和池化，将每个特征维度的所有元素相加
        pooled = torch.sum(weighted_features, dim=2)

        return pooled


class SwiGLU(nn.Module):
    def __init__(self, dim):
        super(SwiGLU, self).__init__()
        self.proj = nn.Linear(dim, dim * 2)

    def forward(self, x):
        x_proj, gate = self.proj(x).chunk(2, dim=-1)
        return x_proj * torch.nn.functional.silu(gate)


class ChannelMixing(nn.Module):
    def __init__(self, dim):
        super(ChannelMixing, self).__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            # TeLU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        return x + self.fc(self.norm(x))


class ExpressiveResBlock(nn.Module):
    def __init__(self, dim, layerscale_init=1e-2, drop_path_rate=0.1):
        super(ExpressiveResBlock, self).__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.mix = ChannelMixing(dim)

        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = SwiGLU(dim)
        self.fc2 = nn.Linear(dim, dim)

        self.scale = nn.Parameter(torch.ones(dim) * layerscale_init)
        self.drop_path = DropPath(
            drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x):
        x = x + self.mix(x)

        residual = x
        x = self.norm2(x)
        x = self.fc1(x)
        x = self.fc2(x)

        x = residual + self.drop_path(self.scale * x)
        return x


class FCResNet_Expressive(nn.Module):
    def __init__(self, hidden_dim, num_blocks=4, drop_path_rate=0.1):
        super(FCResNet_Expressive, self).__init__()

        self.initial = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1024)
        )

        self.blocks = nn.Sequential(*[
            ExpressiveResBlock(1024, drop_path_rate=drop_path_rate) for _ in range(num_blocks)
        ])

    def forward(self, x):
        x = self.initial(x)
        x = self.blocks(x)
        # x = self.out(x)
        return x


class DropPath(nn.Module):
    """DropPath as used in ViT, DeiT, etc."""

    def __init__(self, drop_prob=0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + \
            torch.rand(shape, dtype=x.dtype, device=x.device)
        binary_mask = torch.floor(random_tensor)
        return x / keep_prob * binary_mask


class LQDDSModel(nn.Module):
    def __init__(self):
        super().__init__()
        hidden_dim = 1024
        self.ctm = CTM(sample_ratio=32)
        self.cl_proj = DynamicAdaptiveProjection(1024, hidden_dim)
        self.mol_proj = DynamicAdaptiveProjection(512, hidden_dim)

        self.att_pool_drug = GlobalAttentionPooling1D(hidden_dim)
        self.att_pool_cl = GlobalAttentionPooling1D(hidden_dim)

        self.layers = nn.ModuleList([])
        depth = 3

        for ind in range(depth):
            self.layers.append(nn.ModuleList([
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=32,  head_dim=32, n_latents=64),
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=32,  head_dim=32, n_latents=64),
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=32,  head_dim=32, n_latents=64),

            ]))

        self.final_fnet = FCResNet_Expressive(hidden_dim)
        self.final_fnet2 = FCResNet_Expressive(hidden_dim*3)
        self.final_pred = nn.Sequential(
            nn.Linear(1024, 1)
        )

    def forward(self,  drug1_emb_mol, drug2_emb_mol,  cell_gene, drug_SMILES1, drug_SMILES2,):
        cell_gene = Rearrange("b d n ->b n d")(cell_gene)

        # cell_gene = cell_gene.unsqueeze(2)

        token_dict = {'x': cell_gene,
                      'token_num': cell_gene.size(1),
                      'idx_token': torch.arange(cell_gene.size(1))[None, :].repeat(cell_gene.size(0), 1),
                      'agg_weight': cell_gene.new_ones(cell_gene.size(0), cell_gene.size(1), 1), 'mask': None}

        token_dict, _ = self.ctm(token_dict)
        cell_gene = token_dict['x']
        cell_gene = self.cl_proj(cell_gene.contiguous())

        drug1_emb = self.mol_proj(drug1_emb_mol)
        drug2_emb = self.mol_proj(drug2_emb_mol)

        reduction_ops = 'max'

        # 最大池化 + 平均池化 + 最小池化
        # global_d1 = Reduce("b n d ->b d", reduction=reduction_ops)(drug1_emb) + \
        #             Reduce("b n d ->b d", reduction='mean')(drug1_emb) + \
        #             -Reduce("b n d ->b d", reduction='max')(-drug1_emb)  # 最小池化通过取反技巧实现

        global_d1_max = Reduce("b n d ->b d", reduction='max')(drug1_emb)
        global_d1_min = self.att_pool_drug(drug1_emb)
        global_d1_mean = Reduce("b n d ->b d", reduction='mean')(drug1_emb)

        global_d2_max = Reduce("b n d ->b d", reduction='max')(drug2_emb)
        global_d2_min = self.att_pool_drug(drug2_emb)
        global_d2_mean = Reduce("b n d ->b d", reduction='mean')(drug2_emb)

        global_c_max = Reduce("b n d ->b d", reduction='max')(cell_gene)
        global_c_min = self.att_pool_cl(cell_gene)
        global_c_mean = Reduce("b n d ->b d", reduction='mean')(cell_gene)

        x_fusion = torch.stack((global_d1_max, global_d1_min, global_d1_mean, global_d2_max,
                               global_d2_min, global_d2_mean, global_c_max, global_c_min, global_c_mean), 1)

        for i, (df_layer, cf_layer, lf_layer) in enumerate(self.layers):
            drug1_emb = df_layer(drug1_emb, x_fusion)
            drug2_emb = df_layer(drug2_emb, x_fusion)
            cell_gene = cf_layer(cell_gene, x_fusion)
            full_features = torch.cat([drug1_emb, drug2_emb, cell_gene], dim=1)
            x_fusion = lf_layer(x_fusion, full_features)

        # +   Reduce("b n d ->b d", reduction='mean')(x_fusion) +    Reduce("b n d ->b d", reduction='min')(x_fusion)
        global_x = Reduce("b n d ->b d", reduction=reduction_ops)(x_fusion) + Reduce(
            "b n d ->b d", reduction='mean')(x_fusion)  # + self.att_pool_g(x_fusion)
        # +  Reduce("b n d ->b d", reduction='mean')(drug1_emb) +   Reduce("b n d ->b d", reduction='min')(drug1_emb)
        global_d1 = Reduce("b n d ->b d", reduction=reduction_ops)(drug1_emb) + Reduce(
            "b n d ->b d", reduction='mean')(drug1_emb)  # + self.att_pool_drug_g(drug1_emb)
        # +  Reduce("b n d ->b d", reduction='mean')(drug2_emb) +   Reduce("b n d ->b d", reduction='min')(drug2_emb)
        global_d2 = Reduce("b n d ->b d", reduction=reduction_ops)(drug2_emb) + Reduce(
            "b n d ->b d", reduction='mean')(drug2_emb)  # + self.att_pool_drug_g(drug2_emb)
        # + Reduce("b n d ->b d", reduction='mean')(cell_gene)+   Reduce("b n d ->b d", reduction='min')(cell_gene)
        global_c = Reduce("b n d ->b d", reduction=reduction_ops)(cell_gene) + Reduce(
            "b n d ->b d", reduction='mean')(cell_gene)  # + self.att_pool_cl_g(cell_gene)

        global_f = torch.cat((global_c, global_d1, global_d2), 1)

        fusion_features2 = self.final_fnet2(global_f)
        fusion_features1 = self.final_fnet(global_x)

        pred = self.final_pred(fusion_features1 + fusion_features2)

        return pred


class AblationLQDDSModel4(nn.Module):
    def __init__(self):
        super().__init__()
        hidden_dim = 1024
        self.ctm = CTM(sample_ratio=32)
        self.token_emb = nn.Embedding(64, 512, padding_idx=0)
        self.cl_proj = DynamicAdaptiveProjection(1, hidden_dim)
        self.mol_proj = DynamicAdaptiveProjection(512, hidden_dim)

        self.att_pool_drug = GlobalAttentionPooling1D(hidden_dim)
        self.att_pool_cl = GlobalAttentionPooling1D(hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=32, batch_first=True, norm_first=True, activation='gelu')
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=3)
        self.final_fnet = FCResNet_Expressive(hidden_dim)
        self.final_pred = nn.Sequential(
            nn.Linear(1024, 1)
        )

    def forward(self,  drug1_emb_mol, drug2_emb_mol,  cell_gene, drug_SMILES1, drug_SMILES2,):
        # cell_gene = Rearrange("b d n ->b n d")(cell_gene)

        cell_gene = cell_gene.unsqueeze(2)

        token_dict = {'x': cell_gene,
                      'token_num': cell_gene.size(1),
                      'idx_token': torch.arange(cell_gene.size(1))[None, :].repeat(cell_gene.size(0), 1),
                      'agg_weight': cell_gene.new_ones(cell_gene.size(0), cell_gene.size(1), 1), 'mask': None}

        token_dict, _ = self.ctm(token_dict)
        cell_gene = token_dict['x']
        cell_gene = self.cl_proj(cell_gene.contiguous())

        drug1_emb_mol = self.token_emb(drug_SMILES1)
        drug2_emb_mol = self.token_emb(drug_SMILES2)
        drug1_emb = self.mol_proj(drug1_emb_mol)
        drug2_emb = self.mol_proj(drug2_emb_mol)

        reduction_ops = 'max'

        full_features = torch.cat([drug1_emb, drug2_emb, cell_gene], dim=1)
        full_features = self.transformer_encoder(full_features)

        global_x = Reduce("b n d ->b d", reduction='max')(full_features) + \
            Reduce("b n d ->b d", reduction='mean')(full_features)

        fusion_features1 = self.final_fnet(global_x)

        pred = self.final_pred(fusion_features1)

        return pred


class AblationLQDDSModel3(nn.Module):
    def __init__(self):
        super().__init__()
        hidden_dim = 1024
        self.ctm = CTM(sample_ratio=32)
        self.token_emb = nn.Embedding(64, 512, padding_idx=0)
        self.cl_proj = DynamicAdaptiveProjection(1, hidden_dim)
        self.mol_proj = DynamicAdaptiveProjection(512, hidden_dim)

        self.att_pool_drug = GlobalAttentionPooling1D(hidden_dim)
        self.att_pool_cl = GlobalAttentionPooling1D(hidden_dim)

        self.layers = nn.ModuleList([])
        depth = 3

        for ind in range(depth):
            self.layers.append(nn.ModuleList([
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=32,  head_dim=32, n_latents=64),
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=32,  head_dim=32, n_latents=64),
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=32,  head_dim=32, n_latents=64),

            ]))

        self.final_fnet = FCResNet_Expressive(hidden_dim)
        self.final_fnet2 = FCResNet_Expressive(hidden_dim*3)
        self.final_pred = nn.Sequential(
            nn.Linear(1024, 1)
        )

    def forward(self,  drug1_emb_mol, drug2_emb_mol,  cell_gene, drug_SMILES1, drug_SMILES2,):
        # cell_gene = Rearrange("b d n ->b n d")(cell_gene)

        cell_gene = cell_gene.unsqueeze(2)

        token_dict = {'x': cell_gene,
                      'token_num': cell_gene.size(1),
                      'idx_token': torch.arange(cell_gene.size(1))[None, :].repeat(cell_gene.size(0), 1),
                      'agg_weight': cell_gene.new_ones(cell_gene.size(0), cell_gene.size(1), 1), 'mask': None}

        token_dict, _ = self.ctm(token_dict)
        cell_gene = token_dict['x']
        cell_gene = self.cl_proj(cell_gene.contiguous())

        drug1_emb_mol = self.token_emb(drug_SMILES1)
        drug2_emb_mol = self.token_emb(drug_SMILES2)
        drug1_emb = self.mol_proj(drug1_emb_mol)
        drug2_emb = self.mol_proj(drug2_emb_mol)

        reduction_ops = 'max'

        # 最大池化 + 平均池化 + 最小池化
        # global_d1 = Reduce("b n d ->b d", reduction=reduction_ops)(drug1_emb) + \
        #             Reduce("b n d ->b d", reduction='mean')(drug1_emb) + \
        #             -Reduce("b n d ->b d", reduction='max')(-drug1_emb)  # 最小池化通过取反技巧实现

        global_d1_max = Reduce("b n d ->b d", reduction='max')(drug1_emb)
        global_d1_min = self.att_pool_drug(drug1_emb)
        global_d1_mean = Reduce("b n d ->b d", reduction='mean')(drug1_emb)

        global_d2_max = Reduce("b n d ->b d", reduction='max')(drug2_emb)
        global_d2_min = self.att_pool_drug(drug2_emb)
        global_d2_mean = Reduce("b n d ->b d", reduction='mean')(drug2_emb)

        global_c_max = Reduce("b n d ->b d", reduction='max')(cell_gene)
        global_c_min = self.att_pool_cl(cell_gene)
        global_c_mean = Reduce("b n d ->b d", reduction='mean')(cell_gene)

        x_fusion = torch.stack((global_d1_max, global_d1_min, global_d1_mean, global_d2_max,
                               global_d2_min, global_d2_mean, global_c_max, global_c_min, global_c_mean), 1)

        for i, (df_layer, cf_layer, lf_layer) in enumerate(self.layers):
            drug1_emb = df_layer(drug1_emb, x_fusion)
            drug2_emb = df_layer(drug2_emb, x_fusion)
            cell_gene = cf_layer(cell_gene, x_fusion)
            full_features = torch.cat([drug1_emb, drug2_emb, cell_gene], dim=1)
            x_fusion = lf_layer(x_fusion, full_features)

        # +   Reduce("b n d ->b d", reduction='mean')(x_fusion) +    Reduce("b n d ->b d", reduction='min')(x_fusion)
        global_x = Reduce("b n d ->b d", reduction=reduction_ops)(x_fusion) + Reduce(
            "b n d ->b d", reduction='mean')(x_fusion)  # + self.att_pool_g(x_fusion)
        # +  Reduce("b n d ->b d", reduction='mean')(drug1_emb) +   Reduce("b n d ->b d", reduction='min')(drug1_emb)
        global_d1 = Reduce("b n d ->b d", reduction=reduction_ops)(drug1_emb) + Reduce(
            "b n d ->b d", reduction='mean')(drug1_emb)  # + self.att_pool_drug_g(drug1_emb)
        # +  Reduce("b n d ->b d", reduction='mean')(drug2_emb) +   Reduce("b n d ->b d", reduction='min')(drug2_emb)
        global_d2 = Reduce("b n d ->b d", reduction=reduction_ops)(drug2_emb) + Reduce(
            "b n d ->b d", reduction='mean')(drug2_emb)  # + self.att_pool_drug_g(drug2_emb)
        # + Reduce("b n d ->b d", reduction='mean')(cell_gene)+   Reduce("b n d ->b d", reduction='min')(cell_gene)
        global_c = Reduce("b n d ->b d", reduction=reduction_ops)(cell_gene) + Reduce(
            "b n d ->b d", reduction='mean')(cell_gene)  # + self.att_pool_cl_g(cell_gene)

        global_f = torch.cat((global_c, global_d1, global_d2), 1)

        fusion_features2 = self.final_fnet2(global_f)
        fusion_features1 = self.final_fnet(global_x)

        pred = self.final_pred(fusion_features1 + fusion_features2)

        return pred


class AblationLQDDSModel2(nn.Module):
    def __init__(self):
        super().__init__()
        hidden_dim = 1024
        self.ctm = CTM(sample_ratio=32)
        self.cl_proj = DynamicAdaptiveProjection(1, hidden_dim)
        self.mol_proj = DynamicAdaptiveProjection(512, hidden_dim)

        self.att_pool_drug = GlobalAttentionPooling1D(hidden_dim)
        self.att_pool_cl = GlobalAttentionPooling1D(hidden_dim)

        self.layers = nn.ModuleList([])
        depth = 3

        for ind in range(depth):
            self.layers.append(nn.ModuleList([
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=32,  head_dim=32, n_latents=64),
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=32,  head_dim=32, n_latents=64),
                IdeficsPerceiverResampler(
                    embed_dim=hidden_dim, depth=1, n_heads=32,  head_dim=32, n_latents=64),

            ]))

        self.final_fnet = FCResNet_Expressive(hidden_dim)
        self.final_fnet2 = FCResNet_Expressive(hidden_dim*3)
        self.final_pred = nn.Sequential(
            nn.Linear(1024, 1)
        )

    def forward(self,  drug1_emb_mol, drug2_emb_mol,  cell_gene, drug_SMILES1, drug_SMILES2,):
        # cell_gene = Rearrange("b d n ->b n d")(cell_gene)

        cell_gene = cell_gene.unsqueeze(2)

        token_dict = {'x': cell_gene,
                      'token_num': cell_gene.size(1),
                      'idx_token': torch.arange(cell_gene.size(1))[None, :].repeat(cell_gene.size(0), 1),
                      'agg_weight': cell_gene.new_ones(cell_gene.size(0), cell_gene.size(1), 1), 'mask': None}

        token_dict, _ = self.ctm(token_dict)
        cell_gene = token_dict['x']
        cell_gene = self.cl_proj(cell_gene.contiguous())

        drug1_emb = self.mol_proj(drug1_emb_mol)
        drug2_emb = self.mol_proj(drug2_emb_mol)

        reduction_ops = 'max'

        # 最大池化 + 平均池化 + 最小池化
        # global_d1 = Reduce("b n d ->b d", reduction=reduction_ops)(drug1_emb) + \
        #             Reduce("b n d ->b d", reduction='mean')(drug1_emb) + \
        #             -Reduce("b n d ->b d", reduction='max')(-drug1_emb)  # 最小池化通过取反技巧实现

        global_d1_max = Reduce("b n d ->b d", reduction='max')(drug1_emb)
        global_d1_min = self.att_pool_drug(drug1_emb)
        global_d1_mean = Reduce("b n d ->b d", reduction='mean')(drug1_emb)

        global_d2_max = Reduce("b n d ->b d", reduction='max')(drug2_emb)
        global_d2_min = self.att_pool_drug(drug2_emb)
        global_d2_mean = Reduce("b n d ->b d", reduction='mean')(drug2_emb)

        global_c_max = Reduce("b n d ->b d", reduction='max')(cell_gene)
        global_c_min = self.att_pool_cl(cell_gene)
        global_c_mean = Reduce("b n d ->b d", reduction='mean')(cell_gene)

        x_fusion = torch.stack((global_d1_max, global_d1_min, global_d1_mean, global_d2_max,
                               global_d2_min, global_d2_mean, global_c_max, global_c_min, global_c_mean), 1)

        for i, (df_layer, cf_layer, lf_layer) in enumerate(self.layers):
            drug1_emb = df_layer(drug1_emb, x_fusion)
            drug2_emb = df_layer(drug2_emb, x_fusion)
            cell_gene = cf_layer(cell_gene, x_fusion)
            full_features = torch.cat([drug1_emb, drug2_emb, cell_gene], dim=1)
            x_fusion = lf_layer(x_fusion, full_features)

        # +   Reduce("b n d ->b d", reduction='mean')(x_fusion) +    Reduce("b n d ->b d", reduction='min')(x_fusion)
        global_x = Reduce("b n d ->b d", reduction=reduction_ops)(x_fusion) + Reduce(
            "b n d ->b d", reduction='mean')(x_fusion)  # + self.att_pool_g(x_fusion)
        # +  Reduce("b n d ->b d", reduction='mean')(drug1_emb) +   Reduce("b n d ->b d", reduction='min')(drug1_emb)
        global_d1 = Reduce("b n d ->b d", reduction=reduction_ops)(drug1_emb) + Reduce(
            "b n d ->b d", reduction='mean')(drug1_emb)  # + self.att_pool_drug_g(drug1_emb)
        # +  Reduce("b n d ->b d", reduction='mean')(drug2_emb) +   Reduce("b n d ->b d", reduction='min')(drug2_emb)
        global_d2 = Reduce("b n d ->b d", reduction=reduction_ops)(drug2_emb) + Reduce(
            "b n d ->b d", reduction='mean')(drug2_emb)  # + self.att_pool_drug_g(drug2_emb)
        # + Reduce("b n d ->b d", reduction='mean')(cell_gene)+   Reduce("b n d ->b d", reduction='min')(cell_gene)
        global_c = Reduce("b n d ->b d", reduction=reduction_ops)(cell_gene) + Reduce(
            "b n d ->b d", reduction='mean')(cell_gene)  # + self.att_pool_cl_g(cell_gene)

        global_f = torch.cat((global_c, global_d1, global_d2), 1)

        fusion_features2 = self.final_fnet2(global_f)
        fusion_features1 = self.final_fnet(global_x)

        pred = self.final_pred(fusion_features1 + fusion_features2)

        return pred


class AblationLQDDSModel1(nn.Module):
    def __init__(self):
        super().__init__()
        hidden_dim = 1024
        self.ctm = CTM(sample_ratio=32)
        self.cl_proj = DynamicAdaptiveProjection(1024, hidden_dim)
        self.mol_proj = DynamicAdaptiveProjection(512, hidden_dim)

        self.att_pool_drug = GlobalAttentionPooling1D(hidden_dim)
        self.att_pool_cl = GlobalAttentionPooling1D(hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=32, batch_first=True, norm_first=True, activation='gelu')
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=3)
        self.final_fnet = FCResNet_Expressive(hidden_dim)
        self.final_pred = nn.Sequential(
            nn.Linear(1024, 1)
        )

    def forward(self,  drug1_emb_mol, drug2_emb_mol,  cell_gene, drug_SMILES1, drug_SMILES2,):
        cell_gene = Rearrange("b d n ->b n d")(cell_gene)

        token_dict = {'x': cell_gene,
                      'token_num': cell_gene.size(1),
                      'idx_token': torch.arange(cell_gene.size(1))[None, :].repeat(cell_gene.size(0), 1),
                      'agg_weight': cell_gene.new_ones(cell_gene.size(0), cell_gene.size(1), 1), 'mask': None}

        token_dict, _ = self.ctm(token_dict)
        cell_gene = token_dict['x']
        cell_gene = self.cl_proj(cell_gene.contiguous())

        drug1_emb = self.mol_proj(drug1_emb_mol)
        drug2_emb = self.mol_proj(drug2_emb_mol)

        full_features = torch.cat([drug1_emb, drug2_emb, cell_gene], dim=1)
        full_features = self.transformer_encoder(full_features)

        global_x = Reduce("b n d ->b d", reduction='max')(full_features) + \
            Reduce("b n d ->b d", reduction='mean')(full_features)

        fusion_features1 = self.final_fnet(global_x)

        pred = self.final_pred(fusion_features1)

        return pred

# class LQDDSModel(nn.Module):
#     def __init__(self):
#         super().__init__()

#         hidden_dim = 384


#         self.ctm = CTM(sample_ratio=32)

#         self.cl_proj = nn.Sequential(
#             nn.Linear(1024, hidden_dim),
#             nn.GELU(),
#             nn.LayerNorm(hidden_dim),
#             MLPMoE(4, 2, hidden_dim, hidden_dim)
#         )

#         self.mol_proj2 =  nn.Sequential(
#             nn.Linear(512, hidden_dim),
#             nn.GELU(),
#             nn.LayerNorm(hidden_dim),
#             MLPMoE(4, 2, hidden_dim, hidden_dim)
#         )
#         self.mol_proj =  nn.Sequential(
#             nn.Linear(384, hidden_dim),
#             nn.GELU(),
#             nn.LayerNorm(hidden_dim),
#             MLPMoE(4, 2, hidden_dim, hidden_dim)
#         )

#         # self.reparam_net = DynamicLatentGenerator(hidden_dim)
#         num_fusion_tkns = 30
#         # self.fusion_tokens = nn.Parameter(torch.zeros(512,  num_fusion_tkns, hidden_dim))
#         # self.fusion_tokens = nn.Parameter(torch.randn(  num_fusion_tkns, hidden_dim), requires_grad=True)
#         # nn.init.normal_(self.fusion_tokens, std=0.5)
#         self.reparam=nn.Sequential(
#             nn.LayerNorm(hidden_dim),
#             nn.Linear(hidden_dim,hidden_dim),
#             nn.GELU(),
#             nn.Linear(hidden_dim, (num_fusion_tkns//5)*hidden_dim)
#         )
#         self.num_fusion_tkns = num_fusion_tkns

#         self.layers = nn.ModuleList([])
#         depth = 3
#         for ind in range(depth):
#             self.layers.append(nn.ModuleList([
#                 IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=32,  head_dim = 32, n_latents= 64 ),
#                 IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=32,  head_dim = 32, n_latents= 64 ),
#                 IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=32,  head_dim = 32, n_latents= 64 ),
#                 IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=32,  head_dim = 32, n_latents= 64 ),
#             ]))

#         self.final_pred =  nn.Sequential(
#             nn.BatchNorm1d(hidden_dim*6),
#             nn.Linear(hidden_dim*6,1024),
#             nn.GELU(),
#             nn.BatchNorm1d(1024),
#             nn.Dropout(0.2),
#             nn.Linear(1024,1024),
#             nn.GELU(),
#             nn.BatchNorm1d(1024),
#             nn.Dropout(0.2),
#             nn.Linear(1024,1024),
#             nn.GELU(),
#             nn.BatchNorm1d(1024),
#             nn.Dropout(0.2),
#             nn.Linear(1024,1024),
#             nn.GELU(),
#             nn.BatchNorm1d(1024),
#             nn.Linear(1024,1)
#         )
#         self.proj_net = ContrastiveEncode(hidden_dim*4)


#     def forward(self,  drug1_emb_mol, drug2_emb_mol, drug1_emb_bert, drug2_emb_bert,  cell_gene):


#         cell_gene = Rearrange("b d n ->b n d")(cell_gene)

#         # cell_gene = cell_gene.unsqueeze(2)
#         token_dict = {'x': cell_gene,
#                     'token_num': cell_gene.size(1),
#                      'idx_token': torch.arange(cell_gene.size(1))[None, :].repeat(cell_gene.size(0), 1),
#                     'agg_weight': cell_gene.new_ones(cell_gene.size(0), cell_gene.size(1),1), 'mask': None}

#         token_dict, _ = self.ctm(token_dict)
#         cell_gene = token_dict['x']
#         cell_gene = self.cl_proj (cell_gene.contiguous())

#         drug1_emb_mol  = self.mol_proj2( drug1_emb_mol )
#         drug2_emb_mol =  self.mol_proj2( drug2_emb_mol )

#         drug1_emb_bert  = self.mol_proj( drug1_emb_bert )
#         drug2_emb_bert =  self.mol_proj( drug2_emb_bert )


#         drug1_emb = drug1_emb_mol #+ drug1_emb_bert
#         drug2_emb = drug2_emb_mol #+ drug2_emb_bert


#         reduction_ops = 'max'


#         # B = cell_gene.size(0)
#         # x_fusion = self.fusion_tokens.expand(B, -1, -1)

#         global_d1 = Reduce("b n d ->b d", reduction=reduction_ops)( drug1_emb  )  + Reduce("b n d ->b d", reduction='mean')( drug1_emb  )
#         global_d2 = Reduce("b n d ->b d", reduction=reduction_ops)( drug2_emb  )  + Reduce("b n d ->b d", reduction='mean')( drug2_emb  )
#         global_c = Reduce("b n d ->b d", reduction=reduction_ops)( cell_gene  )  + Reduce("b n d ->b d", reduction='mean')( cell_gene  )
#         global_d1_bert = Reduce("b n d ->b d", reduction=reduction_ops)( drug1_emb_bert  )  + Reduce("b n d ->b d", reduction='mean')( drug1_emb_bert  )
#         global_d2_bert = Reduce("b n d ->b d", reduction=reduction_ops)( drug2_emb_bert  )  + Reduce("b n d ->b d", reduction='mean')( drug2_emb_bert  )

#         x_fusion = torch.stack( (global_d1, global_d2, global_c, global_d1_bert, global_d2_bert), 1 )
#         # x_fusion = full_features # torch.cat( (x_fusion, full_features), 1 )
#         # x_fusion = self.reparam_net(x_fusion)

#         x_fusion = self.reparam(x_fusion)

#         x_fusion = x_fusion.reshape(x_fusion.size(0), self.num_fusion_tkns, drug1_emb.size(2))


#         for df_layer, df_layer_bert, cf_layer, lf_layer in self.layers:
#             full_features = torch.cat( (drug1_emb, drug2_emb, cell_gene), 1 )

#             drug1_emb = df_layer( drug1_emb, x_fusion  )
#             drug2_emb = df_layer( drug2_emb, x_fusion  )
#             drug1_emb_bert = df_layer_bert( drug1_emb_bert, x_fusion  )
#             drug2_emb_bert = df_layer_bert( drug2_emb_bert, x_fusion  )
#             cell_gene = cf_layer( cell_gene, x_fusion)
#             x_fusion = lf_layer(  x_fusion, full_features)


#         global_x = Reduce("b n d ->b d", reduction=reduction_ops)( x_fusion  )  + Reduce("b n d ->b d", reduction='mean')( x_fusion  )
#         global_d1 = Reduce("b n d ->b d", reduction=reduction_ops)( drug1_emb  )  + Reduce("b n d ->b d", reduction='mean')( drug1_emb  )
#         global_d2 = Reduce("b n d ->b d", reduction=reduction_ops)( drug2_emb  )  + Reduce("b n d ->b d", reduction='mean')( drug2_emb  )
#         global_c = Reduce("b n d ->b d", reduction=reduction_ops)( cell_gene  )  + Reduce("b n d ->b d", reduction='mean')( cell_gene  )
#         global_d1_bert = Reduce("b n d ->b d", reduction=reduction_ops)( drug1_emb_bert  )  + Reduce("b n d ->b d", reduction='mean')( drug1_emb_bert  )
#         global_d2_bert = Reduce("b n d ->b d", reduction=reduction_ops)( drug2_emb_bert  )  + Reduce("b n d ->b d", reduction='mean')( drug2_emb_bert  )

#         global_f =    torch.cat( ( global_c, global_d1, global_d2, global_d1_bert, global_d2_bert, global_x ) , 1)
#         pred = self.final_pred( global_f )

#         # fusion_feature_norm = F.normalize(self.proj_net(global_f), 1)

#         return  pred #, fusion_feature_norm


# # class IdeficsMLP(nn.Module):
# #     def __init__(
# #         self,
# #         hidden_size: int,
# #         intermediate_size: int
# #     ):
# #         super().__init__()
# #         self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
# #         self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
# #         self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
# #         self.act_fn = ACT2FN["silu"]

# #     def forward(self, x):
# #         return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


# class Phi3DecoderLayer(nn.Module):
#     def __init__(self, d_model, nhead):
#         super().__init__()


#         self.self_attn =   nn.MultiheadAttention(d_model, nhead, batch_first=True)
#         self.cross_attn =   nn.MultiheadAttention(d_model, nhead, batch_first=True)

#         self.mlp =  IdeficsMLP(d_model*4, d_model)
#         self.input_layernorm = nn.LayerNorm(d_model)

#         self.resid_attn_dropout = nn.Dropout(0.1)
#         self.resid_mlp_dropout = nn.Dropout(0.1)
#         self.post_attention_layernorm = nn.LayerNorm(d_model)

#     def forward(self,hidden_states, memeory_states):

#         residual = hidden_states
#         hidden_states = self.input_layernorm(hidden_states)
#         attn_outputs, self_attn_weights  = self.cross_attn( hidden_states, memeory_states, memeory_states)
#         hidden_states = residual + self.resid_attn_dropout(attn_outputs)

#         residual = hidden_states
#         hidden_states = self.post_attention_layernorm(hidden_states)
#         hidden_states = self.mlp(hidden_states)
#         hidden_states = residual + self.resid_mlp_dropout(hidden_states)
#         return hidden_states


# class CLDTrmDDSModel(nn.Module):
#     def __init__(self, device):
#         super().__init__()

#         hidden_dim = 256

#         self.pred_full =  nn.Sequential(
#             nn.BatchNorm1d(hidden_dim*4),
#             nn.Linear(hidden_dim*4,1024),
#             nn.GELU(),
#             nn.BatchNorm1d(1024),
#             nn.Linear(1024,1024),
#             nn.GELU(),
#             nn.BatchNorm1d(1024),
#             nn.Linear(1024,1024),
#             nn.GELU(),
#             nn.BatchNorm1d(1024),
#             nn.Linear(1024,1024),
#             nn.GELU(),
#             nn.BatchNorm1d(1024),
#             nn.Linear(1024,1)
#         )


#         self.ctm1 = CTM(sample_ratio=16)

#         self.drug_proj_bert =  nn.Linear(384, hidden_dim)
#         self.drug_proj_mol =  nn.Linear(512, hidden_dim)
#         self.cl_proj =   nn.Linear(1024, hidden_dim)
#         encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=8, batch_first=True, norm_first=True, activation='gelu')
#         # self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)

#         num_fusion_tkns = 16
#         # self.fusion_tokens = nn.Parameter(torch.zeros(512,  num_fusion_tkns, hidden_dim))
#         self.fusion_tokens = nn.Parameter(torch.randn(num_fusion_tkns, hidden_dim), requires_grad=True)
#         self.layers = nn.ModuleList([])
#         depth = 3

#         for ind in range(depth):
#             self.layers.append(nn.ModuleList([
#                 Phi3DecoderLayer(hidden_dim, hidden_dim//32), # drug->fusion
#                 Phi3DecoderLayer(hidden_dim, hidden_dim//32), # cell->fusion
#                 nn.TransformerEncoder(encoder_layer, num_layers=1),
#                 Phi3DecoderLayer(hidden_dim, hidden_dim//32), # drug cell -> fusion
#             ]))

#         self.final_fusion = Phi3DecoderLayer(hidden_dim, hidden_dim//32)

#         encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=8, batch_first=True, norm_first=True, activation='gelu')
#         self.trans_net = nn.TransformerEncoder(encoder_layer, num_layers=1)

#         self.trans_net_drug = Phi3DecoderLayer(hidden_dim, hidden_dim//32)


#     def forward(self,  drug1_emb_mol, drug2_emb_mol, drug1_emb_bert, drug2_emb_bert,  cell_gene):
#         cell_gene = Rearrange("b d n ->b n d")(cell_gene)
#         cell_gene = self.cl_proj (cell_gene)

#         # cell_gene = cell_gene.unsqueeze(2)
#         token_dict = {'x': cell_gene,
#                     'token_num': cell_gene.size(1),
#                      'idx_token': torch.arange(cell_gene.size(1))[None, :].repeat(cell_gene.size(0), 1),
#                     'agg_weight': cell_gene.new_ones(cell_gene.size(0), cell_gene.size(1),1), 'mask': None}

#         token_dict1, _ = self.ctm1(token_dict)
#         cell_gene = token_dict1['x']

#         reduction_ops = 'max'

#         drug1_emb_mol = self.drug_proj_mol( drug1_emb_mol )
#         drug2_emb_mol = self.drug_proj_mol( drug2_emb_mol )

#         drug1_emb_bert = self.drug_proj_bert( drug1_emb_bert )
#         drug2_emb_bert = self.drug_proj_bert( drug2_emb_bert )

#         # global_d1_mol =  Reduce("b n d ->b d", reduction=reduction_ops)( drug1_emb_mol  )
#         # global_d2_mol =  Reduce("b n d ->b d", reduction=reduction_ops)( drug2_emb_mol  )

#         # global_d1_bert =  Reduce("b n d ->b d", reduction=reduction_ops)( drug1_emb_bert  )
#         # global_d2_bert =  Reduce("b n d ->b d", reduction=reduction_ops)( drug2_emb_bert  )


#         # drug1_emb_g = torch.stack( (global_d1_mol, global_d1_bert), 1 )
#         # drug2_emb_g = torch.stack( (global_d2_mol, global_d2_bert), 1 )


#         drug1_emb = torch.cat( (drug1_emb_mol, drug1_emb_bert), 1 )
#         drug2_emb = torch.cat( (drug2_emb_mol, drug2_emb_bert), 1 )


#         # drug1_emb = self.trans_net_drug(drug1_emb, drug1_emb_g)
#         # drug2_emb = self.trans_net_drug(drug2_emb, drug2_emb_g)

#         B = cell_gene.size(0)
#         x_fusion = self.fusion_tokens.expand(B, -1, -1)
#         # x_fusion = self.fusion_tokens[0:B,:,:]

#         for df_layer, cf_layer, l_self_layer, lf_layer in self.layers:
#             # global_d1 =  Reduce("b n d ->b d", reduction=reduction_ops)( drug1_emb  )
#             # global_d2 =  Reduce("b n d ->b d", reduction=reduction_ops)( drug2_emb  )
#             # global_c = Reduce("b n d ->b d", reduction=reduction_ops)( cell_gene  )
#             # full_features = torch.stack( (global_d1, global_d2, global_c), 1 )
#             full_features = torch.cat( (cell_gene, drug1_emb, drug2_emb), 1 )
#             drug1_emb = df_layer( drug1_emb,  x_fusion)
#             drug2_emb = df_layer( drug2_emb,  x_fusion)
#             cell_gene = cf_layer( cell_gene,  x_fusion)
#             # x_fusion = l_self_layer(x_fusion)
#             x_fusion = lf_layer( x_fusion,  full_features)


#         # full_features = torch.cat( (drug1_emb_mol, drug2_emb_mol, cell_gene), 1 )
#         # x_fusion = self.final_fusion( x_fusion, full_features )

#         # full_features = self.transformer_encoder(full_features)
#         global_x = Reduce("b n d ->b d", reduction=reduction_ops)( x_fusion  )
#         global_d1 =  Reduce("b n d ->b d", reduction=reduction_ops)( drug1_emb  )
#         global_d2 =  Reduce("b n d ->b d", reduction=reduction_ops)( drug2_emb )
#         global_c = Reduce("b n d ->b d", reduction=reduction_ops)( cell_gene  )
#         global_f =  torch.stack( ( global_x,  global_d1, global_d2,   global_c), 1 )
#         global_f = self.trans_net(global_f)
#         global_f = Rearrange('b n d -> b (n d)')(global_f)

#         pred  = self.pred_full( global_f  )
#         return  pred


# class CDilated(nn.Module):
#     def __init__(self, nIn, nOut, kSize, stride=1, d=1):
#         super().__init__()
#         padding = int((kSize - 1) / 2) * d
#         self.conv = nn.Conv1d(nIn, nOut, kSize, stride=stride, padding=padding, bias=False, dilation=d)

#     def forward(self, input):
#         output = self.conv(input)
#         return output


# class CLDGraphDDSModel(nn.Module):
#     def __init__(self):
#         super().__init__()

#         hidden_dim = 384

#         self.pred_full =  nn.Sequential(
#             nn.BatchNorm1d(hidden_dim),
#             nn.Linear(hidden_dim,1024),
#             nn.GELU(),
#             nn.BatchNorm1d(1024),
#             nn.Linear(1024,1024),
#             nn.GELU(),
#             nn.BatchNorm1d(1024),
#             nn.Linear(1024,1024),
#             nn.GELU(),
#             nn.BatchNorm1d(1024),
#             nn.Linear(1024,1024),
#             nn.GELU(),
#             # nn.BatchNorm1d(1024),
#             nn.Linear(1024,1)
#         )


#         self.ctm1 = CTM(sample_ratio=16)

#         pool_kernel = 3
#         self.mol_cnn = nn.Sequential(
#             CDilated(hidden_dim, hidden_dim,3),
#             nn.GELU(),
#             # GEGLU(),
#             nn.BatchNorm1d(hidden_dim),
#             nn.MaxPool1d(pool_kernel),

#             CDilated(hidden_dim, hidden_dim,3),
#             nn.GELU(),
#             # GEGLU(),
#             nn.BatchNorm1d(hidden_dim),
#             nn.MaxPool1d(pool_kernel),

#             CDilated(hidden_dim, hidden_dim,3),
#             nn.GELU(),
#             # GEGLU(),
#             nn.BatchNorm1d(hidden_dim),
#             nn.MaxPool1d(pool_kernel),
#             # eca_layer(hidden_dim)
#         )
#         self.bert_cnn = nn.Sequential(
#             CDilated(hidden_dim, hidden_dim,3),
#             nn.GELU(),
#             # GEGLU(),
#             nn.BatchNorm1d(hidden_dim),
#             nn.MaxPool1d(pool_kernel),

#             CDilated(hidden_dim, hidden_dim,3),
#             nn.GELU(),
#             # GEGLU(),
#             nn.BatchNorm1d(hidden_dim),
#             nn.MaxPool1d(pool_kernel),

#             CDilated(hidden_dim, hidden_dim,3),
#             nn.GELU(),
#             # GEGLU(),
#             nn.BatchNorm1d(hidden_dim),
#             nn.MaxPool1d(pool_kernel),
#             # eca_layer(hidden_dim)
#         )

#         self.drug_proj_mol =  nn.Sequential(
#              nn.Linear(512, hidden_dim),
#              nn.GELU(),
#              nn.LayerNorm(hidden_dim),
#              nn.Linear(hidden_dim, hidden_dim),
#         )

#         self.drug_proj_bert =  nn.Sequential(
#              nn.Linear(384, hidden_dim),
#              nn.GELU(),
#              nn.LayerNorm(hidden_dim),
#              nn.Linear(hidden_dim, hidden_dim),
#         )

#         self.cl_proj =   nn.Sequential(
#              nn.Linear(1024, hidden_dim),
#              nn.GELU(),
#              nn.LayerNorm(hidden_dim),
#              nn.Linear(hidden_dim, hidden_dim),
#         )
#         # nn.Linear(1024, hidden_dim)

#         num_fusion_tkns = 32
#         # self.fusion_tokens = nn.Parameter(torch.zeros(512,  num_fusion_tkns, hidden_dim))
#         self.fusion_tokens = nn.Parameter(torch.randn(  num_fusion_tkns, hidden_dim), requires_grad=True)
#         self.layers = nn.ModuleList([])
#         depth = 3

#         for ind in range(depth):
#             self.layers.append(nn.ModuleList([
#                 # Phi3DecoderLayer(hidden_dim, hidden_dim//32), # drug->fusion
#                 # Phi3DecoderLayer(hidden_dim, hidden_dim//32), # cell->fusion
#                 # Phi3DecoderLayer(hidden_dim, hidden_dim//32), # drug cell -> fusion

#                 IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=8,  head_dim = 32, n_latents= 64 ),
#                 IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=8,  head_dim = 32, n_latents= 64 ),
#                 IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=8,  head_dim = 32, n_latents= 64 ),
#             ]))

#         self.final_fusion =  IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=8,  head_dim = 32, n_latents= 64 ) #Phi3DecoderLayer(hidden_dim, hidden_dim//32)

#         encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=8, batch_first=True, norm_first=True, activation='gelu')
#         self.trans_net = nn.TransformerEncoder(encoder_layer, num_layers=6)

#         # self.trans_net_drug = nn.TransformerEncoder(encoder_layer, num_layers=1)

#         # self.drug_graph_conv = nn.ModuleList()

#         # self.drug_graph_conv.append(TAGConv(80, hidden_dim, 4))
#         # self.drug_graph_conv.append(TAGConv(hidden_dim, hidden_dim, 4))
#         # self.drug_graph_conv.append(TAGConv(hidden_dim, hidden_dim, 4))

#         # self.resampler_drug =  IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=8,  head_dim = 32, n_latents= 64 )
#         # self.resampler_drug2 =  IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=2, n_heads=8,  head_dim = 32, n_latents= 32 )
#         gnn_dim = 128
#         gt_layers = 3
#         self.drug_gt =  GraphTransformer( n_layers=gt_layers, node_dim=80, edge_dim=13, hidden_dim=gnn_dim,
#                                                         out_dim=gnn_dim, n_heads=1, in_feat_dropout=0.0, dropout=0.0 )

#         self.drug_proj_graph =  nn.Sequential(
#              nn.Linear(gnn_dim, hidden_dim),
#              nn.GELU(),
#              nn.LayerNorm(hidden_dim),
#              nn.Linear(hidden_dim, hidden_dim),
#         )


#         # nn.Linear(gnn_dim, hidden_dim)


#     def dgl_split(self, bg, feats):
#         max_num_nodes = int(bg.batch_num_nodes().max())
#         batch = torch.cat([torch.full((1, x.type(torch.int)), y) for x, y in zip(bg.batch_num_nodes(), range(bg.batch_size))],
#                        dim=1).reshape(-1).type(torch.long).to(bg.device)
#         cum_nodes = torch.cat([batch.new_zeros(1), bg.batch_num_nodes().cumsum(dim=0)])
#         idx = torch.arange(bg.num_nodes(), dtype=torch.long, device=bg.device)
#         idx = (idx - cum_nodes[batch]) + (batch * max_num_nodes)
#         size = [bg.batch_size * max_num_nodes] + list(feats.size())[1:]
#         out = feats.new_full(size, fill_value=0)
#         out[idx] = feats
#         # print([bg.batch_size, max_num_nodes] , list(feats.size())[1:])
#         out = out.view([bg.batch_size, max_num_nodes] + list(feats.size())[1:])
#         return out

#     def forward(self, drug1_graph, drug2_graph, drug1_emb_mol, drug2_emb_mol,  drug1_emb_bert, drug2_emb_bert, cell_gene):
#         # print(drug1_graph)
#         cell_gene = Rearrange("b d n ->b n d")(cell_gene)
#         cell_gene = self.cl_proj (cell_gene)

#         # cell_gene = cell_gene.unsqueeze(2)
#         token_dict = {'x': cell_gene,
#                     'token_num': cell_gene.size(1),
#                      'idx_token': torch.arange(cell_gene.size(1))[None, :].repeat(cell_gene.size(0), 1),
#                     'agg_weight': cell_gene.new_ones(cell_gene.size(0), cell_gene.size(1),1), 'mask': None}

#         token_dict1, _ = self.ctm1(token_dict)
#         cell_gene = token_dict1['x']


#         reduction_ops = 'max'

#         drug1_emb_mol = self.drug_proj_mol( drug1_emb_mol )
#         drug2_emb_mol = self.drug_proj_mol( drug2_emb_mol )
#         # drug1_emb_bert = self.drug_proj_bert(drug1_emb_bert)
#         # drug2_emb_bert = self.drug_proj_bert(drug2_emb_bert)


#         drug1_emb_mol = Rearrange("b n d->b d n")(drug1_emb_mol)
#         drug2_emb_mol = Rearrange("b n d ->b d n")(drug2_emb_mol)
#         # drug1_emb_bert = Rearrange("b n d ->b d n")(drug1_emb_bert)
#         # drug2_emb_bert = Rearrange("b n d ->b d n")(drug2_emb_bert)


#         drug1_emb_mol = self.mol_cnn(drug1_emb_mol)
#         drug2_emb_mol = self.mol_cnn(drug2_emb_mol)
#         # drug1_emb_bert = self.bert_cnn(drug1_emb_bert)
#         # drug2_emb_bert = self.bert_cnn(drug2_emb_bert)


#         drug1_emb_mol = Rearrange("b d n ->b n d")(drug1_emb_mol)
#         drug2_emb_mol = Rearrange("b d n ->b n d")(drug2_emb_mol)
#         # drug1_emb_bert = Rearrange("b d n ->b n d")(drug1_emb_bert)
#         # drug2_emb_bert = Rearrange("b d n ->b n d")(drug2_emb_bert)


#         # drug1_graph = self.drug_gt(drug1_graph)
#         # drug2_graph = self.drug_gt(drug2_graph)

#         # feature_dg1 = drug1_graph.ndata['h']
#         # feature_dg2 = drug2_graph.ndata['h']
#         # # for module in self.drug_graph_conv:
#         # #     feature_dg1 = F.gelu(module(drug1_graph, feature_dg1))
#         # #     feature_dg2 = F.gelu(module(drug2_graph, feature_dg2))

#         # feature_dg1 = self.dgl_split(drug1_graph, feature_dg1)
#         # feature_dg2 = self.dgl_split(drug2_graph, feature_dg2)
#         # feature_dg1 = self.drug_proj_graph(feature_dg1)
#         # feature_dg2 = self.drug_proj_graph(feature_dg2)

#         # feature_dg1 = self.resampler_drug1(feature_dg1)
#         # feature_dg2 = self.resampler_drug1(feature_dg2)

#         # drug1_emb_mol = self.resampler_drug2(drug1_emb_mol)
#         # drug2_emb_mol = self.resampler_drug2(drug2_emb_mol)

#         drug1_emb =  drug1_emb_mol #torch.cat( (drug1_emb_mol, drug1_emb_bert), 1 )
#         drug2_emb = drug2_emb_mol # torch.cat( (drug2_emb_mol, drug2_emb_bert), 1 )

#         # drug1_emb = self.resampler_drug(drug1_emb)
#         # drug2_emb = self.resampler_drug(drug2_emb)

#         # drug1_emb = self.trans_net_drug(drug1_emb, drug1_emb_g)
#         # drug2_emb = self.trans_net_drug(drug2_emb, drug2_emb_g)

#         B = cell_gene.size(0)
#         x_fusion = self.fusion_tokens.expand(B, -1, -1)
#         # x_fusion = self.fusion_tokens[0:B,:,:]


#         for df_layer, cf_layer, lf_layer in self.layers:
#             # global_d1 =  Reduce("b n d ->b d", reduction=reduction_ops)( drug1_emb  )
#             # global_d2 =  Reduce("b n d ->b d", reduction=reduction_ops)( drug2_emb  )
#             # global_c = Reduce("b n d ->b d", reduction=reduction_ops)( cell_gene  )
#             # full_features = torch.stack( (global_d1, global_d2, global_c), 1 )
#             full_features = torch.cat( (cell_gene, drug1_emb, drug2_emb), 1 )
#             drug1_emb = df_layer( drug1_emb, x_fusion  )
#             drug2_emb = df_layer( drug2_emb, x_fusion  )
#             cell_gene = cf_layer( cell_gene, x_fusion)
#             x_fusion = lf_layer(  x_fusion, full_features)


#         # full_features = torch.cat( (drug1_emb_mol, drug2_emb_mol, cell_gene), 1 )
#         # x_fusion = self.final_fusion( x_fusion, full_features )

#         # full_features = self.transformer_encoder(full_features)
#         global_x = Reduce("b n d ->b d", reduction=reduction_ops)( x_fusion  )
#         # global_d1 =  Reduce("b n d ->b d", reduction=reduction_ops)( drug1_emb  )
#         # global_d2 =  Reduce("b n d ->b d", reduction=reduction_ops)( drug2_emb )
#         # global_c = Reduce("b n d ->b d", reduction=reduction_ops)( cell_gene  )
#         # global_f =  torch.stack( ( global_x,  global_d1, global_d2,   global_c), 1 )
#         # global_f = self.trans_net(global_f)
#         # global_f = Rearrange('b n d -> b (n d)')(global_f)

#         pred  = self.pred_full( global_x  )
#         return  pred

# class eca_layer(nn.Module):
#     """Constructs a ECA module.
#     Args:
#         channel: Number of channels of the input feature map
#         k_size: Adaptive selection of kernel size
#     """
#     def __init__(self, channel, gamma=2, b=1):
#         super(eca_layer, self).__init__()
#         t = int(abs((math.log(channel, 2) + b) / gamma))
#         k = t if t % 2 else t + 1
#         self.avg_pool = nn.AdaptiveAvgPool1d(1)
#         self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=int(k/2), bias=False)
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):
#         # x: input features with shape [b, c, l]
#         b, c, l = x.size()

#         # feature descriptor on the global spatial information
#         y = self.avg_pool(x)

#         # Two different branches of ECA module
#         y = self.conv(y.transpose(-1, -2)).transpose(-1, -2)

#         # Multi-scale information fusion
#         y = self.sigmoid(y)

#         return x * y.expand_as(x)


# class Adapter(nn.Module):
#     def __init__(self,
#                  d_model=None,
#                  out_dim=None,
#                  bottleneck=None,
#                  dropout=0.0,
#                  adapter_layernorm_option="in",
#                  use_square=False, ):
#         super().__init__()
#         self.n_embd = d_model
#         self.down_size = bottleneck
#         self.use_square = use_square
#         # _before
#         self.adapter_layernorm_option = adapter_layernorm_option
#         self.adapter_layer_norm_before = None
#         if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
#             self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)
#         self.scale = nn.Linear(self.n_embd, 1)
#         self.down_proj = nn.Linear(self.n_embd, self.down_size)
#         self.non_linear_func = nn.GELU()
#         if out_dim is None:
#             self.up_proj = nn.Linear(self.down_size, self.n_embd)
#         else:
#             self.up_proj = nn.Linear(self.down_size, out_dim)

#         self.dropout = dropout


#     def forward(self, x, add_residual=False, residual=None):
#         residual = x if residual is None else residual
#         if self.adapter_layernorm_option == 'in':
#             x = self.adapter_layer_norm_before(x)
#         scale = F.relu(self.scale(x))
#         down = self.down_proj(x)
#         down = self.non_linear_func(down)
#         down = nn.functional.dropout(down, p=self.dropout, training=self.training)
#         up = self.up_proj(down)
#         up = up * scale
#         if self.adapter_layernorm_option == 'out':
#             up = self.adapter_layer_norm_before(up)
#         if add_residual:
#             output = up + residual
#         else:
#             output = up
#         return output


# class ResidualBlock(nn.Module):
#     def __init__(self, residual_channels, dilation=1):
#         '''
#         :param residual_channels: audio conv
#         :param dilation: audio conv dilation
#         '''
#         super().__init__()
#         self.dilated_conv = nn.Conv1d(
#             residual_channels, 2 * residual_channels,
#             3, padding=dilation, dilation=dilation)

#         self.output_projection = nn.Conv1d(
#             residual_channels,   residual_channels, 1)

#     def forward(self, x):
#         y = self.dilated_conv(x)

#         gate, filter = torch.chunk(y, 2, dim=1)
#         y = torch.sigmoid(gate) * torch.tanh(filter)

#         y = self.output_projection(y)
#         # residual, skip = torch.chunk(y, 2, dim=1)
#         return y + x  # (x + residual) / sqrt(2.0)


# class ConvGatingUnit2(nn.Module):
#     def __init__(self, eunits, act=nn.GELU(), dropout=nn.Identity(), cnn_kernel=3, bias=True):
#         super().__init__()
#         dim_out = eunits // 2
#         self.norm = nn.BatchNorm1d(dim_out)
#         self.dropout = dropout
#         self.depthwise_conv = nn.Conv1d(
#             dim_out,
#             dim_out,
#             cnn_kernel,
#             stride=1,
#             padding=(cnn_kernel - 1) // 2,
#             groups=dim_out,
#             bias=bias,
#         )

#         self.pointwise_conv = nn.Conv1d(
#             dim_out,
#             dim_out,
#             kernel_size=1,
#             stride=1,
#             padding=0,
#             bias=bias,
#         )

#         self.act = act
#         self.conv_act = nn.SiLU()

#     def forward(self, x, tiny_attn=None):
#         res, gate = x.chunk(2, dim=-1)

#         gate = self.norm(gate)
#         gate = self.depthwise_conv(gate)
#         gate = self.conv_act(gate)
#         gate = self.dropout(gate)
#         gate = self.pointwise_conv(gate)

#         # print(gate.size(), res.size())


#         return self.act(gate) * res

# class PointWiseGateBlock(nn.Module):
#     """Point-wise gate block to incorporate vital sign feature and fixed variable feature
#         Args:
#         hidden_size(int): the hidden dimension of vital sign feature and fixed variable feature

#     """
#     def __init__(self,hidden_size):
#         super(PointWiseGateBlock, self).__init__()
#         self.proj=nn.Linear(2*hidden_size,hidden_size)
#     def forward(self,x,g):
#         m=torch.cat([torch.mul(x,g),torch.sub(x,g)],dim=-1)
#         gate=torch.sigmoid(self.proj(m))
#         return torch.mul(gate,x)+torch.mul((1-gate),g)

# class Highway(nn.Module):
#     def __init__(self, size, num_layers):

#         super(Highway, self).__init__()

#         self.num_layers = num_layers

#         self.nonlinear = nn.ModuleList([nn.Linear(size, size) for _ in range(num_layers)])

#         self.linear = nn.ModuleList([nn.Linear(size, size) for _ in range(num_layers)])

#         self.gate = nn.ModuleList([nn.Linear(size, size) for _ in range(num_layers)])

#         self.f = nn.GELU()

#     def forward(self, x):
#         """
#             :param x: tensor with shape of [batch_size, size]
#             :return: tensor with shape of [batch_size, size]
#             applies σ(x) ⨀ (f(G(x))) + (1 - σ(x)) ⨀ (Q(x)) transformation | G and Q is affine transformation,
#             f is non-linear transformation, σ(x) is affine transformation with sigmoid non-linearition
#             and ⨀ is element-wise multiplication
#             """

#         for layer in range(self.num_layers):
#             gate = F.sigmoid(self.gate[layer](x))

#             nonlinear = self.f(self.nonlinear[layer](x))
#             linear = self.linear[layer](x)

#             x = gate * nonlinear + (1 - gate) * linear

#         return x


# class IRFFN(nn.Module):
#     """
#     Inverted Residual Feed-forward Network
#     """

#     def __init__(self, in_channels, R):
#         super(IRFFN, self).__init__()
#         exp_channels = int(in_channels * R)
#         self.conv1 = nn.Sequential(
#             nn.Conv1d(in_channels, exp_channels, kernel_size=1),
#             nn.BatchNorm1d(exp_channels,eps=1e-1,momentum=0.9),
#             nn.GELU()
#         )

#         self.dwconv = nn.Sequential(
#             DWCONV(exp_channels, exp_channels),
#             nn.BatchNorm1d(exp_channels,eps=1e-1,momentum=0.9),
#             nn.GELU()
#         )

#         self.conv2 = nn.Sequential(
#             nn.Conv1d(exp_channels, in_channels, 1),
#             nn.BatchNorm1d(in_channels,eps=1e-1,momentum=0.9)
#         )

#     def forward(self, x):
#         result = x + self.conv2(self.dwconv(self.conv1(x)))
#         return result


# class LPU(nn.Module):
#     """
#     Local Perception Unit to extract local infomation.
#     LPU(X) = DWConv(X) + X
#     """

#     def __init__(self, in_channels, out_channels):
#         super(LPU, self).__init__()
#         self.Conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)

#     def forward(self, x):
#         result = self.Conv(x) + x
#         return result
# class DWCONV(nn.Module):
#     """
#     Depthwise Convolution
#     """

#     def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
#         super(DWCONV, self).__init__()
#         self.depthwise = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size,
#                                    stride=stride, padding=1, groups=in_channels, bias=True
#                                    )

#     def forward(self, x):
#         result = self.depthwise(x)
#         return result


# class Block(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3, R=3.6):
#         super(Block, self).__init__()
#         self.lpu = LPU(in_channels, in_channels)
#         self.DWConv1 = DWCONV(in_channels, out_channels, kernel_size=kernel_size, stride=1)
#         self.DWConv2 = DWCONV(out_channels, out_channels, kernel_size=kernel_size, stride=1)
#         self.DWConv3 = DWCONV(out_channels, out_channels, kernel_size=kernel_size, stride=1)
#         self.gelu1 = nn.GELU()
#         self.bn1 = nn.BatchNorm1d(out_channels,eps=1e-1,momentum=0.9)
#         self.gelu2 = nn.GELU()
#         self.bn2 = nn.BatchNorm1d(out_channels,eps=1e-1,momentum=0.9)
#         self.gelu3 = nn.GELU()
#         self.bn3 = nn.BatchNorm1d(out_channels,eps=1e-1,momentum=0.9)
#         self.ffn = IRFFN(out_channels, R)

#     def forward(self, x):
#         # x = self.lpu(x)
#         # x = self.bn1(self.gelu1(self.DWConv1(x)))
#         # x = self.bn2(self.gelu2(self.DWConv2(x)))
#         # x = self.bn3(self.gelu3(self.DWConv3(x)))
#         x = self.ffn(x)
#         return x

# class LQDDSModel(nn.Module):
#     def __init__(self):
#         super().__init__()

#         hidden_dim = 384


#         self.ctm1 = CTM(sample_ratio=64)

#         pool_kernel = 3
#         cnn_hidden_dim = 384
#         self.cl_cnn = nn.Sequential(
#             CDilated(1024, cnn_hidden_dim,3),
#             nn.GELU(),
#             nn.BatchNorm1d(cnn_hidden_dim),
#             nn.MaxPool1d(pool_kernel),
#             # nn.Dropout(0.2),
#             Block(cnn_hidden_dim, cnn_hidden_dim, 3),

#             # CDilated(cnn_hidden_dim, cnn_hidden_dim,3),
#             # nn.GELU(),
#             # nn.BatchNorm1d(cnn_hidden_dim),
#             nn.MaxPool1d(pool_kernel),
#             # nn.Dropout(0.2),

#             # CDilated(cnn_hidden_dim, hidden_dim,3),
#             # nn.GELU(),
#             # nn.BatchNorm1d(hidden_dim),
#             Block(cnn_hidden_dim, cnn_hidden_dim, 3),
#             nn.MaxPool1d(pool_kernel),
#             # nn.Dropout(0.2),
#             Block(cnn_hidden_dim, cnn_hidden_dim, 3),
#             # CDilated(cnn_hidden_dim, hidden_dim,3),
#             # nn.GELU(),
#             # nn.BatchNorm1d(hidden_dim),
#             nn.MaxPool1d(pool_kernel),
#             # nn.Dropout(0.2),
#         )

#         self.mol_cnn = nn.Sequential(
#             CDilated(512, cnn_hidden_dim,3),
#             nn.GELU(),
#             nn.BatchNorm1d(cnn_hidden_dim),
#             # nn.MaxPool1d(pool_kernel),
#             # nn.Dropout(0.2),
#             Block(cnn_hidden_dim, cnn_hidden_dim, 3),
#             # nn.Dropout(0.2),
#             Block(cnn_hidden_dim, cnn_hidden_dim, 3),
#             # nn.Dropout(0.2),
#             # CDilated(cnn_hidden_dim, cnn_hidden_dim,3),
#             # #
#             # nn.GELU(),
#             # nn.BatchNorm1d(cnn_hidden_dim),
#             # nn.MaxPool1d(pool_kernel),

#             # CDilated(cnn_hidden_dim, hidden_dim,3),
#             # # nn.GELU(),
#             # # ConvGatingUnit2(cnn_hidden_dim*2),
#             # nn.GELU(),
#             # nn.BatchNorm1d(hidden_dim),
#             # nn.MaxPool1d(pool_kernel),
#         )

#         encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=8, batch_first=True, norm_first=True, activation='gelu')

#         self.cl_proj =   nn.Sequential(
#              nn.Linear(1024, hidden_dim),
#              nn.GELU(),
#              nn.LayerNorm(hidden_dim),
#              nn.Linear(hidden_dim, hidden_dim),
#              nn.GELU(),
#              nn.LayerNorm(hidden_dim),
#              nn.Linear(hidden_dim, hidden_dim),
#              nn.GELU(),
#              nn.LayerNorm(hidden_dim),
#         )
#         # nn.Linear(1024, hidden_dim)

#         num_fusion_tkns = 24
#         # self.fusion_tokens = nn.Parameter(torch.zeros(512,  num_fusion_tkns, hidden_dim))
#         self.fusion_tokens = nn.Parameter(torch.randn(  num_fusion_tkns, hidden_dim), requires_grad=True)
#         nn.init.normal_(self.fusion_tokens, std=0.1)

#         self.layers = nn.ModuleList([])
#         depth = 3


#         for ind in range(depth):
#             self.layers.append(nn.ModuleList([
#                 IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=12,  head_dim = 32, n_latents= 64 ),
#                 IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=12,  head_dim = 32, n_latents= 64 ),
#                 IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=12,  head_dim = 32, n_latents= 64 ),
#                 # nn.TransformerEncoder(encoder_layer, num_layers=1)
#                 IdeficsPerceiverResampler( embed_dim= hidden_dim, depth=1, n_heads=12,  head_dim = 32, n_latents= 64 ),
#             ]))


#         self.pred_full =  nn.Sequential(
#             nn.BatchNorm1d(hidden_dim*4),
#             nn.Linear(hidden_dim*4,1024),
#             nn.GELU(),
#             nn.Dropout(0.2),
#             nn.BatchNorm1d(1024),
#             nn.Linear(1024,1024),
#             nn.GELU(),
#             nn.Dropout(0.2),
#             nn.BatchNorm1d(1024),
#             nn.Linear(1024,1024),
#             nn.GELU(),
#             nn.BatchNorm1d(1024),
#             nn.Linear(1024,1),
#         )


#     def forward(self,  drug1_emb_mol, drug2_emb_mol, drug1_emb_bert, drug2_emb_bert,  cell_gene):

#         cell_gene = self.cl_cnn( cell_gene )
#         cell_gene = Rearrange("b d n ->b n d")(cell_gene)

#         # cell_gene = cell_gene.unsqueeze(2)
#         # token_dict = {'x': cell_gene,
#         #             'token_num': cell_gene.size(1),
#         #              'idx_token': torch.arange(cell_gene.size(1))[None, :].repeat(cell_gene.size(0), 1),
#         #             'agg_weight': cell_gene.new_ones(cell_gene.size(0), cell_gene.size(1),1), 'mask': None}

#         # token_dict1, _ = self.ctm1(token_dict)
#         # cell_gene = token_dict1['x']
#         # cell_gene = self.cl_proj (cell_gene)
#         # cell_gene = self.cl_adapter(cell_gene, add_residual=True)

#         reduction_ops = 'max'


#         drug1_emb_mol = Rearrange("b n d->b d n")(drug1_emb_mol)
#         drug2_emb_mol = Rearrange("b n d ->b d n")(drug2_emb_mol)
#         drug1_emb_mol = self.mol_cnn(drug1_emb_mol)
#         drug2_emb_mol = self.mol_cnn(drug2_emb_mol)
#         drug1_emb_mol = Rearrange("b d n ->b n d")(drug1_emb_mol)
#         drug2_emb_mol = Rearrange("b d n ->b n d")(drug2_emb_mol)

#         drug1_emb = drug1_emb_mol  #torch.cat( (drug1_emb_mol, drug1_emb_bert), 1 )
#         drug2_emb = drug2_emb_mol  #torch.cat( (drug2_emb_mol, drug2_emb_bert), 1 )


#         B = cell_gene.size(0)
#         x_fusion = self.fusion_tokens.expand(B, -1, -1)

#         global_xs = []
#         for df_layer, cf_layer, lf_layer, ff_layer in self.layers:
#             # global_d1 =  Reduce("b n d ->b d", reduction=reduction_ops)( drug1_emb  )
#             # global_d2 =  Reduce("b n d ->b d", reduction=reduction_ops)( drug2_emb  )
#             # global_c = Reduce("b n d ->b d", reduction=reduction_ops)( cell_gene  )
#             # full_features = torch.stack( (global_d1, global_d2, global_c), 1 )
#             full_features = torch.cat( (cell_gene, drug1_emb, drug2_emb), 1 )
#             full_features = ff_layer(full_features, full_features)
#             x_fusion = lf_layer(  x_fusion, full_features)

#             drug1_emb = df_layer( drug1_emb, x_fusion  )
#             drug2_emb = df_layer( drug2_emb, x_fusion  )
#             cell_gene = cf_layer( cell_gene, x_fusion)


#         global_x = Reduce("b n d ->b d", reduction=reduction_ops)( x_fusion  )  + Reduce("b n d ->b d", reduction='mean')( x_fusion  )

#         global_d1 = Reduce("b n d ->b d", reduction=reduction_ops)( drug1_emb  )  + Reduce("b n d ->b d", reduction='mean')( drug1_emb  )
#         global_d2 = Reduce("b n d ->b d", reduction=reduction_ops)( drug2_emb  )  + Reduce("b n d ->b d", reduction='mean')( drug2_emb  )
#         global_c = Reduce("b n d ->b d", reduction=reduction_ops)( cell_gene  )  + Reduce("b n d ->b d", reduction='mean')( cell_gene  )


#         global_x = torch.cat( (global_x,  global_d1, global_d2, global_c), 1) # global_x + global_f
#         pred  = self.pred_full( global_x   )
#         return  pred
