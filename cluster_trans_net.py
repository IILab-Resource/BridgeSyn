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

  
