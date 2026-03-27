# MBPAFN.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# (ECA)
class ECABlock(nn.Module):
    def __init__(self, channels, gamma=5, b=1):
        super(ECABlock, self).__init__()
        self.channels = channels
        # 自适应计算卷积核大小
        k_size = int(abs((math.log(self.channels, 2) + b) / gamma))
        k_size = k_size if k_size % 2 else k_size + 1
        self.k_size = k_size

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (batch_size, channels, length)
        b, c, l = x.size()

        # 通道级别的全局平均池化
        y = self.avg_pool(x)  # (b, c, 1)
        y = y.transpose(-1, -2)  # (b, 1, c)

        # 1D卷积学习通道间注意力
        y = self.conv(y)  # (b, 1, c)

        # Sigmoid激活得到注意力权重
        y = self.sigmoid(y)  # (b, 1, c)
        y = y.transpose(-1, -2)  # (b, c, 1)

        # 将权重乘回原特征图
        return x * y.expand_as(x)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model=64, nhead=4, dim_feedforward=128, dropout=0.1):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        # 前馈网络
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = nn.ReLU()

    def forward(self, src):
        # Multi-head Self Attention
        src2 = self.self_attn(src, src, src)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # Feed Forward
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        return x + self.pe[:x.size(1), :].transpose(0, 1)


class BranchTransformer(nn.Module):
    def __init__(self, input_length=2048, d_model=64, nhead=4, num_layers=2):
        super(BranchTransformer, self).__init__()

        self.initial_pool = nn.AvgPool1d(kernel_size=2, stride=2)

        self.linear_projection = nn.Linear(1, d_model)


        self.pos_encoder = PositionalEncoding(d_model)

        # Transformer编码器层
        self.transformer_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nhead) for _ in range(num_layers)
        ])

        self.final_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.upsample = nn.Upsample(size=16, mode='linear', align_corners=False)
        self.channel_align = nn.Conv1d(d_model, 512, kernel_size=1)

    def forward(self, x):
        # x: (batch, 2048)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = x.unsqueeze(1)  # (batch, 1, 2048)

        # 初始平均池化
        x = self.initial_pool(x)  # (batch, 1, 1024)
        x = x.transpose(1, 2)  # (batch, 1024, 1)

        # 线性投影
        x = self.linear_projection(x)  # (batch, 1024, d_model)

        # 位置编码
        x = self.pos_encoder(x)

        # Transformer编码
        for layer in self.transformer_layers:
            x = layer(x)  # (batch, 1024, d_model)

        # 全局平均池化得到全局特征
        global_feat = self.final_avg_pool(x.transpose(1, 2))  # (batch, d_model, 1)

        # 上采样和对齐
        x_upsampled = self.upsample(global_feat)  # (batch, d_model, 16)
        x_aligned = self.channel_align(x_upsampled)  # (batch, 512, 16)

        return x_aligned


class BranchLocalImpact(nn.Module):
    def __init__(self, input_length=2048):
        super(BranchLocalImpact, self).__init__()
        self.initial_pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # CNN块序列
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, stride=2, padding=2),  # 1024 -> 512
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 512 -> 256
            ECABlock(16)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=3, stride=2, padding=1),  # 256 -> 128
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 128 -> 64
            ECABlock(32)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),  # 64 -> 32
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 32 -> 16
            ECABlock(64)
        )

        # 通道数对齐
        self.channel_align = nn.Conv1d(64, 512, kernel_size=1)

    def forward(self, x):
        # x: (batch, 2048)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = x.unsqueeze(1)  # (batch, 1, 2048)

        # 初始最大池化
        x = self.initial_pool(x)  # (batch, 1, 1024)

        # 通过CNN块
        x = self.conv_block1(x)  # (batch, 16, 256)
        x = self.conv_block2(x)  # (batch, 32, 64)
        x = self.conv_block3(x)  # (batch, 64, 16)

        # 通道对齐
        x = self.channel_align(x)  # (batch, 512, 16)

        return x


class BranchMacroTrend(nn.Module):
    def __init__(self, input_length=2048):
        super(BranchMacroTrend, self).__init__()
        # 直接处理原始信号，无初始池化

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=64, stride=4, padding=32),  # 2048 -> 512
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4),  # 512 -> 128
            ECABlock(16)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),  # 128 -> 64
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4),  # 64 -> 16
            ECABlock(32)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),  # 16 -> 16
            nn.BatchNorm1d(64),
            nn.ReLU(),
            ECABlock(64)
        )

        # 通道数对齐
        self.channel_align = nn.Conv1d(64, 512, kernel_size=1)

    def forward(self, x):
        # x: (batch, 2048)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = x.unsqueeze(1)  # (batch, 1, 2048)

        # 通过CNN块
        x = self.conv_block1(x)  # (batch, 16, 128)
        x = self.conv_block2(x)  # (batch, 32, 16)
        x = self.conv_block3(x)  # (batch, 64, 16)

        # 通道对齐
        x = self.channel_align(x)  # (batch, 512, 16)

        return x


class MBPAFN(nn.Module):
    def __init__(self, input_length=2048, num_classes=6, d_model=64, nhead=4, num_transformer_layers=2):
        super(MBPAFN, self).__init__()

        self.branch_transformer = BranchTransformer(input_length, d_model, nhead, num_transformer_layers)
        self.branch_local = BranchLocalImpact(input_length)
        self.branch_macro = BranchMacroTrend(input_length)

        self.feature_fusion = nn.Conv1d(512 * 3, 512, kernel_size=1)  # 输入是三个分支拼接

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        if x.dim() > 2:
            x = x.squeeze()

        feat_trans = self.branch_transformer(x)  # (batch, 512, 16)
        feat_local = self.branch_local(x)  # (batch, 512, 16)
        feat_macro = self.branch_macro(x)  # (batch, 512, 16)

        fused_feat = torch.cat([feat_trans, feat_local, feat_macro], dim=1)  # (batch, 512*3, 16)

        fused_feat = self.feature_fusion(fused_feat)  # (batch, 512, 16)
        output = self.classifier(fused_feat)  # (batch, num_classes)
        return output

    def feature_extractor(self, x):
        if x.dim() > 2:
            x = x.squeeze()
        feat_trans = self.branch_transformer(x)  # (batch, 512, 16)
        feat_local = self.branch_local(x)  # (batch, 512, 16)
        feat_macro = self.branch_macro(x)  # (batch, 512, 16)
        fused_feat = torch.cat([feat_trans, feat_local, feat_macro], dim=1)  # (batch, 512*3, 16)
        fused_feat = self.feature_fusion(fused_feat)  # (batch, 512, 16)

        features = F.adaptive_avg_pool1d(fused_feat, 1)  # (batch, 512, 1)
        features = features.squeeze(-1)  # (batch, 512)

        return features