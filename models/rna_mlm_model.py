"""
RNA序列MLM模型 - 基于RNAStripedHyena的RNA序列掩码语言模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class RMSNorm(nn.Module):
    """RMS归一化"""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # x: [batch_size, seq_len, dim]
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.scale


class HyenaFilter(nn.Module):
    """Hyena滤波器"""

    def __init__(self, config, kernel_size):
        super().__init__()
        self.hidden_size = config.hidden_size

        # 主要卷积层
        self.conv = nn.Conv1d(
            in_channels=config.hidden_size,
            out_channels=config.hidden_size,
            kernel_size=kernel_size,
            padding='same'
        )

        # 两个Dense层
        self.dense1 = nn.Linear(config.hidden_size, config.hidden_size)
        self.dense2 = nn.Linear(config.hidden_size, config.hidden_size)

        # 两个门控
        self.gate1 = nn.Linear(config.hidden_size, config.hidden_size)
        self.gate2 = nn.Linear(config.hidden_size, config.hidden_size)

        self.act = nn.GELU()

    def forward(self, x):
        # x shape: [batch_size, seq_len, hidden_size]
        B, L, H = x.shape

        # 转换维度用于卷积
        x_conv = x.transpose(1, 2)  # [B, H, L]
        x_conv = self.conv(x_conv)
        x_conv = x_conv.transpose(1, 2)  # [B, L, H]

        # 第一个门控分支
        gate1 = torch.sigmoid(self.gate1(x))
        dense1 = self.dense1(x)
        x = x_conv * gate1 + dense1

        # 第二个门控分支
        gate2 = torch.sigmoid(self.gate2(x))
        dense2 = self.dense2(x)
        x = x * gate2 + dense2

        return x


class HyenaBlock(nn.Module):
    """Hyena块"""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size

        # 层归一化
        self.pre_norm = RMSNorm(config.hidden_size)
        self.post_norm = RMSNorm(config.hidden_size)

        # 三个并行的Hyena滤波器，按照长-中-短的顺序
        self.long_filter = HyenaFilter(config, kernel_size=15)    # Long implicit (LI)
        self.medium_filter = HyenaFilter(config, kernel_size=7)   # Medium regularized (MR)
        self.short_filter = HyenaFilter(config, kernel_size=3)    # Short explicit (SE)

        # 输出投影
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)

        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(config.hidden_size, 4 * config.hidden_size),
            nn.GELU(),
            nn.Linear(4 * config.hidden_size, config.hidden_size)
        )

    def forward(self, x):
        # x shape: [batch_size, seq_len, hidden_size]
        identity = x

        # 预归一化
        x = self.pre_norm(x)

        # 按照长-中-短的顺序处理
        x_long = self.long_filter(x)
        x_medium = self.medium_filter(x)
        x_short = self.short_filter(x)

        # 选择其中一个分支的输出（可以通过学习或其他方式选择）
        x = x_short + x_medium + x_long  # 这里简单相加，也可以使用其他融合策略

        # 输出投影
        x = self.out_proj(x)

        # 残差连接
        x = x + identity

        # MLP部分
        identity = x
        x = self.post_norm(x)
        x = self.mlp(x)
        x = x + identity

        return x


class AttentionBlock(nn.Module):
    """注意力块"""

    def __init__(self, config):
        super().__init__()
        self.pre_norm = RMSNorm(config.hidden_size)
        self.post_norm = RMSNorm(config.hidden_size)

        # 多头注意力
        self.attn = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_heads,
            dropout=0.1,
            batch_first=True
        )

        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(config.hidden_size, 4 * config.hidden_size),
            nn.GELU(),
            nn.Linear(4 * config.hidden_size, config.hidden_size)
        )

    def forward(self, x, padding_mask=None):
        # 预归一化
        normed = self.pre_norm(x)

        # 自注意力
        attn_out, _ = self.attn(normed, normed, normed)
        x = attn_out + x

        # MLP
        x = self.mlp(self.post_norm(x)) + x
        return x


class RNATokenEmbedding(nn.Module):
    """RNA Token嵌入层"""

    def __init__(self, vocab_size=6, embed_dim=768):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        # Token嵌入
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        """
        前向传播

        Args:
            input_ids: [batch_size, seq_len]

        Returns:
            embeddings: [batch_size, seq_len, embed_dim]
        """
        return self.token_embedding(input_ids)


class RNAPositionalEncoding(nn.Module):
    """RNA序列位置编码 - 支持动态长度"""

    def __init__(self, embed_dim=768, max_len=101, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.dropout = nn.Dropout(p=dropout)
        self.max_len = max_len

        # 创建初始位置编码矩阵
        pe = self._generate_positional_encoding(max_len, embed_dim)
        self.register_buffer('pe', pe)

    def _generate_positional_encoding(self, max_len, embed_dim):
        """
        生成位置编码矩阵

        Args:
            max_len: 最大序列长度
            embed_dim: 嵌入维度

        Returns:
            pe: [1, max_len, embed_dim]
        """
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, x):
        """
        前向传播 - 支持动态长度

        Args:
            x: [batch_size, seq_len, embed_dim]

        Returns:
            x: [batch_size, seq_len, embed_dim]
        """
        seq_len = x.size(1)
        
        # 如果输入长度超过预设长度，动态生成位置编码
        if seq_len > self.pe.size(1):
            # 动态生成更长的位置编码
            extended_pe = self._generate_positional_encoding(seq_len, self.embed_dim)
            extended_pe = extended_pe.to(x.device)
            x = x + extended_pe[:, :seq_len]
            
            # 更新缓冲区以避免重复计算（可选优化）
            self.register_buffer('pe', extended_pe)
            self.max_len = seq_len
        else:
            x = x + self.pe[:, :seq_len]
        
        return self.dropout(x)


class RNAStripedHyenaEncoder(nn.Module):
    """基于RNAStripedHyena的RNA序列编码器"""

    def __init__(self, vocab_size=6, embed_dim=768, num_layers=6, num_heads=12,
                 max_len=101, dropout=0.1):
        super().__init__()

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads

        # 配置
        self.config = type('Config', (), {
            'hidden_size': embed_dim,
            'num_heads': num_heads,
            'state_size': 64,
            'filter_length': 3
        })()

        # 嵌入层
        self.token_embedding = RNATokenEmbedding(vocab_size, embed_dim)
        self.positional_encoding = RNAPositionalEncoding(embed_dim, max_len, dropout)

        # 交替的Hyena和Attention层
        self.layers = nn.ModuleList([
            HyenaBlock(self.config) if i % 2 == 0 else AttentionBlock(self.config)
            for i in range(num_layers)
        ])

        # Layer normalization
        self.layer_norm = RMSNorm(embed_dim)

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        # 使用Xavier初始化
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)

    def forward(self, input_ids, attention_mask=None):
        """
        前向传播

        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len] (可选)

        Returns:
            hidden_states: [batch_size, seq_len, embed_dim]
        """
        # Token嵌入
        embeddings = self.token_embedding(input_ids)  # [batch_size, seq_len, embed_dim]

        # 位置编码
        embeddings = self.positional_encoding(embeddings)  # [batch_size, seq_len, embed_dim]

        # 处理每一层
        for i, layer in enumerate(self.layers):
            embeddings = layer(embeddings)

        # Layer normalization
        hidden_states = self.layer_norm(embeddings)

        return hidden_states


class RNAMLMHead(nn.Module):
    """RNA MLM预测头"""

    def __init__(self, embed_dim=768, vocab_size=6):
        super().__init__()
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size

        # MLM预测层
        self.dense = nn.Linear(embed_dim, embed_dim)
        self.layer_norm = RMSNorm(embed_dim)
        self.decoder = nn.Linear(embed_dim, vocab_size, bias=False)

        # 权重共享 (与token embedding共享)
        self.decoder.weight = self.decoder.weight  # 将在forward中设置

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        nn.init.normal_(self.dense.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.dense.bias, 0)
        nn.init.constant_(self.layer_norm.scale, 1.0)

    def forward(self, hidden_states, token_embeddings=None):
        """
        前向传播

        Args:
            hidden_states: [batch_size, seq_len, embed_dim]
            token_embeddings: token embedding权重 (用于权重共享)

        Returns:
            logits: [batch_size, seq_len, vocab_size]
        """
        # MLM预测
        hidden_states = self.dense(hidden_states)  # [batch_size, seq_len, embed_dim]
        hidden_states = F.gelu(hidden_states)
        hidden_states = self.layer_norm(hidden_states)

        # 解码器
        if token_embeddings is not None:
            # 权重共享：使用token embedding的权重
            logits = F.linear(hidden_states, token_embeddings.token_embedding.weight)
        else:
            logits = self.decoder(hidden_states)  # [batch_size, seq_len, vocab_size]

        return logits


class RNAMLMModel(nn.Module):
    """基于RNAStripedHyena的完整RNA MLM模型"""

    def __init__(self, vocab_size=6, embed_dim=768, num_layers=6, num_heads=12,
                 max_len=101, dropout=0.1):
        super().__init__()

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        # 编码器
        self.encoder = RNAStripedHyenaEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_len=max_len,
            dropout=dropout
        )

        # MLM头
        self.mlm_head = RNAMLMHead(embed_dim, vocab_size)

        # 损失函数
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, input_ids, attention_mask=None, labels=None):
        """
        前向传播

        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len] (可选)
            labels: [batch_size, seq_len] (MLM标签，-100表示不计算loss)

        Returns:
            dict: 包含logits和loss的字典
        """
        # 编码
        hidden_states = self.encoder(input_ids, attention_mask)  # [batch_size, seq_len, embed_dim]

        # MLM预测
        logits = self.mlm_head(hidden_states, self.encoder.token_embedding)  # [batch_size, seq_len, vocab_size]

        # 计算loss
        loss = None
        if labels is not None:
            # 只计算被mask的位置的loss
            loss = self.loss_fct(
                logits.view(-1, self.vocab_size),
                labels.view(-1)
            )

        return {
            'logits': logits,
            'loss': loss,
            'hidden_states': hidden_states
        }

    def save_pretrained(self, save_path):
        """保存模型"""
        torch.save(self.state_dict(), save_path)
        print(f"模型已保存到: {save_path}")

    @classmethod
    def from_pretrained(cls, load_path, **kwargs):
        """加载模型"""
        model = cls(**kwargs)
        model.load_state_dict(torch.load(load_path))
        print(f"模型已加载自: {load_path}")
        return model


def create_rna_mlm_model(config):
    """
    创建RNA MLM模型

    Args:
        config: 配置字典

    Returns:
        RNAMLMModel: MLM模型
    """
    model = RNAMLMModel(
        vocab_size=config.get('vocab_size', 6),
        embed_dim=config.get('embed_dim', 768),
        num_layers=config.get('num_layers', 6),
        num_heads=config.get('num_heads', 12),
        max_len=config.get('max_len', 101),
        dropout=config.get('dropout', 0.1)
    )

    return model


if __name__ == "__main__":
    # 测试模型
    print("测试RNAStripedHyena MLM模型...")

    # 配置
    config = {
        'vocab_size': 6,
        'embed_dim': 768,
        'num_layers': 6,
        'num_heads': 12,
        'max_len': 101,
        'dropout': 0.1
    }

    # 创建模型
    model = create_rna_mlm_model(config)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # 测试前向传播
    batch_size, seq_len = 4, 101
    input_ids = torch.randint(0, 6, (batch_size, seq_len))
    labels = torch.randint(0, 6, (batch_size, seq_len))
    labels[labels < 5] = -100  # 只有少量位置计算loss

    outputs = model(input_ids, labels=labels)

    print(f"输入形状: {input_ids.shape}")
    print(f"输出logits形状: {outputs['logits'].shape}")
    print(f"损失值: {outputs['loss'].item():.4f}")

    print("模型测试完成!")