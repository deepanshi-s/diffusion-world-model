import torch
import torch.nn as nn
import numpy as np
import math
import torch.nn.functional as F

def timestep_embedding(t: torch.Tensor, dim: int = 256, max_period = 10000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None, :]           # (B, half)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)   # (B, dim)


class MultiHeadAttention(nn.Module):
    """
    Single linear layer for all the QKV computations
    across all the heads. This is done to avoid multiple 
    fp16 copies of the input for each linear layer
    created by autocast training.
    """
    def __init__(self, 
            num_heads, 
            head_size, 
            num_emb, 
        ):
        super().__init__()
        self.qkv_all_heads = nn.Linear(num_emb, num_heads * head_size * 3)
        self.linear = nn.Linear(num_heads * head_size, num_emb)
        self.relu = nn.ReLU()
        self.head_size = head_size
        self.num_heads = num_heads

    def forward(self, x):

        qkv_all_heads = self.qkv_all_heads(x)
        b, t, c = qkv_all_heads.shape
        qkv_all_heads = qkv_all_heads.view(b, t, self.num_heads, -1).permute(0, 2, 1, 3)

        query_all_heads = qkv_all_heads[:, :, :, :self.head_size]
        key_all_heads = qkv_all_heads[:, :, :, self.head_size: 2*self.head_size]
        value_all_heads = qkv_all_heads[:, :, :, 2*self.head_size:]
            
        attn = F.scaled_dot_product_attention(query_all_heads,key_all_heads,value_all_heads)
    
        x1 = self.linear(attn.reshape(b, t, self.num_heads * self.head_size))
        return x1


class FeedForward(nn.Module):
    def __init__(self, num_emb):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(num_emb, num_emb * 4),
            nn.ReLU(),
            nn.Linear(num_emb * 4, num_emb),
        )

    def forward(self, x):
        out = self.block(x)
        return out


def zero_linear(m):
    for layer in m:
        if isinstance(layer, nn.Linear):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

class DitBlock(nn.Module):
    def __init__(self,
        num_heads,
        head_size, 
        num_emb):
        super().__init__()
        self.num_emb = num_emb
        self.conditional_layer = nn.Sequential(nn.SiLU(), nn.Linear(num_emb, num_emb*6))
        zero_linear(self.conditional_layer)

        self.layer_norm_1 = nn.LayerNorm(num_emb, elementwise_affine=False)
        self.layer_norm_2 = nn.LayerNorm(num_emb, elementwise_affine=False)

        self.mha = MultiHeadAttention(num_heads, head_size, num_emb)
        self.feedforward = FeedForward(num_emb)
    
    def forward(self, x:torch.tensor, conditional: torch.tensor):
        conditional_op = self.conditional_layer(conditional)
        num_emb = self.num_emb
        gamma_1 = conditional_op[:, :num_emb]
        beta_1 = conditional_op[:, num_emb:2*num_emb]
        alpha_1 = conditional_op[:, 2*num_emb:3*num_emb]
        gamma_2 = conditional_op[:, 3*num_emb:4*num_emb]
        beta_2 = conditional_op[:, 4*num_emb:5*num_emb]
        alpha_2 = conditional_op[:, -num_emb:]

        normalized_1 = (1 + gamma_1.unsqueeze(1)) * self.layer_norm_1(x) + beta_1.unsqueeze(1)

        mha_op = alpha_1.unsqueeze(1) * self.mha(normalized_1)
        residual_op = x + mha_op

        normalized_2 = (1 + gamma_2.unsqueeze(1)) * self.layer_norm_2(residual_op) + beta_2.unsqueeze(1)
        out = residual_op + alpha_2.unsqueeze(1) * self.feedforward(normalized_2)

        return out

class Dit(nn.Module):
    def __init__(self,
        num_emb,
        num_heads,
        head_size,
        num_dit_blocks,
        input_size, #c, h, w
        patch_size, #p
        num_classes,
        freq_dim=256,
        ):
        super().__init__()
        c, h, w = input_size
        self.input_size = h, w, c
        self.num_patches = (h*w)//patch_size**2
        input_dim = patch_size * patch_size * c
        self.patch_size = patch_size
        self.freq_dim = freq_dim
        self.num_emb = num_emb

        self.embedding_gen = nn.Linear(input_dim, num_emb)
        self.pos_embeddings = nn.Parameter(torch.zeros(1, self.num_patches, num_emb))

        self.label_embed = nn.Embedding(num_classes + 1, num_emb)
        self.step_embed = nn.Sequential(nn.Linear(self.freq_dim, num_emb), nn.SiLU(), nn.Linear(num_emb, num_emb))

        self.dit_blocks = nn.ModuleList([DitBlock(num_heads, head_size, num_emb) for i in range(num_dit_blocks)])

        self.conditional_op = nn.Sequential(nn.SiLU(), nn.Linear(num_emb, num_emb*2))
        self.layer_norm = nn.LayerNorm(num_emb, elementwise_affine=False)
        self.linear_op = nn.Linear(num_emb, input_dim)
        if isinstance(self.linear_op, nn.Linear):
            nn.init.zeros_(self.linear_op.weight)
            if self.linear_op.bias is not None:
                nn.init.zeros_(self.linear_op.bias)


    def patchify(self, x):                          # (B, C, H, W) → (B, T, C*p*p)
        B, C, H, W = x.shape
        p = self.patch_size
        h, w = H // p, W // p
        x = x.reshape(B, C, h, p, w, p)
        x = x.permute(0, 2, 4, 1, 3, 5)             # (B, h, w, C, p, p)
        return x.reshape(B, h * w, C * p * p)

    def forward(self, x: torch.tensor, label: torch.tensor, step: torch.tensor):
        # x: (b, c, h, w) label : (b,) step: (b,)
        b = x.shape[0]
        patches = self.patchify(x)

        input_embeddings = self.embedding_gen(patches)
        input_embeddings += self.pos_embeddings

        label_embed = self.label_embed(label)
        step_embed = self.step_embed(timestep_embedding(step, self.freq_dim))
        conditional_embed = label_embed + step_embed

        dit_op = input_embeddings
        for dit_block in self.dit_blocks:
            dit_op = dit_block(dit_op, conditional_embed)
        
        conditional_op = self.conditional_op(conditional_embed)
        gamma, beta = conditional_op[:, :self.num_emb], conditional_op[:, -self.num_emb:]

        normalized = (1 + gamma.unsqueeze(1))*self.layer_norm(dit_op) + beta.unsqueeze(1)
        out = self.linear_op(normalized)

        noise = out.reshape(b, self.input_size[0]//self.patch_size, self.input_size[1]//self.patch_size, self.patch_size, self.patch_size, self.input_size[2])
        noise = torch.einsum('bhwpqc -> bchpwq', noise)
        noise = noise.reshape(b, self.input_size[2], self.input_size[0], self.input_size[1])

        return noise




