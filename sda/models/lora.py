"""LoRA adapters for OpenCLIP and timm image/text encoders."""

import math

import torch
from torch import nn
from torch.nn import functional as F


OPENCLIP_TARGET_SUFFIXES = ("c_fc", "c_proj", "out_proj")
TIMM_VISUAL_TARGET_SUFFIXES = ("fc1", "fc2", "proj")


class LoRALinear(nn.Module):
    """W x + (alpha / r) B A dropout(x), with W frozen."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16,
                 dropout: float = 0.05):
        super().__init__()
        if r < 1 or not 0 <= dropout <= 1:
            raise ValueError("Require rank > 0 and dropout in [0, 1].")
        self.base = base
        self.base.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(base.weight.new_empty(r, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, r))
        self.dropout = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        """Merged weight for deterministic evaluation or export."""
        return self.base.weight + self.scaling * (self.lora_B @ self.lora_A)

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        update = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return self.base(x) + self.scaling * update


class LoRAMultiheadAttention(nn.Module):
    """Route attention output through LoRALinear so adapter dropout is applied."""

    def __init__(self, attention: nn.MultiheadAttention, r: int, alpha: float,
                 dropout: float):
        super().__init__()
        self.attention = attention
        self.attention.requires_grad_(False)
        self.out_proj = LoRALinear(attention.out_proj, r, alpha, dropout)

    def _self_attention(self, x, key_padding_mask, attn_mask, is_causal):
        attention = self.attention
        if not attention.batch_first:
            x = x.transpose(0, 1)
        B, length, width = x.shape
        heads = attention.num_heads
        qkv = F.linear(x, attention.in_proj_weight, attention.in_proj_bias)
        q, k, v = qkv.reshape(B, length, 3, heads, width // heads).permute(2, 0, 3, 1, 4)
        mask = None
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                mask = x.new_zeros(attn_mask.shape).masked_fill(attn_mask, float("-inf"))
            else:
                mask = attn_mask.to(dtype=x.dtype)
            if mask.ndim == 3:
                mask = mask.reshape(B, heads, length, length)
        if key_padding_mask is not None:
            if key_padding_mask.dtype == torch.bool:
                padding = x.new_zeros(key_padding_mask.shape).masked_fill(
                    key_padding_mask, float("-inf"))
            else:
                padding = key_padding_mask.to(dtype=x.dtype)
            padding = padding[:, None, None, :]
            mask = padding if mask is None else mask + padding
        if is_causal and mask is not None:
            causal = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
            mask = mask.masked_fill(causal, float("-inf"))
        context = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=attention.dropout if self.training else 0.0,
            is_causal=is_causal and mask is None,
        )
        context = context.transpose(1, 2).reshape(B, length, width)
        output = self.out_proj(context)
        return output if attention.batch_first else output.transpose(0, 1)

    def forward(self, query, key, value, key_padding_mask=None, need_weights=True,
                attn_mask=None, average_attn_weights=True, is_causal=False):
        attention = self.attention
        fast_path = (
            query is key and key is value and query.ndim == 3
            and attention._qkv_same_embed_dim and attention.bias_k is None
            and attention.bias_v is None and not attention.add_zero_attn
            and not need_weights
        )
        if fast_path:
            return self._self_attention(query, key_padding_mask, attn_mask, is_causal), None

        batched = query.ndim == 3
        if attention.batch_first and batched:
            query, key, value = (tensor.transpose(0, 1) for tensor in (query, key, value))
        apply_dropout = self.training and self.out_proj.dropout.p > 0
        if apply_dropout:
            weight = torch.eye(attention.embed_dim, device=query.device, dtype=query.dtype)
            bias = None
        else:
            weight, bias = self.out_proj.weight, self.out_proj.bias
        output, weights = F.multi_head_attention_forward(
            query, key, value, attention.embed_dim, attention.num_heads,
            attention.in_proj_weight, attention.in_proj_bias,
            attention.bias_k, attention.bias_v, attention.add_zero_attn,
            attention.dropout, weight, bias, training=self.training,
            key_padding_mask=key_padding_mask, need_weights=need_weights,
            attn_mask=attn_mask, use_separate_proj_weight=not attention._qkv_same_embed_dim,
            q_proj_weight=attention.q_proj_weight, k_proj_weight=attention.k_proj_weight,
            v_proj_weight=attention.v_proj_weight,
            average_attn_weights=average_attn_weights, is_causal=is_causal,
        )
        if apply_dropout:
            output = self.out_proj(output)
        if attention.batch_first and batched:
            output = output.transpose(0, 1)
        return output, weights


def inject_lora(model, r=8, alpha=16, dropout=0.05,
                target_suffixes=OPENCLIP_TARGET_SUFFIXES, tower_name="model"):
    replaced = 0

    def visit(parent):
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if isinstance(child, (LoRALinear, LoRAMultiheadAttention)):
                continue
            if isinstance(child, nn.MultiheadAttention) and "out_proj" in target_suffixes:
                setattr(parent, name, LoRAMultiheadAttention(child, r, alpha, dropout))
                replaced += 1
            elif isinstance(child, nn.Linear) and name in target_suffixes:
                setattr(parent, name, LoRALinear(child, r, alpha, dropout))
                replaced += 1
            else:
                visit(child)

    visit(model)
    if not replaced:
        raise ValueError(f"No LoRA targets in {tower_name}: {target_suffixes}")
    print(f"LoRA {tower_name}: {replaced} projections, rank={r}, alpha={alpha}, dropout={dropout}")
    return [parameter for name, parameter in model.named_parameters()
            if "lora_" in name and parameter.requires_grad]


def _text_tower(model):
    for name in ("text", "transformer"):
        tower = getattr(model, name, None)
        if isinstance(tower, nn.Module):
            return tower
    raise ValueError("Could not locate the text encoder.")


def inject_lora_by_tower(model, tower="both", r=8, alpha=16, dropout=0.05):
    if tower not in ("both", "visual", "text"):
        raise ValueError(f"Unknown LoRA tower: {tower}")
    parameters = []
    if tower in ("both", "visual"):
        visual = model.visual
        is_timm = any(name.endswith("mlp.fc1") for name, _ in visual.named_modules())
        suffixes = TIMM_VISUAL_TARGET_SUFFIXES if is_timm else OPENCLIP_TARGET_SUFFIXES
        parameters.extend(inject_lora(visual, r, alpha, dropout, suffixes, "visual"))
    if tower in ("both", "text"):
        parameters.extend(inject_lora(_text_tower(model), r, alpha, dropout,
                                      OPENCLIP_TARGET_SUFFIXES, "text"))
    return parameters


def lora_state_dict(model):
    return {name: value.detach().cpu() for name, value in model.state_dict().items()
            if "lora_" in name}


def load_lora_state_dict(model, state):
    expected = set(lora_state_dict(model))
    if set(state) != expected:
        raise ValueError(f"Adapter keys differ: missing={expected - set(state)}, "
                         f"unexpected={set(state) - expected}")
    return model.load_state_dict(state, strict=False)
