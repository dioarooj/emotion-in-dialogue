"""Tests for the from-scratch LoRA implementation."""
import torch
from torch import nn

from src.scratch.lora import (LoRALinear, adapter_state, apply_lora, merge_lora, sample_by_conversation,
                              set_lora, setup, trainable)
from src.scratch.models import SmallTransformer


def tiny():
    torch.manual_seed(0)
    return SmallTransformer(50, 7, dim=16, heads=2, layers=2, ff=32, max_len=12)


def test_starts_exactly_at_the_pretrained_model():
    base = tiny().eval()
    x = torch.randint(1, 50, (4, 12))
    expected = base(x)
    model = setup(base, 50, "lora").eval()
    torch.testing.assert_close(model(x), expected)


def test_only_adapters_and_head_are_trainable():
    model = setup(tiny(), 50, "lora", r=4)
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert names and all(n.endswith((".A", ".B")) or n.startswith("fc.") for n in names)
    # per block: qkv (16->48), out (16->16), ff1 (16->32), ff2 (32->16); rank 4; plus fc 16*7+7
    per_block = 4 * ((16 + 48) + (16 + 16) + (16 + 32) + (32 + 16))
    assert trainable(model) == 2 * per_block + 16 * 7 + 7
    assert sum(v.numel() for v in adapter_state(model).values()) == trainable(model)


def test_training_changes_adapters_but_not_frozen_weights():
    model = setup(tiny(), 50, "lora")
    frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    x, y = torch.randint(1, 50, (8, 12)), torch.randint(0, 7, (8,))
    for _ in range(3):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    for n, p in model.named_parameters():
        if n in frozen:
            assert torch.equal(p, frozen[n]), n
    assert any(m.B.abs().sum() > 0 for m in model.modules() if isinstance(m, LoRALinear))


def test_merge_gives_the_same_outputs_and_can_be_undone():
    layer = LoRALinear(nn.Linear(6, 5), r=2)
    with torch.no_grad():
        layer.B.normal_()
    x = torch.randn(3, 6)
    y = layer(x)
    w0 = layer.base.weight.clone()
    layer.merge()
    torch.testing.assert_close(layer(x), y)
    layer.unmerge()
    torch.testing.assert_close(layer.base.weight, w0)


def test_disabling_adapters_restores_the_base_model():
    base = tiny().eval()
    x = torch.randint(1, 50, (4, 12))
    model = setup(base, 50, "lora").eval()
    for m in model.modules():
        if isinstance(m, LoRALinear):
            nn.init.normal_(m.B)
    set_lora(model, False)
    torch.testing.assert_close(model.blocks[0].attn.qkv(torch.ones(2, 16)), base.blocks[0].attn.qkv(torch.ones(2, 16)))
    set_lora(model, True)
    merge_lora(model)
    assert all(m.merged for m in model.modules() if isinstance(m, LoRALinear))


def test_apply_lora_replaces_every_linear_in_the_blocks():
    model = tiny()
    added = apply_lora(model, r=2)
    assert len(added) == 8
    assert not any(isinstance(m, nn.Linear) and not isinstance(p, LoRALinear)
                   for p in model.blocks.modules() for m in p.children() if isinstance(m, nn.Linear)
                   and not isinstance(p, LoRALinear))


def test_sampling_keeps_whole_conversations():
    import pandas as pd
    df = pd.DataFrame({"dialog_id": [0, 0, 1, 1, 1, 2, 3, 3], "text": list("abcdefgh")})
    sub = sample_by_conversation(df, 3, seed=0)
    assert len(sub) >= 3
    for d in sub.dialog_id.unique():
        assert (sub.dialog_id == d).sum() == (df.dialog_id == d).sum()
