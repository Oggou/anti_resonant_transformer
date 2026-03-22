import math
import json
import time
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
PHI = (1 + math.sqrt(5)) / 2

@dataclass
class TinyConfig:
    d_model: int = 128
    n_layers: int = 8
    n_heads: int = 4
    base_ffn_ratio: float = 4.0
    ffn_variation_amplitude: float = 0.3
    residual_variation_amplitude: float = 0.1
    dropout: float = 0.0
    prime: int = 97
    lr: float = 0.001
    weight_decay: float = 0.1
    total_steps: int = 5000
    eval_interval: int = 100
    num_seeds: int = 3
    base_seed: int = 42

def phi_ffn_ratios(n_layers, base_ratio, amplitude):
    ratios = []
    for l in range(n_layers):
        r = base_ratio * (1 + amplitude * math.cos(2 * math.pi * l / (PHI * n_layers)))
        ratios.append(r)
    mean_r = sum(ratios) / len(ratios)
    return [r * base_ratio / mean_r for r in ratios]

def phi_head_dims(n_heads, d_model):
    raw = [PHI * i % 1.0 for i in range(1, n_heads + 1)]
    total = sum(raw)
    dims = [max(4, round(r / total * d_model / 4) * 4) for r in raw]
    diff = d_model - sum(dims)
    sorted_idx = sorted(range(len(dims)), key=lambda x: dims[x], reverse=True)
    for idx in sorted_idx:
        if diff == 0:
            break
        step = 4 if abs(diff) >= 4 else abs(diff)
        if diff > 0:
            dims[idx] += step
            diff -= step
        elif diff < 0 and dims[idx] > 4:
            dims[idx] -= step
            diff += step
    return dims

def phi_residual_scales(n_layers, amplitude):
    scales = []
    for l in range(n_layers):
        s = 1.0 + amplitude * math.cos(2 * math.pi * l / (PHI * PHI * n_layers))
        scales.append(s)
    mean_s = sum(scales) / len(scales)
    return [s / mean_s for s in scales]

def random_ffn_ratios(n_layers, base_ratio, amplitude, seed):
    rng = np.random.RandomState(seed + 9999)
    phi_r = phi_ffn_ratios(n_layers, base_ratio, amplitude)
    cov = np.std(phi_r) / np.mean(phi_r)
    ratios = rng.normal(base_ratio, base_ratio * cov, n_layers).tolist()
    ratios = [max(1.0, r) for r in ratios]
    mean_r = sum(ratios) / len(ratios)
    return [r * base_ratio / mean_r for r in ratios]

def random_head_dims(n_heads, d_model, seed):
    rng = np.random.RandomState(seed + 8888)
    phi_d = phi_head_dims(n_heads, d_model)
    cov = np.std(phi_d) / np.mean(phi_d)
    uniform_dim = d_model // n_heads
    dims = rng.normal(uniform_dim, uniform_dim * cov, n_heads)
    dims = np.maximum(4, np.round(dims / 4) * 4).astype(int).tolist()
    diff = d_model - sum(dims)
    sorted_idx = sorted(range(len(dims)), key=lambda x: dims[x], reverse=True)
    for idx in sorted_idx:
        if diff == 0:
            break
        step = 4 if abs(diff) >= 4 else abs(diff)
        if diff > 0:
            dims[idx] += step
            diff -= step
        elif diff < 0 and dims[idx] > 4:
            dims[idx] -= step
            diff += step
    return dims

def random_residual_scales(n_layers, amplitude, seed):
    rng = np.random.RandomState(seed + 7777)
    phi_s = phi_residual_scales(n_layers, amplitude)
    cov = np.std(phi_s) / np.mean(phi_s)
    scales = rng.normal(1.0, cov, n_layers).tolist()
    scales = [max(0.1, s) for s in scales]
    mean_s = sum(scales) / len(scales)
    return [s / mean_s for s in scales]

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, head_dims, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.head_dims = head_dims
        self.n_heads = len(head_dims)
        self.q_projs = nn.ModuleList([nn.Linear(d_model, hd, bias=False) for hd in head_dims])
        self.k_projs = nn.ModuleList([nn.Linear(d_model, hd, bias=False) for hd in head_dims])
        self.v_projs = nn.ModuleList([nn.Linear(d_model, hd, bias=False) for hd in head_dims])
        self.o_proj = nn.Linear(sum(head_dims), d_model, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        head_outputs = []
        for i, hd in enumerate(self.head_dims):
            q = self.q_projs[i](x)
            k = self.k_projs[i](x)
            v = self.v_projs[i](x)
            attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
            mask = torch.tril(torch.ones(T, T, device=x.device))
            attn = attn.masked_fill(mask == 0, float('-inf'))
            attn = F.softmax(attn, dim=-1)
            head_outputs.append(torch.matmul(attn, v))
        return self.o_proj(torch.cat(head_outputs, dim=-1))

class Block(nn.Module):

    def __init__(self, d_model, head_dims, ffn_hidden, residual_scale=1.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, head_dims)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_hidden, bias=False), nn.GELU(), nn.Linear(ffn_hidden, d_model, bias=False))
        self.residual_scale = residual_scale

    def forward(self, x):
        x = x + self.residual_scale * self.attn(self.ln1(x))
        x = x + self.residual_scale * self.ffn(self.ln2(x))
        return x

class TinyTransformer(nn.Module):

    def __init__(self, cfg, variant='baseline', seed=42):
        super().__init__()
        self.cfg = cfg
        self.variant = variant
        self.d_model = cfg.d_model
        vocab = cfg.prime
        self.emb_a = nn.Embedding(cfg.prime, cfg.d_model)
        self.emb_b = nn.Embedding(cfg.prime, cfg.d_model)
        self.pos_emb = nn.Embedding(2, cfg.d_model)
        if variant == 'baseline':
            ffn_ratios = [cfg.base_ffn_ratio] * cfg.n_layers
            head_dims_list = [[cfg.d_model // cfg.n_heads] * cfg.n_heads] * cfg.n_layers
            res_scales = [1.0] * cfg.n_layers
        elif variant == 'art':
            ffn_ratios = phi_ffn_ratios(cfg.n_layers, cfg.base_ffn_ratio, cfg.ffn_variation_amplitude)
            head_dims_list = [phi_head_dims(cfg.n_heads, cfg.d_model)] * cfg.n_layers
            res_scales = phi_residual_scales(cfg.n_layers, cfg.residual_variation_amplitude)
        elif variant == 'random':
            ffn_ratios = random_ffn_ratios(cfg.n_layers, cfg.base_ffn_ratio, cfg.ffn_variation_amplitude, seed)
            head_dims_list = [random_head_dims(cfg.n_heads, cfg.d_model, seed)] * cfg.n_layers
            res_scales = random_residual_scales(cfg.n_layers, cfg.residual_variation_amplitude, seed)
        self.blocks = nn.ModuleList()
        self.layer_specs = []
        for l in range(cfg.n_layers):
            ffn_hidden = max(32, round(cfg.d_model * ffn_ratios[l] / 32) * 32)
            self.layer_specs.append({'layer': l, 'ffn_hidden': ffn_hidden, 'ffn_ratio': ffn_ratios[l], 'head_dims': head_dims_list[l], 'residual_scale': res_scales[l]})
            self.blocks.append(Block(cfg.d_model, head_dims_list[l], ffn_hidden, res_scales[l]))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.prime, bias=False)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, a, b):
        x = self.emb_a(a) + self.emb_b(b)
        pos = self.pos_emb(torch.arange(1, device=a.device)).unsqueeze(0)
        x = x.unsqueeze(1) + pos
        x = x.expand(-1, 2, -1)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x[:, -1, :])
        return self.head(x)

    def count_params(self):
        return sum((p.numel() for p in self.parameters()))

def effective_rank(matrix):
    with torch.no_grad():
        m = matrix.float().cpu().numpy()
        S = np.linalg.svd(m, compute_uv=False)
        S = S[S > 1e-10]
        p = S / S.sum()
        H = -(p * np.log(p)).sum()
        return float(np.exp(H))

def get_layer_effective_ranks(model, a_all, b_all, device):
    model.eval()
    reps = {}
    hooks = []

    def make_hook(l):

        def fn(module, inp, out):
            reps[l] = out.detach().reshape(-1, model.d_model)
        return fn
    for l, block in enumerate(model.blocks):
        hooks.append(block.register_forward_hook(make_hook(l)))
    with torch.no_grad():
        model(a_all.to(device), b_all.to(device))
    for h in hooks:
        h.remove()
    return {l: effective_rank(rep) for l, rep in reps.items()}

def get_head_cosine_similarity(model, a_all, b_all, device):
    model.eval()
    sims = {}
    with torch.no_grad():
        x = model.emb_a(a_all.to(device)) + model.emb_b(b_all.to(device))
        pos = model.pos_emb(torch.arange(1, device=device)).unsqueeze(0)
        x = x.unsqueeze(1) + pos
        x = x.expand(-1, 2, -1)
        for l, block in enumerate(model.blocks):
            normed = block.ln1(x)
            head_means = []
            for i, hd in enumerate(block.attn.head_dims):
                q = block.attn.q_projs[i](normed)
                k = block.attn.k_projs[i](normed)
                v = block.attn.v_projs[i](normed)
                attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
                mask = torch.tril(torch.ones(2, 2, device=device))
                attn = attn.masked_fill(mask == 0, float('-inf'))
                attn = F.softmax(attn, dim=-1)
                out = torch.matmul(attn, v)
                head_means.append(out.mean(dim=(0, 1)))
            max_hd = max(block.attn.head_dims)
            padded = torch.stack([F.pad(h, (0, max_hd - len(h))) for h in head_means])
            sim_matrix = F.cosine_similarity(padded.unsqueeze(0), padded.unsqueeze(1), dim=-1)
            n = sim_matrix.shape[0]
            mask_ut = torch.triu(torch.ones(n, n, device=device), diagonal=1).bool()
            sims[l] = float(sim_matrix[mask_ut].mean())
            x = block(x)
    return sims

def make_modular_data(prime, frac_train=0.5, seed=42):
    rng = np.random.RandomState(seed)
    all_pairs = [(a, b) for a in range(prime) for b in range(prime)]
    rng.shuffle(all_pairs)
    split = int(len(all_pairs) * frac_train)
    train_pairs = all_pairs[:split]
    test_pairs = all_pairs[split:]

    def to_tensors(pairs):
        a = torch.tensor([p[0] for p in pairs])
        b = torch.tensor([p[1] for p in pairs])
        y = torch.tensor([(p[0] + p[1]) % prime for p in pairs])
        return (a, b, y)
    return (to_tensors(train_pairs), to_tensors(test_pairs))

def run():
    cfg = TinyConfig()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    if torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name()}')
    out_dir = Path('art_quick_results')
    out_dir.mkdir(exist_ok=True)
    print('\n' + '=' * 70)
    print('ARCHITECTURE COMPARISON')
    print('=' * 70)
    for v in ['baseline', 'art', 'random']:
        m = TinyTransformer(cfg, variant=v, seed=cfg.base_seed)
        print(f'\n{v.upper()} ({m.count_params():,} params):')
        for s in m.layer_specs:
            hd = ','.join((str(d) for d in s['head_dims']))
            print(f"  L{s['layer']}: FFN={s['ffn_hidden']:4d} (r={s['ffn_ratio']:.2f}) heads=[{hd}] res={s['residual_scale']:.3f}")
        del m
    all_results = {}
    for seed_offset in range(cfg.num_seeds):
        seed = cfg.base_seed + seed_offset
        (a_tr, b_tr, y_tr), (a_te, b_te, y_te) = make_modular_data(cfg.prime, seed=seed)
        a_tr, b_tr, y_tr = (a_tr.to(device), b_tr.to(device), y_tr.to(device))
        a_te, b_te, y_te = (a_te.to(device), b_te.to(device), y_te.to(device))
        for variant in ['baseline', 'art', 'random']:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = TinyTransformer(cfg, variant=variant, seed=seed).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
            key = f'{variant}_seed{seed}'
            records = []
            t0 = time.time()
            print(f'\n--- {variant} seed={seed} ({model.count_params():,} params) ---')
            for step in range(1, cfg.total_steps + 1):
                model.train()
                logits = model(a_tr, b_tr)
                loss = F.cross_entropy(logits, y_tr)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if step % cfg.eval_interval == 0:
                    model.eval()
                    with torch.no_grad():
                        train_acc = (model(a_tr, b_tr).argmax(1) == y_tr).float().mean().item()
                        test_acc = (model(a_te, b_te).argmax(1) == y_te).float().mean().item()
                    eranks = get_layer_effective_ranks(model, a_te, b_te, device)
                    head_sims = get_head_cosine_similarity(model, a_te, b_te, device)
                    record = {'step': step, 'train_acc': train_acc, 'test_acc': test_acc, 'loss': loss.item(), 'eranks': eranks, 'head_sims': head_sims, 'mean_erank': np.mean(list(eranks.values())), 'mean_deep_erank': np.mean([eranks[l] for l in range(cfg.n_layers // 2, cfg.n_layers)]), 'mean_head_sim': np.mean(list(head_sims.values()))}
                    records.append(record)
                    erank_str = ' '.join([f'{eranks[l]:.1f}' for l in range(cfg.n_layers)])
                    deep_er = record['mean_deep_erank']
                    sim = record['mean_head_sim']
                    print(f'  {step:5d} | trn={train_acc:.2f} tst={test_acc:.2f} | erank=[{erank_str}] deep={deep_er:.1f} | head_sim={sim:.3f}')
            elapsed = time.time() - t0
            print(f'  Done in {elapsed:.0f}s')
            all_results[key] = records
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print('\n' + '=' * 70)
    print('SUMMARY: EFFECTIVE RANK AT DEEP LAYERS (last checkpoint)')
    print('=' * 70)
    print(f"{'Variant':<10} {'Seed':<6} {'Mean erank (all)':<18} {'Mean erank (deep)':<18} {'Head sim':<10} {'Test acc':<10}")
    print('-' * 70)
    summary = {'baseline': [], 'art': [], 'random': []}
    for key, records in all_results.items():
        if not records:
            continue
        last = records[-1]
        variant = key.split('_seed')[0]
        seed = key.split('_seed')[1]
        print(f"{variant:<10} {seed:<6} {last['mean_erank']:<18.2f} {last['mean_deep_erank']:<18.2f} {last['mean_head_sim']:<10.3f} {last['test_acc']:<10.3f}")
        summary[variant].append(last)
    print('\n' + '=' * 70)
    print('AGGREGATED (mean ± std across seeds)')
    print('=' * 70)
    print(f"{'Variant':<10} {'Deep erank':<20} {'Head similarity':<20} {'Test acc':<15}")
    print('-' * 70)
    for variant in ['baseline', 'art', 'random']:
        if not summary[variant]:
            continue
        deep_er = [r['mean_deep_erank'] for r in summary[variant]]
        hsim = [r['mean_head_sim'] for r in summary[variant]]
        tacc = [r['test_acc'] for r in summary[variant]]
        print(f"{variant:<10} {np.mean(deep_er):.2f} ± {np.std(deep_er):.2f}{'':>8}{np.mean(hsim):.3f} ± {np.std(hsim):.3f}{'':>8}{np.mean(tacc):.3f} ± {np.std(tacc):.3f}")
    print('\n' + '=' * 70)
    print('HYPOTHESIS TEST: ART deep erank > Baseline deep erank?')
    print('=' * 70)
    if summary['baseline'] and summary['art']:
        b_deep = [r['mean_deep_erank'] for r in summary['baseline']]
        a_deep = [r['mean_deep_erank'] for r in summary['art']]
        r_deep = [r['mean_deep_erank'] for r in summary['random']]
        from scipy import stats
        t_ab, p_ab = stats.ttest_ind(a_deep, b_deep)
        print(f'  ART vs Baseline:  ART={np.mean(a_deep):.2f}, Base={np.mean(b_deep):.2f}, t={t_ab:.3f}, p={p_ab:.4f}')
        if r_deep:
            t_ar, p_ar = stats.ttest_ind(a_deep, r_deep)
            print(f'  ART vs Random:    ART={np.mean(a_deep):.2f}, Rand={np.mean(r_deep):.2f}, t={t_ar:.3f}, p={p_ar:.4f}')
        if np.mean(a_deep) > np.mean(b_deep):
            print('\n  ✓ ART maintains higher effective rank at depth. Hypothesis SUPPORTED.')
            print('  → Worth running the full WikiText experiment.')
        else:
            print('\n  ✗ ART does NOT show higher deep erank. Hypothesis NOT supported.')
            print('  → Investigate before committing to full experiment.')
    print('\n' + '=' * 70)
    print('HYPOTHESIS TEST: ART head similarity < Baseline (less redundancy)?')
    print('=' * 70)
    if summary['baseline'] and summary['art']:
        b_sim = [r['mean_head_sim'] for r in summary['baseline']]
        a_sim = [r['mean_head_sim'] for r in summary['art']]
        t_sim, p_sim = stats.ttest_ind(b_sim, a_sim)
        print(f'  Baseline sim={np.mean(b_sim):.3f}, ART sim={np.mean(a_sim):.3f}, t={t_sim:.3f}, p={p_sim:.4f}')
        if np.mean(a_sim) < np.mean(b_sim):
            print('\n  ✓ ART heads are less redundant. SUPPORTED.')
        else:
            print('\n  ✗ ART heads are NOT less redundant.')
    with open(out_dir / 'results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print('\n' + '=' * 70)
    print('PER-LAYER EFFECTIVE RANK (averaged across seeds, final checkpoint)')
    print('=' * 70)
    print(f"{'Layer':<8}", end='')
    for v in ['baseline', 'art', 'random']:
        print(f'{v:<12}', end='')
    print()
    print('-' * 44)
    for l in range(cfg.n_layers):
        print(f'L{l:<7}', end='')
        for v in ['baseline', 'art', 'random']:
            vals = [r['eranks'][str(l)] if isinstance(r['eranks'], dict) and str(l) in r['eranks'] else r['eranks'].get(l, 0) for r in summary[v]]
            if vals:
                print(f'{np.mean(vals):>8.2f}   ', end='')
            else:
                print(f"{'N/A':>8}   ", end='')
        print()
    print(f'\nResults saved to {out_dir}/')
    print('Total time:', f'{sum((len(r) for r in all_results.values())) * cfg.eval_interval / 1000:.0f}k steps across all runs')
if __name__ == '__main__':
    run()
