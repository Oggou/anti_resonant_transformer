import os
import sys
import json
import math
import time
import shutil
import argparse
import subprocess
import threading
import zipfile
import urllib.request
import urllib.error
import urllib.parse
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
PHI = (1 + math.sqrt(5)) / 2

@dataclass
class Config:
    d_model: int = 256
    n_layers: int = 12
    n_heads: int = 8
    base_ffn_ratio: float = 4.0
    context_len: int = 128
    vocab_size: int = 50257
    dropout: float = 0.0
    ffn_variation_amplitude: float = 0.3
    residual_variation_amplitude: float = 0.1
    lr: float = 0.0003
    weight_decay: float = 0.1
    warmup_steps: int = 500
    total_steps: int = 10000
    batch_size: int = 24
    eval_interval: int = 250
    save_interval: int = 2500
    num_seeds: int = 3
    base_seed: int = 42
    bench_batch_sizes: List[int] = field(default_factory=lambda: [1, 4, 16])
    bench_seq_lens: List[int] = field(default_factory=lambda: [64, 128, 256])
    bench_warmup_iters: int = 50
    bench_measure_iters: int = 200
    power_sample_interval: float = 0.1
    data_dir: str = './data'
    output_dir: str = './art_results'

def phi_ffn_ratios(n_layers: int, base_ratio: float, amplitude: float) -> List[int]:
    ratios = []
    for l in range(n_layers):
        r = base_ratio * (1 + amplitude * math.cos(2 * math.pi * l / (PHI * n_layers)))
        ratios.append(r)
    mean_r = sum(ratios) / len(ratios)
    ratios = [r * base_ratio / mean_r for r in ratios]
    return ratios

def phi_head_dims(n_heads: int, d_model: int) -> List[int]:
    raw = [PHI * i % 1.0 for i in range(1, n_heads + 1)]
    total = sum(raw)
    dims = [max(8, round(r / total * d_model / 8) * 8) for r in raw]
    diff = d_model - sum(dims)
    sorted_idx = sorted(range(len(dims)), key=lambda i: dims[i], reverse=True)
    for idx in sorted_idx:
        if diff == 0:
            break
        step = 8 if abs(diff) >= 8 else abs(diff)
        if diff > 0:
            dims[idx] += step
            diff -= step
        elif diff < 0 and dims[idx] > 8:
            dims[idx] -= step
            diff += step
    return dims

def phi_residual_scales(n_layers: int, amplitude: float) -> List[float]:
    scales = []
    for l in range(n_layers):
        s = 1.0 + amplitude * math.cos(2 * math.pi * l / (PHI * PHI * n_layers))
        scales.append(s)
    mean_s = sum(scales) / len(scales)
    return [s / mean_s for s in scales]

def random_ffn_ratios(n_layers: int, base_ratio: float, amplitude: float, seed: int) -> List[int]:
    rng = np.random.RandomState(seed + 9999)
    phi_ratios = phi_ffn_ratios(n_layers, base_ratio, amplitude)
    cov = np.std(phi_ratios) / np.mean(phi_ratios)
    ratios = rng.normal(base_ratio, base_ratio * cov, n_layers).tolist()
    ratios = [max(1.0, r) for r in ratios]
    mean_r = sum(ratios) / len(ratios)
    ratios = [r * base_ratio / mean_r for r in ratios]
    return ratios

def random_head_dims(n_heads: int, d_model: int, seed: int) -> List[int]:
    rng = np.random.RandomState(seed + 8888)
    phi_dims = phi_head_dims(n_heads, d_model)
    cov = np.std(phi_dims) / np.mean(phi_dims)
    uniform_dim = d_model // n_heads
    dims = rng.normal(uniform_dim, uniform_dim * cov, n_heads)
    dims = np.maximum(8, np.round(dims / 8) * 8).astype(int).tolist()
    diff = d_model - sum(dims)
    sorted_idx = sorted(range(len(dims)), key=lambda i: dims[i], reverse=True)
    for idx in sorted_idx:
        if diff == 0:
            break
        step = 8 if abs(diff) >= 8 else abs(diff)
        if diff > 0:
            dims[idx] += step
            diff -= step
        elif diff < 0 and dims[idx] > 8:
            dims[idx] -= step
            diff += step
    return dims

def random_residual_scales(n_layers: int, amplitude: float, seed: int) -> List[float]:
    rng = np.random.RandomState(seed + 7777)
    phi_scales = phi_residual_scales(n_layers, amplitude)
    cov = np.std(phi_scales) / np.mean(phi_scales)
    scales = rng.normal(1.0, cov, n_layers).tolist()
    scales = [max(0.1, s) for s in scales]
    mean_s = sum(scales) / len(scales)
    return [s / mean_s for s in scales]

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model: int, head_dims: List[int], dropout: float=0.0):
        super().__init__()
        self.d_model = d_model
        self.head_dims = head_dims
        self.n_heads = len(head_dims)
        self.q_projs = nn.ModuleList([nn.Linear(d_model, hd, bias=False) for hd in head_dims])
        self.k_projs = nn.ModuleList([nn.Linear(d_model, hd, bias=False) for hd in head_dims])
        self.v_projs = nn.ModuleList([nn.Linear(d_model, hd, bias=False) for hd in head_dims])
        self.o_proj = nn.Linear(sum(head_dims), d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        B, T, _ = x.shape
        head_outputs = []
        for i, hd in enumerate(self.head_dims):
            q = self.q_projs[i](x)
            k = self.k_projs[i](x)
            v = self.v_projs[i](x)
            attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
            if mask is not None:
                attn = attn.masked_fill(mask == 0, float('-inf'))
            attn = F.softmax(attn, dim=-1)
            attn = self.dropout(attn)
            head_outputs.append(torch.matmul(attn, v))
        out = torch.cat(head_outputs, dim=-1)
        return self.o_proj(out)

class TransformerBlock(nn.Module):

    def __init__(self, d_model: int, head_dims: List[int], ffn_hidden: int, residual_scale: float=1.0, dropout: float=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, head_dims, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_hidden, bias=False), nn.GELU(), nn.Linear(ffn_hidden, d_model, bias=False), nn.Dropout(dropout))
        self.residual_scale = residual_scale

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        x = x + self.residual_scale * self.attn(self.ln1(x), mask)
        x = x + self.residual_scale * self.ffn(self.ln2(x))
        return x

class TransformerLM(nn.Module):

    def __init__(self, cfg: Config, variant: str='baseline', seed: int=42):
        super().__init__()
        self.cfg = cfg
        self.variant = variant
        self.d_model = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context_len, cfg.d_model)
        if variant == 'baseline':
            ffn_ratios = [cfg.base_ffn_ratio] * cfg.n_layers
            head_dims_per_layer = [[cfg.d_model // cfg.n_heads] * cfg.n_heads] * cfg.n_layers
            res_scales = [1.0] * cfg.n_layers
        elif variant == 'art':
            ffn_ratios = phi_ffn_ratios(cfg.n_layers, cfg.base_ffn_ratio, cfg.ffn_variation_amplitude)
            head_dims_per_layer = [phi_head_dims(cfg.n_heads, cfg.d_model)] * cfg.n_layers
            res_scales = phi_residual_scales(cfg.n_layers, cfg.residual_variation_amplitude)
        elif variant == 'random':
            ffn_ratios = random_ffn_ratios(cfg.n_layers, cfg.base_ffn_ratio, cfg.ffn_variation_amplitude, seed)
            head_dims_per_layer = [random_head_dims(cfg.n_heads, cfg.d_model, seed)] * cfg.n_layers
            res_scales = random_residual_scales(cfg.n_layers, cfg.residual_variation_amplitude, seed)
        else:
            raise ValueError(f'Unknown variant: {variant}')
        self.blocks = nn.ModuleList()
        self.layer_specs = []
        for l in range(cfg.n_layers):
            ffn_hidden = max(64, round(cfg.d_model * ffn_ratios[l] / 64) * 64)
            spec = {'layer': l, 'ffn_hidden': ffn_hidden, 'ffn_ratio': ffn_ratios[l], 'head_dims': head_dims_per_layer[l], 'residual_scale': res_scales[l]}
            self.layer_specs.append(spec)
            self.blocks.append(TransformerBlock(d_model=cfg.d_model, head_dims=head_dims_per_layer[l], ffn_hidden=ffn_hidden, residual_scale=res_scales[l], dropout=cfg.dropout))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        tok = self.tok_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok + pos
        mask = torch.tril(torch.ones(T, T, device=idx.device)).unsqueeze(0)
        for block in self.blocks:
            x = block(x, mask)
        x = self.ln_f(x)
        return self.head(x)

    def count_params(self) -> int:
        return sum((p.numel() for p in self.parameters()))

def load_wikitext103(data_dir: str, context_len: int):
    from transformers import GPT2TokenizerFast
    cache_path = Path(data_dir) / 'wt103_tokens.pt'
    if cache_path.exists():
        print(f'Loading cached tokens from {cache_path}')
        data = torch.load(cache_path, weights_only=True)
        return (data['train'], data['val'])
    print('Downloading and tokenizing WikiText-103...')
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')

    def tokenize_texts(texts):
        all_tokens = []
        for text in texts:
            if text and text.strip():
                all_tokens.extend(tokenizer.encode(text))
        return torch.tensor(all_tokens, dtype=torch.long)
    train_texts = None
    val_texts = None
    try:
        from datasets import load_dataset
        ds = load_dataset('wikitext', 'wikitext-103-raw-v1')
        train_texts = ds['train']['text']
        val_texts = ds['validation']['text']
    except Exception as exc:
        print(f'datasets loader unavailable ({type(exc).__name__}: {exc})')
        print('Falling back to direct WikiText-103 raw download (no pandas/datasets).')
        data_root = Path(data_dir)
        data_root.mkdir(parents=True, exist_ok=True)
        archive_path = data_root / 'wikitext-103-raw-v1.zip'
        extracted_root = data_root / 'wikitext-103-raw-v1'

        def _download_with_redirects(url: str, out_path: Path, max_redirects: int=5):
            current_url = url
            opener = urllib.request.build_opener(urllib.request.HTTPRedirectHandler(), urllib.request.HTTPHandler(), urllib.request.HTTPSHandler())
            for _ in range(max_redirects + 1):
                req = urllib.request.Request(current_url, headers={'User-Agent': 'Mozilla/5.0 (Jetson ART script)'})
                try:
                    with opener.open(req, timeout=60) as resp, open(out_path, 'wb') as out_f:
                        shutil.copyfileobj(resp, out_f)
                    return
                except urllib.error.HTTPError as http_err:
                    if http_err.code in {301, 302, 303, 307, 308}:
                        location = http_err.headers.get('Location')
                        if location:
                            current_url = urllib.parse.urljoin(current_url, location)
                            continue
                    raise
            raise RuntimeError(f'Too many redirects while downloading {url}')
        if not extracted_root.exists():
            partial_root = data_root / 'wikitext-103-raw'
            if partial_root.exists() and (not (partial_root / 'wiki.train.raw').exists()):
                raise FileExistsError(f'Incomplete dataset at {partial_root}. Choose a new data directory or complete the download.')
            if not archive_path.exists():
                candidate_urls = ['https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-103-raw-v1.zip', 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1.zip']
                last_err = None
                for url in candidate_urls:
                    try:
                        print(f'Downloading {url}')
                        _download_with_redirects(url, archive_path)
                        if archive_path.exists() and archive_path.stat().st_size > 0:
                            last_err = None
                            break
                    except Exception as dl_err:
                        last_err = dl_err
                        if archive_path.exists() and archive_path.stat().st_size == 0:
                            archive_path.unlink(missing_ok=True)
                        print(f'Download attempt failed from {url}: {dl_err}')
                if last_err is not None:
                    print('Could not download WikiText-103 archive from known URLs; falling back to WikiText-2 raw text.')
                    wt2_urls = {'train': 'https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt', 'validation': 'https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt'}
                    train_texts = urllib.request.urlopen(wt2_urls['train'], timeout=60).read().decode('utf-8', errors='ignore').splitlines()
                    val_texts = urllib.request.urlopen(wt2_urls['validation'], timeout=60).read().decode('utf-8', errors='ignore').splitlines()
            if archive_path.exists():
                print(f'Extracting {archive_path}')
                with zipfile.ZipFile(archive_path, 'r') as zf:
                    zf.extractall(data_root)
                fallback_dir = data_root / 'wikitext-103-raw'
                if not extracted_root.exists() and fallback_dir.exists():
                    fallback_dir.rename(extracted_root)
        if train_texts is None or val_texts is None:
            train_path = extracted_root / 'wiki.train.raw'
            val_path = extracted_root / 'wiki.valid.raw'
            if not train_path.exists() or not val_path.exists():
                raise FileNotFoundError(f'Could not locate WikiText raw files at {train_path} and {val_path}')
            train_texts = train_path.read_text(encoding='utf-8', errors='ignore').splitlines()
            val_texts = val_path.read_text(encoding='utf-8', errors='ignore').splitlines()
    train_tokens = tokenize_texts(train_texts)
    val_tokens = tokenize_texts(val_texts)
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    torch.save({'train': train_tokens, 'val': val_tokens}, cache_path)
    print(f'Train: {len(train_tokens):,} tokens, Val: {len(val_tokens):,} tokens')
    return (train_tokens, val_tokens)

class LMDataset(Dataset):

    def __init__(self, tokens: torch.Tensor, context_len: int):
        self.tokens = tokens
        self.context_len = context_len
        self.n_samples = len(tokens) // context_len

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        start = idx * self.context_len
        chunk = self.tokens[start:start + self.context_len + 1]
        return (chunk[:-1], chunk[1:])

def effective_rank(matrix: torch.Tensor) -> float:
    with torch.no_grad():
        m = matrix.float().cpu().numpy()
        S = np.linalg.svd(m, compute_uv=False)
        S = S[S > 1e-10]
        p = S / S.sum()
        H = -(p * np.log(p)).sum()
        return float(np.exp(H))

def compute_layer_effective_ranks(model: TransformerLM, dataloader, device, max_batches=5):
    model.eval()
    layer_reps = {l: [] for l in range(len(model.blocks))}
    hooks = []

    def make_hook(layer_idx):

        def hook_fn(module, input, output):
            layer_reps[layer_idx].append(output.detach().reshape(-1, model.d_model)[:512])
        return hook_fn
    for l, block in enumerate(model.blocks):
        hooks.append(block.register_forward_hook(make_hook(l)))
    with torch.no_grad():
        for batch_idx, (x, _) in enumerate(dataloader):
            if batch_idx >= max_batches:
                break
            model(x.to(device))
    for h in hooks:
        h.remove()
    ranks = {}
    for l, reps in layer_reps.items():
        if reps:
            cat = torch.cat(reps, dim=0)[:2048]
            ranks[l] = effective_rank(cat)
    return ranks

def compute_head_redundancy(model: TransformerLM, dataloader, device, max_batches=3):
    model.eval()
    layer_head_outputs = {l: [[] for _ in range(model.cfg.n_heads)] for l in range(len(model.blocks))}
    hooks = []

    def make_hook(layer_idx):

        def hook_fn(module, input, output):
            pass
        return hook_fn
    redundancies = {}
    with torch.no_grad():
        for batch_idx, (x, _) in enumerate(dataloader):
            if batch_idx >= max_batches:
                break
            x = x.to(device)
            B, T = x.shape
            tok = model.tok_emb(x) + model.pos_emb(torch.arange(T, device=device))
            mask = torch.tril(torch.ones(T, T, device=device)).unsqueeze(0)
            h = tok
            for l, block in enumerate(model.blocks):
                normed = block.ln1(h)
                head_outs = []
                attn = block.attn
                for i, hd in enumerate(attn.head_dims):
                    q = attn.q_projs[i](normed)
                    k = attn.k_projs[i](normed)
                    v = attn.v_projs[i](normed)
                    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
                    scores = scores.masked_fill(mask == 0, float('-inf'))
                    weights = F.softmax(scores, dim=-1)
                    head_out = torch.matmul(weights, v)
                    head_outs.append(head_out.reshape(B * T, hd).mean(dim=0))
                max_hd = max(attn.head_dims)
                padded = []
                for i, ho in enumerate(head_outs):
                    if len(ho) < max_hd:
                        ho = F.pad(ho, (0, max_hd - len(ho)))
                    padded.append(ho)
                stacked = torch.stack(padded)
                sim = F.cosine_similarity(stacked.unsqueeze(0), stacked.unsqueeze(1), dim=-1)
                n = sim.shape[0]
                mask_ut = torch.triu(torch.ones(n, n, device=device), diagonal=1).bool()
                mean_sim = sim[mask_ut].mean().item()
                if l not in redundancies:
                    redundancies[l] = []
                redundancies[l].append(mean_sim)
                h = block(h, mask)
    return {l: np.mean(v) for l, v in redundancies.items()}

def compute_layer_contributions(model: TransformerLM, dataloader, device, max_batches=5):
    model.eval()
    total_loss = 0
    total_tokens = 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(dataloader):
            if batch_idx >= max_batches:
                break
            logits = model(x.to(device))
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.to(device).view(-1))
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
    base_ppl = math.exp(total_loss / total_tokens)
    contributions = {}
    for skip_layer in range(len(model.blocks)):
        original_scale = model.blocks[skip_layer].residual_scale
        model.blocks[skip_layer].residual_scale = 0.0
        total_loss = 0
        total_tokens = 0
        with torch.no_grad():
            for batch_idx, (x, y) in enumerate(dataloader):
                if batch_idx >= max_batches:
                    break
                logits = model(x.to(device))
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.to(device).view(-1))
                total_loss += loss.item() * y.numel()
                total_tokens += y.numel()
        skip_ppl = math.exp(total_loss / total_tokens)
        model.blocks[skip_layer].residual_scale = original_scale
        contributions[skip_layer] = skip_ppl - base_ppl
    return (contributions, base_ppl)

class PowerMonitor:

    def __init__(self, interval=0.1):
        self.interval = interval
        self.readings = []
        self._running = False
        self._thread = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        return self.readings

    def _sample(self):
        while self._running:
            try:
                power_paths = ['/sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon*/in*_input', '/sys/class/hwmon/hwmon*/power*_input']
                result = subprocess.run(['tegrastats', '--interval', '100', '--stop'], capture_output=True, text=True, timeout=1)
                if result.stdout:
                    self.readings.append({'time': time.time(), 'raw': result.stdout.strip()})
            except Exception:
                pass
            time.sleep(self.interval)

def benchmark_inference(model, device, batch_sizes, seq_lens, warmup, measure, label='', power_monitor=None):
    model.eval()
    results = []
    for bs in batch_sizes:
        for sl in seq_lens:
            torch.cuda.reset_peak_memory_stats(device)
            x = torch.randint(0, model.cfg.vocab_size, (bs, sl), device=device)
            with torch.no_grad():
                for _ in range(warmup):
                    _ = model(x)
            torch.cuda.synchronize()
            if power_monitor:
                power_monitor.start()
            start = time.perf_counter()
            with torch.no_grad():
                for _ in range(measure):
                    _ = model(x)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            power_readings = []
            if power_monitor:
                power_readings = power_monitor.stop()
                power_monitor.readings = []
            peak_mem = torch.cuda.max_memory_allocated(device) / 1024 ** 2
            total_tokens = bs * sl * measure
            tokens_per_sec = total_tokens / elapsed
            latency_ms = elapsed / measure * 1000
            result = {'variant': label, 'batch_size': bs, 'seq_len': sl, 'tokens_per_sec': tokens_per_sec, 'latency_ms': latency_ms, 'peak_memory_mb': peak_mem, 'power_readings': len(power_readings)}
            results.append(result)
            print(f'  [{label}] bs={bs} sl={sl}: {tokens_per_sec:.0f} tok/s, {latency_ms:.1f}ms, {peak_mem:.0f}MB')
    return results

def quantize_model_dynamic(model, dtype=torch.qint8):
    quantized = torch.quantization.quantize_dynamic(model.cpu(), {nn.Linear}, dtype=dtype)
    return quantized

def eval_perplexity(model, dataloader, device, max_batches=50):
    model.eval()
    total_loss = 0
    total_tokens = 0
    on_gpu = next(model.parameters()).device.type == 'cuda'
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(dataloader):
            if batch_idx >= max_batches:
                break
            if on_gpu:
                x, y = (x.to(device), y.to(device))
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
    return math.exp(total_loss / total_tokens)

def train_model(cfg: Config, variant: str, seed: int, train_tokens, val_tokens, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    on_gpu = str(device).startswith('cuda')

    def is_cuda_alloc_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return 'out of memory' in msg or 'cublas_status_alloc_failed' in msg or 'cuda error' in msg
    batch_size = cfg.batch_size
    while True:
        model = None
        try:
            model = TransformerLM(cfg, variant=variant, seed=seed).to(device)
            param_count = model.count_params()
            print(f"\n{'=' * 60}")
            print(f'Training: {variant} (seed={seed}, params={param_count:,})')
            if batch_size != cfg.batch_size:
                print(f'Using reduced batch_size={batch_size} (requested {cfg.batch_size})')
            print(f"{'=' * 60}")
            out_dir = Path(cfg.output_dir) / f'{variant}_seed{seed}'
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / 'layer_specs.json', 'w') as f:
                json.dump(model.layer_specs, f, indent=2)
            loader_workers = 0 if on_gpu else 2
            train_dataset = LMDataset(train_tokens, cfg.context_len)
            val_dataset = LMDataset(val_tokens, cfg.context_len)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=loader_workers, pin_memory=on_gpu, drop_last=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=loader_workers, pin_memory=on_gpu, drop_last=True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
            scaler = torch.cuda.amp.GradScaler(enabled=on_gpu)

            def lr_schedule(step):
                if step < cfg.warmup_steps:
                    return step / cfg.warmup_steps
                progress = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
                return 0.5 * (1 + math.cos(math.pi * progress))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)
            records = []
            step = 0
            best_val_ppl = float('inf')
            train_start = time.time()
            while step < cfg.total_steps:
                model.train()
                for x, y in train_loader:
                    if step >= cfg.total_steps:
                        break
                    x = x.to(device, non_blocking=on_gpu)
                    y = y.to(device, non_blocking=on_gpu)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast(enabled=on_gpu, dtype=torch.float16):
                        logits = model(x)
                        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    step += 1
                    if step % cfg.eval_interval == 0:
                        val_ppl = eval_perplexity(model, val_loader, device, max_batches=20)
                        train_ppl = math.exp(loss.item())
                        lr = scheduler.get_last_lr()[0]
                        elapsed = time.time() - train_start
                        steps_per_sec = step / elapsed
                        eta_sec = (cfg.total_steps - step) / steps_per_sec if steps_per_sec > 0 else 0
                        eta_min = eta_sec / 60
                        record = {'step': step, 'train_ppl': train_ppl, 'val_ppl': val_ppl, 'lr': lr, 'variant': variant, 'seed': seed}
                        records.append(record)
                        print(f'  step {step:>6d}/{cfg.total_steps} | train_ppl {train_ppl:>8.2f} | val_ppl {val_ppl:>8.2f} | lr {lr:.6f} | {steps_per_sec:.1f} step/s | ETA {eta_min:.0f}m')
                        if val_ppl < best_val_ppl:
                            best_val_ppl = val_ppl
                            torch.save(model.state_dict(), out_dir / 'best_model.pt')
                    if step % cfg.save_interval == 0:
                        torch.save(model.state_dict(), out_dir / f'checkpoint_{step}.pt')
            torch.save(model.state_dict(), out_dir / 'final_model.pt')
            with open(out_dir / 'training_curves.json', 'w') as f:
                json.dump(records, f, indent=2)
            print(f'  Final val_ppl: {best_val_ppl:.2f}')
            return (model, records)
        except RuntimeError as exc:
            if on_gpu and is_cuda_alloc_error(exc) and (batch_size > 1):
                new_batch_size = max(1, batch_size // 2)
                print(f'CUDA allocation failed at batch_size={batch_size}. Retrying with batch_size={new_batch_size}.')
                batch_size = new_batch_size
                if model is not None:
                    del model
                torch.cuda.empty_cache()
                continue
            raise

def phase_train(cfg: Config, device):
    train_tokens, val_tokens = load_wikitext103(cfg.data_dir, cfg.context_len)
    all_records = {}
    for seed_offset in range(cfg.num_seeds):
        seed = cfg.base_seed + seed_offset
        for variant in ['baseline', 'art', 'random']:
            model, records = train_model(cfg, variant, seed, train_tokens, val_tokens, device)
            all_records[f'{variant}_seed{seed}'] = records
            del model
            torch.cuda.empty_cache()
    with open(Path(cfg.output_dir) / 'all_training_curves.json', 'w') as f:
        json.dump(all_records, f, indent=2)
    print('\n' + '=' * 70)
    print('TRAINING COMPLETE — FINAL PERPLEXITY COMPARISON')
    print('=' * 70)
    for variant in ['baseline', 'art', 'random']:
        ppls = []
        for key, records in all_records.items():
            if key.startswith(variant) and records:
                ppls.append(min((r['val_ppl'] for r in records)))
        if ppls:
            print(f'  {variant:<10}: best val_ppl = {np.mean(ppls):.2f} ± {np.std(ppls):.2f}')
    print('=' * 70)
    print('Run --phase eval next for structural metrics (erank, head redundancy).')

def phase_eval(cfg: Config, device):
    _, val_tokens = load_wikitext103(cfg.data_dir, cfg.context_len)
    val_dataset = LMDataset(val_tokens, cfg.context_len)
    on_gpu = str(device).startswith('cuda')
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=0 if on_gpu else 2, pin_memory=on_gpu, drop_last=True)
    all_metrics = {}
    for seed_offset in range(cfg.num_seeds):
        seed = cfg.base_seed + seed_offset
        for variant in ['baseline', 'art', 'random']:
            model_dir = Path(cfg.output_dir) / f'{variant}_seed{seed}'
            model_path = model_dir / 'best_model.pt'
            if not model_path.exists():
                print(f'Skipping {variant} seed={seed} — no checkpoint found')
                continue
            print(f'\nEvaluating {variant} seed={seed}...')
            model = TransformerLM(cfg, variant=variant, seed=seed).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
            eranks = compute_layer_effective_ranks(model, val_loader, device)
            print(f"  Effective ranks: {[f'{v:.1f}' for v in eranks.values()]}")
            redundancy = compute_head_redundancy(model, val_loader, device)
            print(f"  Head redundancy: {[f'{v:.3f}' for v in redundancy.values()]}")
            contributions, base_ppl = compute_layer_contributions(model, val_loader, device)
            print(f'  Base PPL: {base_ppl:.2f}')
            print(f"  Layer contributions: {[f'{v:.2f}' for v in contributions.values()]}")
            key = f'{variant}_seed{seed}'
            all_metrics[key] = {'variant': variant, 'seed': seed, 'effective_ranks': eranks, 'head_redundancy': redundancy, 'layer_contributions': contributions, 'base_perplexity': base_ppl}
            del model
            torch.cuda.empty_cache()
    with open(Path(cfg.output_dir) / 'structural_metrics.json', 'w') as f:
        json.dump(all_metrics, f, indent=2, default=str)

def phase_bench(cfg: Config, device):
    power_mon = PowerMonitor(cfg.power_sample_interval)
    all_bench = {}
    for seed_offset in range(cfg.num_seeds):
        seed = cfg.base_seed + seed_offset
        for variant in ['baseline', 'art', 'random']:
            model_dir = Path(cfg.output_dir) / f'{variant}_seed{seed}'
            model_path = model_dir / 'best_model.pt'
            if not model_path.exists():
                continue
            print(f'\nBenchmarking {variant} seed={seed}...')
            model = TransformerLM(cfg, variant=variant, seed=seed).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
            model.half()
            results = benchmark_inference(model, device, batch_sizes=cfg.bench_batch_sizes, seq_lens=cfg.bench_seq_lens, warmup=cfg.bench_warmup_iters, measure=cfg.bench_measure_iters, label=f'{variant}_seed{seed}', power_monitor=power_mon)
            all_bench[f'{variant}_seed{seed}'] = results
            del model
            torch.cuda.empty_cache()
    with open(Path(cfg.output_dir) / 'inference_benchmarks.json', 'w') as f:
        json.dump(all_bench, f, indent=2)

def phase_quant(cfg: Config, device):
    _, val_tokens = load_wikitext103(cfg.data_dir, cfg.context_len)
    val_dataset = LMDataset(val_tokens, cfg.context_len)
    on_gpu = str(device).startswith('cuda')
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=0 if on_gpu else 2, pin_memory=on_gpu, drop_last=True)
    all_quant = {}
    for seed_offset in range(cfg.num_seeds):
        seed = cfg.base_seed + seed_offset
        for variant in ['baseline', 'art', 'random']:
            model_dir = Path(cfg.output_dir) / f'{variant}_seed{seed}'
            model_path = model_dir / 'best_model.pt'
            if not model_path.exists():
                continue
            print(f'\nQuantizing {variant} seed={seed}...')
            model = TransformerLM(cfg, variant=variant, seed=seed).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
            fp32_ppl = eval_perplexity(model, val_loader, device)
            print(f'  FP32 PPL: {fp32_ppl:.2f}')
            model_cpu = TransformerLM(cfg, variant=variant, seed=seed)
            model_cpu.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
            model_int8 = quantize_model_dynamic(model_cpu, torch.qint8)
            int8_ppl = eval_perplexity(model_int8, val_loader, 'cpu', max_batches=20)
            print(f'  INT8 PPL: {int8_ppl:.2f} (degradation: {int8_ppl - fp32_ppl:+.2f})')
            fp32_size = sum((p.numel() * p.element_size() for p in model.parameters())) / 1024 ** 2
            key = f'{variant}_seed{seed}'
            all_quant[key] = {'variant': variant, 'seed': seed, 'fp32_ppl': fp32_ppl, 'int8_ppl': int8_ppl, 'int8_degradation': int8_ppl - fp32_ppl, 'fp32_size_mb': fp32_size}
            del model, model_cpu, model_int8
            torch.cuda.empty_cache()
    with open(Path(cfg.output_dir) / 'quantization_results.json', 'w') as f:
        json.dump(all_quant, f, indent=2)
    print('\n' + '=' * 70)
    print('QUANTIZATION SUMMARY')
    print('=' * 70)
    for variant in ['baseline', 'art', 'random']:
        ppls = [v for k, v in all_quant.items() if k.startswith(variant)]
        if ppls:
            mean_deg = np.mean([p['int8_degradation'] for p in ppls])
            std_deg = np.std([p['int8_degradation'] for p in ppls])
            mean_fp32 = np.mean([p['fp32_ppl'] for p in ppls])
            print(f'  {variant:>10s}: FP32={mean_fp32:.2f}, INT8 degradation={mean_deg:+.2f} (±{std_deg:.2f})')

def main():
    parser = argparse.ArgumentParser(description='Anti-Resonant Transformer Experiment')
    parser.add_argument('--phase', type=str, default='all', choices=['train', 'eval', 'bench', 'quant', 'all'])
    parser.add_argument('--output_dir', type=str, default='./art_results')
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--total_steps', type=int, default=50000)
    parser.add_argument('--num_seeds', type=int, default=3)
    args = parser.parse_args()
    cfg = Config(output_dir=args.output_dir, data_dir=args.data_dir, batch_size=args.batch_size, total_steps=args.total_steps, num_seeds=args.num_seeds)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(cfg.output_dir) / 'config.json', 'w') as f:
        json.dump(asdict(cfg), f, indent=2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    if torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name()}')
        print(f'Memory: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB')
    print('\n' + '=' * 60)
    print('ARCHITECTURE COMPARISON')
    print('=' * 60)
    for variant in ['baseline', 'art', 'random']:
        m = TransformerLM(cfg, variant=variant, seed=cfg.base_seed)
        print(f'\n{variant.upper()} ({m.count_params():,} params):')
        for spec in m.layer_specs:
            dims_str = ','.join((str(d) for d in spec['head_dims']))
            print(f"  L{spec['layer']:2d}: FFN={spec['ffn_hidden']:4d} (r={spec['ffn_ratio']:.2f}), heads=[{dims_str}], res_scale={spec['residual_scale']:.3f}")
        del m
    n_runs = cfg.num_seeds * 3
    print(f"\n{'=' * 60}")
    print(f'PLAN: {n_runs} training runs × {cfg.total_steps} steps')
    print(f'Target: ~{n_runs * cfg.total_steps // 1000}K total steps')
    print(f"{'=' * 60}")
    phases = [args.phase] if args.phase != 'all' else ['train', 'eval', 'bench', 'quant']
    for phase in phases:
        print(f"\n{'#' * 60}")
        print(f'# PHASE: {phase.upper()}')
        print(f"{'#' * 60}")
        if phase == 'train':
            phase_train(cfg, device)
        elif phase == 'eval':
            phase_eval(cfg, device)
        elif phase == 'bench':
            phase_bench(cfg, device)
        elif phase == 'quant':
            phase_quant(cfg, device)
    print('\nDone. Results in:', cfg.output_dir)
if __name__ == '__main__':
    main()
