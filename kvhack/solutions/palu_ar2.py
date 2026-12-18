"""Offline Palu-inspired activation SVD with a causal, low-rank layer predictor.

One joint innovation code per token and stream. Inputs/outputs use Qwen3-8B's
36 layers, 8 KV heads, 128 channels and half-split RoPE. No token IDs on wire.
"""
import os

import torch


def rotate(x, inverse):
    # x: [layers, tokens, heads, channels], positions include the sink at zero.
    f = 1_000_000.0 ** (-torch.arange(0, 128, 2, device=x.device).float() / 128)
    theta = torch.arange(x.shape[1], device=x.device)[:, None, None] * f
    c, s = theta.cos(), theta.sin()
    if inverse:
        s = -s
    a, b = x.chunk(2, -1)
    return torch.cat((a * c - b * s, b * c + a * s), -1)


def stream(kv, kind):
    x = torch.stack([p[kind][0].transpose(0, 1) for p in kv]).float()
    if kind == 0:
        x = rotate(x, True)
    return x[:, 1:].flatten(2).contiguous()


def predict(history, pair):
    left, right = pair
    z = torch.cat((history[-2], history[-1]), -1) if left.shape[0] == 2048 else history[-1]
    return (z @ left.float()) @ right.float()


def synthesize(correction, predictors):
    """Use only previously reconstructed layers, including in the basis pass."""
    history = []
    for i, row in enumerate(correction.unbind(0)):
        history.append(row if i < 2 or not predictors else row + predict(history, predictors[i - 2]))
    return torch.stack(history)


def fit_pair(z, x, rank):
    # Reduced-rank ridge regression, singular directions in whitened coordinates.
    gram = z.T @ z
    gram.diagonal().add_(0.05 * gram.diagonal().mean())
    chol = torch.linalg.cholesky(gram)
    cross = torch.linalg.solve_triangular(chol, z.T @ x, upper=False)
    u, s, v = torch.svd_lowrank(cross, q=rank + 16, niter=2)
    left = torch.linalg.solve_triangular(chol.T, u[:, :rank], upper=True)
    right = s[:rank, None] * v[:, :rank].T
    return left.half(), right.half()


def decode_basis(asset):
    return asset["q"].float() * asset["step"]


def synthesis_rows(basis, predictors):
    # By linearity these are the columns of the full, closed-loop decoder.
    return synthesize(basis, predictors).transpose(0, 1).flatten(1)


def analysis_matrix(asset):
    d = synthesis_rows(decode_basis(asset), asset["pred"])
    return torch.linalg.solve(d @ d.T, d).T.contiguous()


def fit(x, lag, rank):
    """x is [layers, calibration_tokens, 1024] after removing RoPE and token 0."""
    mu = x.mean(1, keepdim=True)
    x = x - mu
    rms = x.unflatten(-1, (8, 128)).square().mean((1, 3)).sqrt().clamp_min(1e-5)
    scale = rms.repeat_interleave(128, -1)[:, None, :]
    x = x / scale
    residual = x.clone()
    predictors = []
    if lag:
        for i in range(2, len(x)):
            z = torch.cat(list(x[i-lag:i].unbind()), -1)
            pair = fit_pair(z, x[i], 64 if lag == 2 else 96)
            predictors.append(pair)
            residual[i] -= predict(x[:i], pair)
    # SVD on innovations across all layers, then choose coordinates that are
    # orthonormal in reconstructed KV space. This accounts for feedback at encode.
    flat = residual.transpose(0, 1).flatten(1)
    _, _, v = torch.svd_lowrank(flat, q=rank + 32, niter=2)
    b = v[:, :rank].T.reshape(rank, len(x), -1).transpose(0, 1)
    d = synthesis_rows(b, predictors)
    change = torch.linalg.solve_triangular(torch.linalg.cholesky(d @ d.T),
                                            torch.eye(rank, device=x.device), upper=False)
    flat = x.transpose(0, 1).flatten(1)
    codes = flat @ (change @ d).T
    _, axes = torch.linalg.eigh(codes.T @ codes)
    b = (axes.T @ change) @ b
    step = b.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 127
    asset = dict(mu=mu, scale=scale, pred=predictors, step=step,
                 q=(b / step).round().clamp(-127, 127).to(torch.int8))
    codes = flat @ analysis_matrix(asset)
    asset["std"] = codes.square().mean(0).sqrt().clamp_min(1e-5)
    return asset


def pack(z):
    norm = z.square().mean(1, keepdim=True).sqrt().clamp(1e-5, 65504).half()
    z = z / norm.float()
    ids = (z >= 0).byte() * 2 + (z.abs() >= 0.9816).byte()
    a, b, c, d = ids[:, 0::4], ids[:, 1::4], ids[:, 2::4], ids[:, 3::4]
    return (a | b << 2 | c << 4 | d << 6).contiguous(), norm


def unpack(wire):
    packed, norm = wire
    idx = torch.stack([(packed >> shift) & 3 for shift in (0, 2, 4, 6)], -1).flatten(1)
    levels = torch.tensor([-0.4528, -1.5104, 0.4528, 1.5104], device=packed.device)
    return levels[idx.long()] * norm.float()


class KVCompressor:
    def __init__(self, model, tokenizer, path=None):
        self.assets = torch.load(path or os.environ["KVH_AR_ASSET"], weights_only=True, map_location="cuda")
        self.analysis = None

    def compress(self, kv, queries, info):
        if self.analysis is None:
            self.analysis = [analysis_matrix(a) for a in self.assets]
        first = torch.stack([torch.stack([t[0, :, 0, :] for t in pair]) for pair in kv])
        codes = []
        for j, asset in enumerate(self.assets):
            x = (stream(kv, j) - asset["mu"]) / asset["scale"]
            z = x.transpose(0, 1).flatten(1) @ self.analysis[j]
            codes.append(pack(z / asset["std"]))
        return first, codes

    def decompress(self, obj):
        first, codes = obj
        out = []
        for j, asset in enumerate(self.assets):
            z = unpack(codes[j]) * asset["std"]
            x = synthesize(z @ decode_basis(asset), asset["pred"])
            x = x * asset["scale"] + asset["mu"]
            x = torch.cat((first[:, j, None].float(), x.unflatten(-1, (8, 128))), dim=1)
            if j == 0:
                x = rotate(x, False)
            out.append(x.to(first.dtype).transpose(1, 2).unsqueeze(1))
        return list(zip(*out))
