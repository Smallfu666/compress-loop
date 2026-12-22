import torch


GRID = (1., .90, .95, 1.05, 1.10, 1.15, 1.20)


@torch.no_grad()
def fit(truth, decoded, queries):
    n = truth[0][0].size(2)
    stop = n - 256
    if stop < 2:
        return torch.ones(len(truth), 8, dtype=torch.float16)
    grid = torch.tensor(GRID, dtype=torch.float16, device=truth[0][0].device)
    losses = []
    for (original, _), (received, _), query in zip(truth, decoded, queries, strict=True):
        if (original.shape != (1, 8, n, 128) or received.shape != original.shape
                or query.ndim != 4 or query.shape[:2] != (1, 32)
                or query.size(2) < 64 or query.size(3) != 128):
            raise ValueError("invalid probe shapes")
        q = query[0, :, -64:].reshape(8, 256, 128).float() * (128 ** -.5)
        p = (q @ original[0, :, :stop].float().mT).softmax(-1)
        logits = q @ received[0, :, :stop].float().mT
        scaled = grid.float()[:, None, None, None] * logits
        scaled[..., 0] = logits[..., 0]
        loss = scaled.logsumexp(-1) - (scaled * p).sum(-1)
        losses.append(loss.view(len(grid), 8, 4, 64).mean(2))
    loss = torch.stack(losses)
    if not torch.isfinite(loss).all():
        raise ValueError("nonfinite probe loss")
    choice = loss[..., :48].mean(-1).argmin(1)
    valid = loss[..., 48:].mean(-1)
    better = valid.gather(1, choice[:, None]).squeeze(1) < valid[:, 0]
    return grid[torch.where(better, choice, 0)].cpu()


@torch.no_grad()
def apply(decoded, gains):
    if (gains.shape != (len(decoded), 8) or gains.dtype != torch.float16
            or not (gains[..., None] == gains.new_tensor(GRID)).any(-1).all()):
        raise ValueError("invalid probe gains")
    scales = gains.to(device=decoded[0][0].device, dtype=torch.float32)
    for (k, _), scale in zip(decoded, scales, strict=True):
        k[0, :, 1:].mul_(scale[:, None, None])
    return decoded


def check():
    k = torch.zeros(1, 8, 259, 128, device="cuda", dtype=torch.bfloat16)
    k[:, :, 0, 0] = .25
    k[:, :, 1, 0] = 1
    k[:, :, 2, 0] = -1
    target = k.clone()
    target[:, :, 1:].mul_(1.2)
    q = torch.zeros(1, 32, 64, 128, dtype=k.dtype, device=k.device)
    q[..., 0] = 10
    q[:, 16:, 48:, 0] = 0
    v = k.clone()
    gains = fit([(target, v)], [(k, v)], [q])
    assert torch.equal(gains, torch.tensor([[1.2] * 4 + [1.] * 4], dtype=torch.float16))
    restored = apply([(k.clone(), v.clone())], gains)[0]
    assert torch.equal(restored[0][:, :4], target[:, :4])
    assert torch.equal(restored[0][:, 4:], k[:, 4:]) and torch.equal(restored[1], v)
