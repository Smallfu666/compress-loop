import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solutions"))

from solutions import r1b574_probe as probe  # noqa: E402


def test_measure_uses_compact_decoded_positions():
    n, d = 160, 3
    original_k = torch.arange(n * d, dtype=torch.float32).view(1, 1, n, d) + 1
    original_v = -original_k
    mask = torch.zeros(1, 1, n - 4, dtype=torch.bool)
    mask[0, 0, [1, 136, 155]] = True
    positions = torch.cat([torch.arange(4), 4 + mask[0, 0].nonzero().flatten()])
    decoded_k = torch.zeros_like(original_k)
    decoded_v = torch.zeros_like(original_v)
    decoded_k[0, 0, :positions.numel()] = 0.5 * original_k[0, 0, positions]
    decoded_v[0, 0, :positions.numel()] = 0.5 * original_v[0, 0, positions]
    prefix_mask = torch.arange(n) < positions.numel()
    result = probe.measure([(original_k, original_v)],
                           [(decoded_k, decoded_v, prefix_mask[None])], mask)
    for kind in ("K", "V"):
        for part in ("all", "body", "tail", "sink"):
            assert result[kind][part]["relative_mse"] == pytest.approx(0.25)
        assert result[kind]["body"]["rows"] == 1
        assert result[kind]["tail"]["rows"] == 2
        assert result[kind]["sink"]["rows"] == 4
