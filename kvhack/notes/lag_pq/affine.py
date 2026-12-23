import torch

from notes.lag_pq import distill, response, value


PROFILES = ("kv_gain", "kv_affine")


def _transform(decoded, gains, shift):
    result = []
    for i, pair in enumerate(decoded):
        layer = []
        for kind, x in enumerate(pair):
            y = x[0, :, 1:-64].float() * gains[i, kind, :, None, None]
            if kind == 1 and shift is not None:
                y = y + shift[i, :, None]
            layer.append(torch.cat((x[:, :, :1], y[None].to(x.dtype), x[:, :, -64:]), 2))
        result.append(tuple(layer))
    return result


def apply(decoded, code, name):
    if code is None:
        return decoded
    gains, bias = code
    layers = len(decoded)
    if (decoded[0][0].size(2) < 129 or not isinstance(gains, torch.Tensor)
            or gains.device.type != "cpu" or gains.shape != (layers, 2, 8) or gains.dtype != torch.float16
            or not ((gains >= .75) & (gains <= 1.25)).all()
            or (bias is not None) != (name == "kv_affine")):
        raise ValueError("invalid joint gains")
    shift = None
    if bias is not None:
        q, scales = bias
        if (not isinstance(q, torch.Tensor) or not isinstance(scales, torch.Tensor)
                or q.device.type != "cpu" or scales.device.type != "cpu"
                or q.dtype != torch.int8 or q.shape != (layers, 8, 128) or (q == -128).any()
                or scales.dtype != torch.float32 or scales.shape != (layers, 8, 1)
                or not (scales > 0).all() or not torch.isfinite(scales).all()):
            raise ValueError("invalid value shift")
        shift = value._restore(bias)
        if not torch.isfinite(shift.bfloat16()).all():
            raise ValueError("nonfinite value shift")
    return _transform(decoded, gains.cuda().float(), shift)


def _fit(model, decoded, ids, teacher, name):
    gains = torch.ones(len(decoded), 2, 8, device=ids.device)
    params = [gains]
    if name == "kv_affine":
        rms = torch.stack([v[0, :, 1:-64].float().square().mean((1, 2)).sqrt() for _, v in decoded])
        params.append(gains.new_zeros(len(decoded), 8, 128))
    for step in (.016, .016, .012, .012, .008, .008, .004, .004):
        with torch.enable_grad():
            for p in params:
                p.requires_grad_(True)
            shift = params[1] * rms[:, :, None] if len(params) == 2 else None
            trial = _transform(decoded, gains, shift)
            actual, _ = distill._log_probs(model, trial, ids, track_cache=True)
            loss = distill._kl(teacher, actual)
            gradients = torch.autograd.grad(loss, params)
        del trial, actual, loss
        for p, grad in zip(params, gradients, strict=True):
            if not torch.isfinite(grad).all():
                raise ValueError("nonfinite prefix gradient")
            p.sub_(step * grad.sign())
    bias = value._quantize(params[1] * rms[:, :, None]) if len(params) == 2 else None
    return gains.half().cpu(), bias


def factory(parent, name, cap, model=None):
    class Affine(parent):
        @torch.no_grad()
        def compress(self, kv, queries, info):
            body = super().compress(kv, queries, info)
            n = body[0][0]
            self.last_stats.update(accepted=False, fit=False, over_budget=False)
            if n < 129:
                return body, None
            decoded = super().decompress(body)
            fit_ids = distill._probes(info["input_ids"], "tail_kl")
            check_ids = distill._probes(info["input_ids"], "spread_kl")
            teacher = distill._log_probs(model, kv, fit_ids)[0]
            code = _fit(model, decoded, fit_ids, teacher, name)
            if response._size((body, code)) > cap * n:
                self.last_stats.update(over_budget=True)
                return body, None
            trial = apply(decoded, code, name)
            check = distill._log_probs(model, kv, check_ids)[0]

            def losses(cache):
                fit = distill._kl(teacher, distill._log_probs(model, cache, fit_ids)[0])
                test = distill._kl(check, distill._log_probs(model, cache, check_ids)[0])
                return float(fit), float(test)

            old_fit, old_check = losses(decoded)
            new_fit, new_check = losses(trial)
            accept = new_fit < old_fit and new_check < old_check
            self.last_stats.update(fit=True, accepted=accept, old_fit=old_fit, new_fit=new_fit,
                                   old_check=old_check, new_check=new_check)
            return body, code if accept else None

        def decompress(self, packet):
            body, code = packet
            return apply(super().decompress(body), code, name)

    return Affine


def check():
    x = torch.ones(1, 8, 129, 128, device="cuda", dtype=torch.bfloat16)
    cache = [(x, 2 * x)]
    gains = torch.ones(1, 2, 8, dtype=torch.float16)
    gains[0, 0, 0], gains[0, 1, 1] = .875, 1.125
    bias = value._quantize(torch.full((1, 8, 128), .25, device="cuda"))
    for name in PROFILES:
        k, v = apply(cache, (gains, bias if name == "kv_affine" else None), name)[0]
        for actual, original in zip((k, v), cache[0], strict=True):
            assert torch.equal(actual[:, :, :1], original[:, :, :1])
            assert torch.equal(actual[:, :, -64:], original[:, :, -64:])
        assert (k[0, 0, 1:-64] == .875).all() and (k[0, 1:, 1:-64] == 1).all()
        assert (v[0, 1, 1:-64] == (2.5 if name == "kv_affine" else 2.25)).all()
    for bad in ((gains * 0, bias), (gains.float(), bias), (gains, None),
                (gains, (bias[0], bias[1] * 0)), (gains, (bias[0][:, :, 1:], bias[1]))):
        try:
            apply(cache, bad, "kv_affine")
        except ValueError:
            continue
        raise AssertionError("invalid affine packet accepted")
