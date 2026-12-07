"""Chronos-2, TimesFM 2.5 and Timestral (also fine-tuned, ``_ft``) via upstream; each graph
replays upstream for one window. Registers where its package imports (``.venv-zoo``, and
``.venv-zoo-export`` for export). Blind: Chronos-2 and Timestral
read past doses only, TimesFM glucose only. Given: zone doses are known-future covariates.
"""
from __future__ import annotations

import importlib.util
import io
import os
import time

import numpy as np
import torch
from torch import nn

from config import QUANTILE_LEVELS
from zoo.classical import Forecaster
from zoo.windows import ZONE, Windows

CTX = 288
CHRONOS2_REPO = 'amazon/chronos-2'
TIMESFM_REPO = 'google/timesfm-2.5-200m-pytorch'
CHRONOS2_BATCH = 256
TIMESFM_BATCH = 256
XREG_CHUNK = 256  # XReg fits one ridge per call, so a call never spans more than one chunk
TIMESTRAL_REVISIONS = {
    '5M': 'bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f',
    '28M': '49b26409ac87b5935539a5d8ffe7f397b720db47',
    '123M': '5a147287addda85f6acd8da3fb8858fe9af7e8f7',
    '209M': '9874d252ab0aae16f7f7c999f98f98d6ad7d8365',
}
TIMESTRAL_BATCH = 256
TIMESTRAL_TRAIN_BATCH = 64
TIMESTRAL_MICRO = 4  # windows per backward; 209M holds ~0.15 GB of activations per window


class Chronos2(Forecaster):
    """Ansari et al. 2025; median of the 21-quantile head."""
    name = 'chronos2'
    ctx = CTX

    def __init__(self) -> None:
        self._pipe = None

    def _pipeline(self):
        if self._pipe is None:
            from chronos import Chronos2Pipeline
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            self._pipe = Chronos2Pipeline.from_pretrained(CHRONOS2_REPO, device_map=dev)
        return self._pipe

    def predict(self, w: Windows) -> np.ndarray:
        if not len(w):
            return np.empty((0, ZONE))
        pipe, c = self._pipeline(), self.ctx
        inputs = []
        for bg, ins, carb in zip(w.bg, w.insulin, w.carb):
            d = {'target': bg, 'past_covariates': {'insulin': ins[:c], 'carb': carb[:c]}}
            if not self.causal:
                d['future_covariates'] = {'insulin': ins[c:], 'carb': carb[c:]}
            inputs.append(d)
        out = pipe.predict(inputs, prediction_length=ZONE, batch_size=CHRONOS2_BATCH)
        mid = list(pipe.quantiles).index(0.5)
        return np.stack([o[0, mid].float().cpu().numpy() for o in out]).astype(np.float64)

    def graph(self) -> nn.Module:
        return _Chronos2Graph(self._pipeline(), self.ctx, self.causal)


class _Chronos2Graph(nn.Module):
    """Upstream ``forward`` for one window: rows bg, carb, insulin (the pipeline sorts covariate
    names), every value observed, so masks are constants and the NaN checks drop out."""

    def __init__(self, pipe, ctx: int, causal: bool) -> None:
        super().__init__()
        self.model, self.ctx, self.causal = pipe.model, ctx, causal
        c = pipe.model.chronos_config
        self.out_ps, self.mid = c.output_patch_size, list(pipe.quantiles).index(0.5)
        self.n_out = -(-ZONE // self.out_ps)
        assert self.n_out <= pipe.max_output_patches and ctx <= c.context_length
        assert ctx % c.input_patch_size == 0
        fmask = torch.zeros(3, self.n_out * self.out_ps)
        if not causal:
            fmask[1:, :ZONE] = 1.0
        self.register_buffer('fmask', fmask)
        self.register_buffer('group_ids', torch.zeros(3, dtype=torch.long))

    def forward(self, bg: torch.Tensor, ins: torch.Tensor, carb: torch.Tensor) -> torch.Tensor:
        m, ctx, n_out = self.model, self.ctx, self.n_out
        context = torch.cat([bg, carb[:, :ctx], ins[:, :ctx]], 0)
        patched, attn, loc_scale = m._prepare_patched_context(context, torch.ones_like(context))
        n_ctx = attn.shape[-1]
        embeds = m.input_patch_embedding(patched)
        if m.chronos_config.use_reg_token:
            reg = m.shared(torch.full((3, 1), m.config.reg_token_id, dtype=torch.long))
            embeds = torch.cat([embeds, reg], dim=-2)
            attn = torch.cat([attn.to(m.dtype), torch.ones(3, 1, dtype=m.dtype)], dim=-1)
        fut = torch.zeros(3, n_out * self.out_ps, dtype=bg.dtype)
        if not self.causal:
            cov = torch.cat([carb[:, ctx:], ins[:, ctx:]], 0)
            fut = torch.cat([fut[:1], torch.cat([cov, fut[1:, ZONE:]], 1)], 0)
        fut, _ = m.instance_norm(fut, loc_scale)
        fut = torch.where(self.fmask > 0.0, fut.to(m.dtype), 0.0)
        p = self.out_ps
        t_enc = (torch.arange(n_out * p, dtype=torch.float32)
                 / float(m.chronos_config.time_encoding_scale)).to(m.dtype)
        future = torch.cat([t_enc.reshape(1, n_out, p).expand(3, n_out, p),
                            fut.reshape(3, n_out, p), self.fmask.reshape(3, n_out, p).to(m.dtype)], dim=-1)
        embeds = torch.cat([embeds, m.input_patch_embedding(future)], dim=-2)
        attn = torch.cat([attn.to(m.dtype), torch.ones(3, n_out, dtype=m.dtype)], dim=-1)
        hidden = m.encoder(attention_mask=attn, inputs_embeds=embeds, group_ids=self.group_ids)[0]
        assert hidden.shape[1] == n_ctx + int(m.chronos_config.use_reg_token) + n_out
        q = m.output_patch_embedding(hidden[:1, -n_out:])
        q = q.reshape(1, n_out, m.num_quantiles, p).permute(0, 2, 1, 3).reshape(1, -1)
        loc, scale = loc_scale
        q = m.instance_norm.inverse(q, (loc[:1], scale[:1])).reshape(1, m.num_quantiles, n_out * p)
        return q[:, self.mid, :ZONE]


class TimesFM25(Forecaster):
    """Das et al. 2024, v2.5 200M; given track adds insulin and carbs through in-context XReg."""
    name = 'timesfm25'
    ctx = CTX

    def __init__(self) -> None:
        self._model = None

    def _net(self):
        if self._model is None:
            os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
            import timesfm
            m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(TIMESFM_REPO)
            m.compile(timesfm.ForecastConfig(
                max_context=CTX, max_horizon=32, normalize_inputs=True,
                use_continuous_quantile_head=True, fix_quantile_crossing=True,
                per_core_batch_size=TIMESFM_BATCH, return_backcast=True))
            self._model = m
        return self._model

    def predict(self, w: Windows, chunk: int = XREG_CHUNK) -> np.ndarray:
        if not len(w):
            return np.empty((0, ZONE))
        m = self._net()
        if self.causal:
            point, _ = m.forecast(horizon=ZONE, inputs=list(w.bg))
            return np.asarray(point, np.float64)[:, -ZONE:]
        if chunk > 1:
            # A pooled ridge is fitted on later windows' contexts, which hold this window's zone.
            return self.predict_on_device(w)
        out = []
        for s in range(0, len(w), chunk):
            sl = slice(s, s + chunk)
            o, _ = m.forecast_with_covariates(
                inputs=list(w.bg[sl]),
                dynamic_numerical_covariates={'insulin': list(w.insulin[sl]),
                                              'carb': list(w.carb[sl])},
                xreg_mode='xreg + timesfm', force_on_cpu=True)
            out += [np.asarray(a, np.float64)[-ZONE:] for a in o]
        return np.stack(out)

    def predict_on_device(self, w: Windows) -> np.ndarray:
        """``predict(w, chunk=1)``: one XReg ridge per window, one batched residual forecast."""
        if self.causal or not len(w):
            return self.predict(w)
        from timesfm.utils.xreg_lib import _TOL
        m, ctx = self._net(), self.ctx
        y = w.bg.astype(np.float64)
        y_mu, y_sd = y.mean(1, keepdims=True), y.std(1, keepdims=True)
        y_sd = np.where(y_sd > _TOL, y_sd, 1.0)
        y = (y - y_mu) / y_sd
        cov = np.stack([w.carb, w.insulin], -1)[:, :ctx + ZONE].astype(np.float64)
        x_mu, x_sd = cov[:, :ctx].mean(1, keepdims=True), cov[:, :ctx].std(1, keepdims=True)
        x_sd = np.where(x_sd > _TOL, x_sd, 1.0)
        x = np.concatenate([np.ones(cov.shape[:2] + (1,)), (cov - x_mu) / x_sd], -1)
        xt = x[:, :ctx]
        rtol = 10 * 4 * float(np.finfo(np.float32).eps)  # jax pinv on the 4-column pad
        gram = np.linalg.pinv(np.einsum('nti,ntj->nij', xt, xt), rcond=rtol, hermitian=True)
        beta = np.einsum('nij,nj->ni', gram, np.einsum('nti,nt->ni', xt, y))
        fit = np.einsum('nti,ni->nt', x, beta)
        h = m.forecast_config.max_horizon
        point, _ = m.forecast(horizon=h, inputs=list(y - fit[:, :ctx]))
        out = np.asarray(point, np.float64)[:, -h:][:, :ZONE] + fit[:, ctx:ctx + ZONE]
        return out * y_sd + y_mu

    def graph(self) -> nn.Module:
        return _TimesFMGraph(self._net(), self.ctx, self.causal)


def _pinv_sym3(a: torch.Tensor, rtol: float, sweeps: int = 10) -> torch.Tensor:
    """Pseudo-inverse of a symmetric 3x3 by cyclic Jacobi, as ``pinv(hermitian=True)``."""
    v = torch.eye(3, dtype=a.dtype)
    for _ in range(sweeps):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            theta = 0.5 * torch.atan2(2 * a[p, q], a[q, q] - a[p, p])
            c, s = torch.cos(theta), torch.sin(theta)
            r = [[torch.ones_like(c) if i == j else torch.zeros_like(c) for j in range(3)] for i in range(3)]
            r[p][p], r[q][q], r[p][q], r[q][p] = c, c, s, -s
            j = torch.stack([torch.stack(row) for row in r])
            a = j.T @ a @ j
            v = v @ j
    e = torch.diagonal(a)
    keep = e.abs() > rtol * e.abs().max()
    inv = torch.where(keep, 1.0 / torch.where(keep, e, torch.ones_like(e)), torch.zeros_like(e))
    return (v * inv) @ v.T


class _TimesFMGraph(nn.Module):
    """``predict`` for one window; the given track refits XReg on that window's context."""

    def __init__(self, tfm, ctx: int, causal: bool) -> None:
        super().__init__()
        from timesfm.utils.xreg_lib import _TOL
        m, fc = tfm.model, tfm.forecast_config
        assert fc.max_context == ctx and (fc.max_horizon - 1) // m.o == 0 and ctx % m.p == 0
        assert fc.normalize_inputs and fc.force_flip_invariance and fc.infer_is_positive
        self.model, self.ctx, self.causal, self.tol = m, ctx, causal, float(_TOL)
        self.rtol = 10 * 4 * float(np.finfo(np.float32).eps)  # jax pinv on the 4-column pad

    def _decode(self, x: torch.Tensor) -> torch.Tensor:
        """Upstream ``decode`` prefill on an unmasked window; (1, o) median."""
        from timesfm.torch.util import revin, update_running_stats
        m = self.model
        patched = x.reshape(1, -1, m.p)
        masks = torch.zeros_like(patched, dtype=torch.bool)
        n = mu = sigma = torch.zeros(1, dtype=x.dtype)
        mus, sigmas = [], []
        for i in range(patched.shape[1]):
            (n, mu, sigma), _ = update_running_stats(n, mu, sigma, patched[:, i], masks[:, i])
            mus.append(mu)
            sigmas.append(sigma)
        mu, sigma = torch.stack(mus, 1), torch.stack(sigmas, 1)
        normed = torch.where(masks, 0.0, revin(patched, mu, sigma, reverse=False))
        (_, _, out, _), _ = m(normed, masks, None)
        out = revin(out, mu, sigma, reverse=True).reshape(1, -1, m.o, m.q)
        return out[:, -1, :, 5]

    def _forecast(self, x: torch.Tensor) -> torch.Tensor:
        from timesfm.torch.util import revin
        positive = (x >= 0).all(-1, keepdim=True)
        mu, sigma = x.mean(-1, keepdim=True), x.std(-1, keepdim=True)
        z = revin(x, mu, sigma, reverse=False)
        med = (self._decode(z) - self._decode(-z)) / 2
        med = revin(med[:, :ZONE], mu, sigma, reverse=True)
        return torch.where(positive, med.clamp_min(0.0), med)

    def _std(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        s = x.std(dim, keepdim=True, unbiased=False)
        return torch.where(s > self.tol, s, torch.ones_like(s))

    def forward(self, bg: torch.Tensor, ins: torch.Tensor, carb: torch.Tensor) -> torch.Tensor:
        if self.causal:
            return self._forecast(bg)
        ctx = self.ctx
        y_mu, y_sd = bg.mean(-1, keepdim=True), self._std(bg, -1)
        y = (bg - y_mu) / y_sd
        cov = torch.cat([carb, ins], 0).T
        x_mu, x_sd = cov[:ctx].mean(0, keepdim=True), self._std(cov[:ctx], 0)
        x = torch.cat([torch.ones(cov.shape[0], 1, dtype=bg.dtype), (cov - x_mu) / x_sd], 1)
        x_tr = x[:ctx]
        beta = _pinv_sym3(x_tr.T @ x_tr, self.rtol) @ (x_tr.T @ y[0])
        fit = x @ beta
        out = self._forecast((y[0] - fit[:ctx])[None]) + fit[ctx:ctx + ZONE][None]
        return out * y_sd + y_mu


class Timestral(Forecaster):
    """Mistral AI 2026; 21-quantile head, upstream two-pass symmetric average.

    ``finetune`` trains every weight on that average's pinball loss in mg/dL, as Chronos-Bolt is
    trained; the best epoch on the validation windows is kept, zero-shot if none beats it.
    """
    ctx = CTX
    size = ''
    finetune = False

    def __init__(self, epochs: int = 1, batch: int = TIMESTRAL_TRAIN_BATCH, lr: float = 1e-5,
                 weight_decay: float = 0.0, seed: int = 0) -> None:
        self._fc = None
        self.epochs, self.batch, self.lr = epochs, batch, lr
        self.weight_decay, self.seed = weight_decay, seed

    def _forecaster(self):
        if self._fc is None:
            from timestral import TimestralForecaster
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            self._fc = TimestralForecaster.from_pretrained(
                f'mistralai/Timestral-{self.size}', device=dev,
                revision=TIMESTRAL_REVISIONS[self.size])
        return self._fc

    def _covariates(self, w: Windows, sl) -> dict[str, np.ndarray]:
        doses = np.stack([w.insulin[sl], w.carb[sl]], axis=1)
        return ({'past_covariates': doses[..., :self.ctx]} if self.causal
                else {'known_covariates': doses})

    def predict_quantiles(self, w: Windows) -> np.ndarray:
        """(N, ZONE, len(QUANTILE_LEVELS)) mg/dL, through upstream ``forecast``."""
        if not len(w):
            return np.empty((0, ZONE, len(QUANTILE_LEVELS)))
        fc = self._forecaster()
        pick = [fc.quantile_levels.index(q) for q in QUANTILE_LEVELS]
        out = []
        for s in range(0, len(w), TIMESTRAL_BATCH):
            sl = slice(s, s + TIMESTRAL_BATCH)
            f = fc.forecast(w.bg[sl], prediction_length=ZONE, symmetric_averaging=True,
                            **self._covariates(w, sl))
            out.append(f.quantiles[:, 0][..., pick].float().cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def predict(self, w: Windows) -> np.ndarray:
        return self.predict_quantiles(w)[..., QUANTILE_LEVELS.index(0.5)]

    def _quantiles(self, bg: np.ndarray, cov: dict[str, np.ndarray]) -> torch.Tensor:
        """(B, ZONE, 21) with grad: ``forecast`` minus its no-op cap and non-negative clip."""
        fc = self._forecaster()
        ps = fc.patch_size
        assert ZONE <= ps * fc.per_shot_horizon_patches, 'one decode block, so no refine pass'
        dev = fc.device
        x = torch.as_tensor(bg, dtype=torch.float32, device=dev)[:, None]
        cv = {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in cov.items()}

        def one(sign: float) -> torch.Tensor:
            rows, mask, roles, kf, kfm, n_tgt = fc._assemble_rows(
                sign * x, torch.ones_like(x, dtype=torch.bool), ZONE,
                *(sign * cv[k] if k in cv else None for k in ('past_covariates', 'known_covariates')))
            b, v, t = rows.shape
            q = fc.model.predict_block(rows.reshape(b * v, t), mask.reshape(b * v, t),
                                       torch.arange(b, device=dev).repeat_interleave(v),
                                       -(-ZONE // ps), roles, kf, kfm)
            return q.reshape(b, v, -1, q.shape[-1])[:, :n_tgt][:, 0, :ZONE]

        return 0.5 * (one(1.0) + (-one(-1.0)).flip(-1))

    def _loss(self, w: Windows, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(pinball, median error at measured steps) over windows ``idx``."""
        from zoo.chronos import pinball
        fc = self._forecaster()
        q = self._quantiles(w.bg[idx], self._covariates(w, idx))
        y = torch.as_tensor(w.target[idx], dtype=torch.float32, device=fc.device)
        levels = torch.tensor(fc.quantile_levels, device=fc.device)
        err = q[..., fc.median_index] - y
        return pinball(q.transpose(1, 2), y, levels), err[torch.isfinite(err)]

    def _val(self, w: Windows) -> tuple[float, float]:
        model = self._forecaster().model
        model.eval()
        tot = sq = n = 0.0
        with torch.no_grad():
            for s in range(0, len(w), TIMESTRAL_BATCH):
                idx = np.arange(s, min(s + TIMESTRAL_BATCH, len(w)))
                loss, err = self._loss(w, idx)
                tot += float(loss) * len(idx)
                sq += float((err ** 2).sum())
                n += err.numel()
        return tot / max(len(w), 1), (sq / max(n, 1.0)) ** 0.5

    def fit(self, w: Windows, val: Windows | None = None) -> None:
        if not self.finetune:
            return
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        model = self._forecaster().model
        tr = np.arange(len(w))
        has_val = val is not None and len(val) > 0
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = max(self.epochs * (-(-len(tr) // self.batch)), 1)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: max(1.0 - i / steps, 0.0))
        best, best_state = float('inf'), None
        if has_val:
            best, rmse = self._val(val)
            best_state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
            print(f'  zero-shot val pinball {best:.4f}  median rmse {rmse:.2f} mg/dL', flush=True)
        for ep in range(self.epochs):
            model.train()
            t = time.time()
            tr = rng.permutation(tr)
            for s in range(0, len(tr), self.batch):
                idx = np.sort(tr[s:s + self.batch])
                opt.zero_grad(set_to_none=True)
                for m in range(0, len(idx), TIMESTRAL_MICRO):
                    part = idx[m:m + TIMESTRAL_MICRO]
                    loss, _ = self._loss(w, part)
                    (loss * (len(part) / len(idx))).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            if not has_val:
                print(f'  epoch {ep + 1}/{self.epochs}  ({time.time() - t:.0f} s)', flush=True)
                continue
            v, rmse = self._val(val)
            print(f'  epoch {ep + 1}/{self.epochs}  val pinball {v:.4f}  median rmse '
                  f'{rmse:.2f} mg/dL  ({time.time() - t:.0f} s)', flush=True)
            if v < best:
                best = v
                best_state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()

    def state(self) -> dict[str, np.ndarray]:
        if not self.finetune:
            return {}
        buf = io.BytesIO()
        torch.save(self._forecaster().model.state_dict(), buf)
        return {'state_dict': np.frombuffer(buf.getvalue(), dtype=np.uint8)}

    def load(self, state: dict[str, np.ndarray]) -> None:
        if 'state_dict' in state:
            model = self._forecaster().model
            model.load_state_dict(torch.load(io.BytesIO(state['state_dict'].tobytes()),
                                             map_location=self._forecaster().device))
            model.eval()

    def graph(self) -> nn.Module:
        return _TimestralGraph(self._forecaster(), self.ctx, self.causal)


class _TimestralGraph(nn.Module):
    """``predict`` at fixed shapes: every input is observed, so the masks are constants."""

    def __init__(self, fc, ctx: int, causal: bool) -> None:
        super().__init__()
        from timestral.model import ROLE_KNOWN_COV, ROLE_PAST_COV, ROLE_TARGET
        ps = fc.patch_size
        assert ZONE <= ps, 'one horizon patch, so no refine pass and no feedback'
        assert ctx % ps == 0 and ctx <= fc.max_context
        self.model, self.ctx, self.causal, self.ps = fc.model, ctx, causal, ps
        self.median, self.cap_k = fc.median_index, fc.quantile_real_cap_k
        self.n = ctx // ps + 1
        cov_role = ROLE_PAST_COV if causal else ROLE_KNOWN_COV
        obs = torch.zeros(3, ctx + ps, dtype=torch.bool)
        obs[:, :ctx] = True
        if not causal:
            obs[1:, ctx:ctx + ZONE] = True
        self.register_buffer('observed', obs)
        self.register_buffer('known_rows', torch.tensor([False, not causal, not causal]))
        roles = [ROLE_TARGET, cov_role, cov_role]
        got = {}
        run = fc.model._run_two_stream

        def grab(x_enc, x_dec, time_mask, variate_mask, positions):
            got.update(time_mask=time_mask, variate_mask=variate_mask, positions=positions)
            return run(x_enc, x_dec, time_mask, variate_mask, positions)

        fc.model._run_two_stream = grab
        try:
            doses = np.zeros((1, 2, ctx + ZONE), np.float32)
            cov = {'past_covariates': doses[..., :ctx]} if causal else {'known_covariates': doses}
            fc.forecast(np.full((1, ctx), 120.0, np.float32), prediction_length=ZONE,
                        symmetric_averaging=False, **cov)
        finally:
            del fc.model._run_two_stream
        assert roles[0] == ROLE_TARGET and len(got) == 3
        self.register_buffer('time_mask', got['time_mask'])
        self.register_buffer('positions', got['positions'])
        self.variate_mask = got['variate_mask']

    def _known_scaling(self, x, scaled, loc, scale):
        """Upstream ``_known_cov_scaling`` without its data-dependent early return."""
        from timestral.scaler import apply_affine_asinh_masked, instance_norm_stats
        c = self.model.config
        loc_c, scale_c, binary = instance_norm_stats(x, self.observed, minimum_scale=c.minimum_scale)
        known = apply_affine_asinh_masked(x, loc_c, scale_c, self.observed, use_asinh=False)
        if c.use_asinh:
            known = torch.where(self.observed & ~binary, known.asinh(), known)
        sel = self.known_rows[:, None]
        return torch.where(sel, known, scaled), torch.where(sel, loc_c, loc), torch.where(sel, scale_c, scale)

    def _one(self, s: float, bg, ins, carb) -> torch.Tensor:
        from timestral.scaler import causal_patch_loc_scale, denormalize_quantiles
        m, c, ctx, ps, n = self.model, self.model.config, self.ctx, self.ps, self.n
        doses = torch.cat([ins, carb], 0) * s
        fut = torch.zeros(3, ps, dtype=bg.dtype)
        if not self.causal:
            fut = torch.cat([fut[:1], torch.cat([doses[:, ctx:], fut[1:, ZONE:]], 1)], 0)
        x = torch.cat([torch.cat([bg * s, doses[:, :ctx]], 0), fut], 1)
        scaled, loc, scale = m.scale(x, self.observed)
        if not self.causal:
            scaled, loc, scale = self._known_scaling(x, scaled, loc, scale)
        enc = m.representation(scaled, self.observed)
        dec = m.representation.forecast_tokens(3, n)
        preds = m._run_two_stream(enc, dec, self.time_mask, self.variate_mask, self.positions)
        preds = preds.unflatten(1, (n, ps))[:1, n - 1]
        a_loc = loc[:1, (n - 2) * ps:(n - 2) * ps + 1]
        a_scale = scale[:1, (n - 2) * ps:(n - 2) * ps + 1]
        q = denormalize_quantiles(preds, a_loc.unsqueeze(-1), a_scale.unsqueeze(-1), c.use_asinh)[:, :ZONE]
        if self.cap_k > 0:
            t = bg * s
            _, sc = causal_patch_loc_scale(t[:, None], self.observed[:1, None, :ctx], ps, c.minimum_scale,
                                           c.stabilize_with_global)
            band = sc[:, 0, -1:] * self.cap_k
            lo = (t.amin(-1, keepdim=True) - band).unsqueeze(-1)
            hi = (t.amax(-1, keepdim=True) + band).unsqueeze(-1)
            q = torch.maximum(torch.minimum(q, hi), lo)
        return q

    def forward(self, bg: torch.Tensor, ins: torch.Tensor, carb: torch.Tensor) -> torch.Tensor:
        q = 0.5 * (self._one(1.0, bg, ins, carb) + (-self._one(-1.0, bg, ins, carb)).flip(-1))
        q = torch.where((bg >= 0).all(-1)[:, None, None], q.clamp_min(0), q)
        return q[..., self.median]


def _timestral(size: str, finetune: bool = False) -> type[Timestral]:
    suffix = '_ft' if finetune else ''
    return type(f'Timestral{size}{suffix.upper()}', (Timestral,),
                {'name': f'timestral_{size.lower()}{suffix}', 'size': size, 'finetune': finetune})


MODELS = {k: v for k, v, pkg in (('chronos2', Chronos2, 'chronos'),
                                  ('timesfm25', TimesFM25, 'timesfm'),
                                  *((f'timestral_{z.lower()}{"_ft" * ft}', _timestral(z, ft),
                                     'timestral')
                                    for z in TIMESTRAL_REVISIONS for ft in (False, True)))
          if importlib.util.find_spec(pkg) is not None}
