"""HAG-22 Moirai zero-shot inference: run with .venv-moirai/bin/python (commands in src/moirai/prep_write.py). Reads $TMPDIR/moirai/in.npz, writes out_{variant}_{phase}.npz.
Raw y_train context (same rule as Chronos), 2,048 h, horizon 168. exog: 20 known-future covariates
(weather, calendar flags, hour/day-of-week sin/cos) passed as feat_dynamic_real over context + horizon.
"""
import os, sys, json, time
from pathlib import Path
import numpy as np, torch
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

SEED, H, CTX, PS, NS, B = 42, 168, 2048, int(os.environ.get("MOIRAI_PATCH", 32)), 100, 4
LIMIT = int(os.environ.get("MOIRAI_LIMIT", 0))   # >0: smoke test on the first N origins
torch.manual_seed(SEED); np.random.seed(SEED)
WORK = Path(os.environ.get("TMPDIR", "/tmp")) / "moirai"
z = np.load(WORK / "in.npz"); y, cov = z["y"], z["cov"]
t0 = time.time(); module = MoiraiModule.from_pretrained(os.environ["MOIRAI_PATH"]); load_s = time.time() - t0
meta = {"patch_size": PS, "num_samples": NS, "load_s": load_s}
for variant in ("noexog", "exog"):
    k = cov.shape[1] if variant == "exog" else 0
    model = MoiraiForecast(module=module, prediction_length=H, context_length=CTX, patch_size=PS, num_samples=NS,
                           target_dim=1, feat_dynamic_real_dim=k, past_feat_dynamic_real_dim=0).eval()
    tot, n = 0.0, 0
    for phase in os.environ.get("MOIRAI_PHASES", "fall,test").split(","):
        pos, origins = z[f"pos_{phase}"], z[f"origins_{phase}"]
        if LIMIT: pos, origins = pos[:LIMIT], origins[:LIMIT]
        qs = []; t0 = time.time()
        for i in range(0, len(pos), B):
            p = pos[i:i + B]
            tgt = np.stack([y[q - CTX:q] for q in p])[..., None]
            obs = ~np.isnan(tgt); tgt = np.nan_to_num(tgt)
            kw = dict(past_target=torch.tensor(tgt), past_observed_target=torch.tensor(obs),
                      past_is_pad=torch.zeros(len(p), CTX, dtype=torch.bool))
            if k:
                f = np.stack([cov[q - CTX:q + H] for q in p])
                kw.update(feat_dynamic_real=torch.tensor(f), observed_feat_dynamic_real=torch.ones_like(torch.tensor(f), dtype=torch.bool))
            with torch.no_grad():
                s = model(**kw).numpy()          # [B, samples, H]
            qs.append(np.quantile(s, [0.1, 0.5, 0.9], axis=1).transpose(1, 2, 0))
        dt = time.time() - t0; tot += dt; n += len(pos)
        q = np.concatenate(qs); np.savez(WORK / f"out_{variant}_{phase}.npz", q=q, origins=origins)
        yt = np.stack([y[a:a + H] for a in pos]); mae = np.nanmean(np.abs(q[..., 1] - yt))
        print(f"Moirai/{variant}/{phase}: {len(pos)} origins, {dt/len(pos):.2f} s/origin, MAE vs y_train {mae:.2f}", flush=True)
    meta[variant] = {"infer_s_per_origin": tot / n, "n_cov": k}
(WORK / os.environ.get("MOIRAI_META", "meta.json")).write_text(json.dumps(meta))
