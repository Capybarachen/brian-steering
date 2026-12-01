"""Round 7 (Evelyn's experiment 2): Concept-Sliders overfit audit for a background-blur LoRA slider in SD 1.5.
Brian Chen with Claude (AI), Dec 2026. Plan and code written by Claude from Evelyn's outline; run by Brian.

Question. Rounds 1-6 were training-free and could not reach the requested ~3 px background blur while keeping the
scene. Before spending effort on a trained method, check the simplest trained one end to end on a tiny set it
should be able to memorise. If it cannot even overfit, the pipeline (pairs, objective, injection) is the problem,
not generalisation. Evelyn's outline: 4-8 aligned pairs, audit the pairs, confirm gradients, overfit, evaluate on
the training scenes, through the full sampling pipeline, and on unseen scenes; include a whole-image blur target.

Pairs. Our own train5 references (gsteer5: 24 prompts, seeds 401-424, SD 1.5 plain CFG, never scored in any
earlier round). Sharp = the reference. Targets:
  bg    = background disk-blurred r 4 px, subject kept, 2 px feathered seam (gsteer5.make_pair)
  whole = whole image disk-blurred r 4 px (control: is a localized blur harder to learn than a global one?)
Seen = first 6 eligible train5 cases (training); unseen = next 6 eligible train5 cases; plus the 10 dev cases.

Slider. LoRA (rank 4, alpha 1, fp32) on every transformer block of the UNet: attn1/attn2 to_q to_k to_v to_out,
ff.net.0.proj, ff.net.2 (160 linear layers). Up weights start at zero, so scale has no effect before training.
Objective (Concept Sliders image slider): pair i, t ~ U{0..999}, shared noise e,
  loss = |eps_theta(+1)(x_t^target, t, c_i) - e|^2 + |eps_theta(-1)(x_t^sharp, t, c_i) - e|^2
AdamW lr 3e-4, 2500 steps, batch 1, GradScaler. One slider per target (bg, whole), trained from the same init.

Audits.
  A pairs   : sheet sharp|bg|whole; target blur measured in pixels and again after a VAE round trip
              (does the latent still carry the blur? rounds 5-6 suggested pixel blur and latent change are coupled)
  B grads   : gradient norm on LoRA up weights after step 1 > 0; weight change at the end
  C fit     : fixed set (6 pairs x 5 t x 1 noise). pref = [L(+1,sharp) - L(+1,target)] - [L(0,sharp) - L(0,target)];
              > 0 means the +1 slider predicts the target better than the sharp image. Logged every 500 steps.
  D one-step: x0 predicted from the noised SHARP latent at t in {250, 500, 750}, scale +1 vs 0, decoded;
              background and subject DoG ratio (< 1 = blurrier).
  E pipeline: full 50-step CFG sampling, slider on when t <= 750 (Concept Sliders' start-noise convention),
              scales 0 / 1 / 2 / 4, seen and unseen train5 cases. Scale 0 must reproduce the reference exactly.
  F dev     : the 10 dev cases with the pareto48 scorer (same as all earlier rounds), sl_bg|s1,s2,s4 and
              sl_whole|s1,s2,s4, each as generated and |cab.

usage (repo root; P48_OUT = the folder with gsteer refs, rules48.json, refs/train5; gsteer..gsteer5 in place):
  python steering/slider7/slider7.py prep      # pairs, audit A                      (~1 min)
  python steering/slider7/slider7.py smoke     # injection, scale 0 = reference, gradients, timing (~3 min)
  python steering/slider7/slider7.py run       # train both sliders, audits B-F; resumable
  python steering/slider7/slider7.py summary
"""
import hashlib, json, re, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for _d in ("gsteer", "gsteer2", "gsteer3", "gsteer4", "gsteer5"):
    sys.path.insert(0, str(ROOT / "steering" / _d))
import gsteer as G            # noqa: E402
import gsteer3 as G3          # noqa: E402
import gsteer5 as G5          # noqa: E402  (patches PR.cases with the train5 split)

C, Mx, PR, RUN = G.C, G.Mx, G.PR, G.RUN
A = C.OUT / "slider7"
G.A = A
SPLIT_T = G5.SPLIT_T
FROZEN = dict(rank=4, alpha=1.0, lr=3e-4, steps=2500, n_seen=6, n_unseen=6, r_target=G5.R_TARGET,
              targets=["bg", "whole"], start_t=750, scales=[1, 2, 4], fixed_t=[100, 300, 500, 700, 900],
              onestep_t=[250, 500, 750], log_every=50, eval_every=500, seed=7,
              modules="transformer_blocks.*.(attn1|attn2).(to_q|to_k|to_v|to_out.0), ff.net.0.proj, ff.net.2")
DEV_KEYS = [f"sl_{n}|s{s}" for n in FROZEN["targets"] for s in FROZEN["scales"]]
PAT = re.compile(r"transformer_blocks\.\d+\.((attn1|attn2)\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.(0\.proj|2))$")
STATE = dict(scale=0.0)


# ------------------------------------------------------------------ LoRA
class LoRALinear(torch.nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.k = base, alpha / rank
        self.down = torch.nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = torch.nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)

    def forward(self, x, *a, **kw):
        y = self.base(x)
        s = STATE["scale"]
        if s == 0:
            return y                         # exact: no LoRA arithmetic at all
        return y + (self.up(self.down(x.float())) * (s * self.k)).to(y.dtype)


def inject(sd):
    if getattr(sd, "_lora", None) is not None:
        return sd._lora
    targets = [n for n, m in sd.unet.named_modules() if PAT.search(n) and isinstance(m, torch.nn.Linear)]
    mods = []
    for n in targets:
        parent_name, attr = n.rsplit(".", 1)
        parent = sd.unet.get_submodule(parent_name)
        new = LoRALinear(parent._modules[attr], FROZEN["rank"], FROZEN["alpha"])
        parent._modules[attr] = new
        mods.append(new)
    sd._lora = mods
    reset(sd)
    return mods


def lora_params(sd):
    return [p for m in sd._lora for p in (m.down.weight, m.up.weight)]


def reset(sd):
    g = torch.Generator().manual_seed(FROZEN["seed"])
    with torch.no_grad():
        for m in sd._lora:
            m.down.weight.copy_(torch.randn(m.down.weight.shape, generator=g) / FROZEN["rank"])
            m.up.weight.zero_()
    for p in lora_params(sd):
        p.requires_grad_(True)


def state(sd):
    return [(m.down.weight.detach().cpu().clone(), m.up.weight.detach().cpu().clone()) for m in sd._lora]


def load(sd, st):
    with torch.no_grad():
        for m, (d, u) in zip(sd._lora, st):
            m.down.weight.copy_(d)
            m.up.weight.copy_(u)


# ------------------------------------------------------------------ data
def train_cases():
    el = set(RUN.eligible_cases(SPLIT_T))
    cs = [c for c in PR.cases(SPLIT_T) if c[0] in el]
    n, u = FROZEN["n_seen"], FROZEN["n_unseen"]
    return cs[:n], cs[n:n + u]


def targets(a, R):
    return dict(bg=G5.make_pair(a, R["subject"]), whole=Mx.disk_blur(a, FROZEN["r_target"]))


def mad(a, b):
    return float(np.abs(f64(a) - f64(b)).mean())


def f64(a):
    return np.asarray(a, dtype=np.float64)


def subj_mask(R):
    m = R.get("interior")
    return m if m is not None and m.any() else R["subject"]


def blur_stats(ref, out, R):
    ref, out = f64(ref), f64(out)
    return dict(dog_bg=Mx.dog_ratio(ref, out, R["background"]), dog_subj=Mx.dog_ratio(ref, out, subj_mask(R)),
                mad=float(np.abs(ref - out).mean()), dE=float(Mx.delta_e(ref, out)))


@torch.no_grad()
def decode(sd, z):
    STATE["scale"] = 0.0
    return sd.to_uint8(z.to(sd.dt))


def load_pairs(sd, cases):
    P = []
    for cid, prompt, noun, seed in cases:
        a = Mx.arr(Image.open(RUN.ref_path(SPLIT_T, cid)))
        R = Mx.load_regions(RUN.reg_path(SPLIT_T, cid))
        T = targets(a, R)
        P.append(dict(cid=cid, prompt=prompt, R=R, a=a, T=T, z_sharp=G5.encode(sd, a),
                      z_t={k: G5.encode(sd, np.asarray(v, np.float64)) for k, v in T.items()},
                      cond=sd.embed([prompt])))
    return P


def cmd_prep(ctx):
    A.mkdir(parents=True, exist_ok=True)
    RUN.make_refs(ctx, SPLIT_T)
    sd = ctx.sd
    seen, unseen = train_cases()
    P = load_pairs(sd, seen)
    rows, tiles = [], []
    for p in P:
        rt_sharp = decode(sd, p["z_sharp"])
        row = dict(case=p["cid"], subj_area=p["R"]["subj_area"], bg_area=p["R"]["bg_area"])
        for k, v in p["T"].items():
            px = blur_stats(p["a"], v, p["R"])
            vae = blur_stats(rt_sharp, decode(sd, p["z_t"][k]), p["R"])
            row[k] = dict(pixel_dog_bg=px["dog_bg"], pixel_dog_subj=px["dog_subj"],
                          vae_dog_bg=vae["dog_bg"], vae_dog_subj=vae["dog_subj"], vae_dE=vae["dE"],
                          latent_l2_vs_sharp=float((p["z_t"][k] - p["z_sharp"]).float().norm()),
                          latent_l2_sharp=float(p["z_sharp"].float().norm()))
        rows.append(row)
        tiles.append([p["a"], p["T"]["bg"], p["T"]["whole"]])
    sheet(A / "pairs_sheet.jpg", tiles, ["sharp", "bg target", "whole target"], [p["cid"] for p in P])
    rep = dict(seen=[c[0] for c in seen], unseen=[c[0] for c in unseen], pairs=rows,
               note="dog < 1 = blurrier than sharp; vae_* = after encode->decode of both images")
    C.jdump(rep, A / "prep.json")
    print(f"seen {rep['seen']}\nunseen {rep['unseen']}")
    for r in rows:
        print(f"{r['case']}  bg: pixel bgDoG {r['bg']['pixel_dog_bg']:.2f} subjDoG {r['bg']['pixel_dog_subj']:.2f} | "
              f"after VAE bgDoG {r['bg']['vae_dog_bg']:.2f} subjDoG {r['bg']['vae_dog_subj']:.2f}   "
              f"whole: pixel bgDoG {r['whole']['pixel_dog_bg']:.2f} after VAE {r['whole']['vae_dog_bg']:.2f}")
    print("wrote", A / "prep.json", A / "pairs_sheet.jpg")


# ------------------------------------------------------------------ training
def noised(sd, z0, t, e):
    a = float(sd.ac[t])
    return (a ** 0.5 * z0.float() + (1 - a) ** 0.5 * e).to(sd.dt)


def eps_at(sd, z, t, cond, scale):
    STATE["scale"] = float(scale)
    try:
        return sd.eps(z, torch.tensor(t, device=sd.dev), cond).float()
    finally:
        STATE["scale"] = 0.0


def fixed_set(P):
    g = torch.Generator().manual_seed(123)
    return [(i, t, torch.randn(1, 4, 64, 64, generator=g)) for i in range(len(P)) for t in FROZEN["fixed_t"]]


@torch.no_grad()
def fit_audit(sd, P, name, F):
    L = {k: [] for k in ("p_tgt", "p_sharp", "z_tgt", "z_sharp", "m_sharp", "m_tgt")}
    for i, t, e in F:
        p, e = P[i], e.to(sd.dev)
        xt, xs = noised(sd, p["z_t"][name], t, e), noised(sd, p["z_sharp"], t, e)
        for key, x, s in (("p_tgt", xt, 1), ("p_sharp", xs, 1), ("z_tgt", xt, 0), ("z_sharp", xs, 0),
                          ("m_sharp", xs, -1), ("m_tgt", xt, -1)):
            L[key].append(float(((eps_at(sd, x, t, p["cond"], s) - e) ** 2).mean()))
    m = {k: float(np.mean(v)) for k, v in L.items()}
    pref = [(ps - pt) - (zs - zt) for ps, pt, zs, zt in zip(L["p_sharp"], L["p_tgt"], L["z_sharp"], L["z_tgt"])]
    m.update(pref=float(np.mean(pref)), pref_pos=int(sum(x > 0 for x in pref)), n=len(pref),
             loss_plus_target_vs_base=m["p_tgt"] - m["z_tgt"], loss_minus_sharp_vs_base=m["m_sharp"] - m["z_sharp"])
    return m


def train(sd, P, name, steps, log=None):
    reset(sd)
    params = lora_params(sd)
    opt = torch.optim.AdamW(params, lr=FROZEN["lr"], weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 10)
    g = torch.Generator().manual_seed(FROZEN["seed"] + (0 if name == "bg" else 1))
    hist, ema, first_grad = [], None, None
    t0 = time.time()
    for step in range(1, steps + 1):
        i = int(torch.randint(len(P), (1,), generator=g))
        t = int(torch.randint(1000, (1,), generator=g))
        e = torch.randn(1, 4, 64, 64, generator=g).to(sd.dev)
        p = P[i]
        opt.zero_grad(set_to_none=True)
        lp = ((eps_at(sd, noised(sd, p["z_t"][name], t, e), t, p["cond"], 1.0) - e) ** 2).mean()
        scaler.scale(lp).backward()
        lm = ((eps_at(sd, noised(sd, p["z_sharp"], t, e), t, p["cond"], -1.0) - e) ** 2).mean()
        scaler.scale(lm).backward()
        if step == 1:
            sc = scaler.get_scale()
            first_grad = dict(up=float(torch.stack([m.up.weight.grad.norm() for m in sd._lora]).norm()) / sc,
                              down=float(torch.stack([m.down.weight.grad.norm() for m in sd._lora]).norm()) / sc,
                              n_up_nonzero=int(sum(bool(m.up.weight.grad.abs().sum() > 0) for m in sd._lora)),
                              n_modules=len(sd._lora))
            first_grad["finite"] = bool(np.isfinite(first_grad["up"]) and np.isfinite(first_grad["down"]))
        scaler.step(opt)
        scaler.update()
        loss = float(lp) + float(lm)
        ema = loss if ema is None else 0.98 * ema + 0.02 * loss
        if step % FROZEN["log_every"] == 0 or step == 1:
            hist.append(dict(step=step, loss=loss, ema=ema, sec=time.time() - t0))
        if log is not None and (step % FROZEN["eval_every"] == 0):
            log(step)
        if step % 250 == 0:
            print(f"  [{name}] step {step}/{steps} loss_ema {ema:.4f}  {time.time() - t0:.0f}s", flush=True)
    return dict(hist=hist, first_grad=first_grad, sec=time.time() - t0)


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def onestep(sd, P):
    g = torch.Generator().manual_seed(321)
    out = []
    for p in P:
        for t in FROZEN["onestep_t"]:
            e = torch.randn(1, 4, 64, 64, generator=g).to(sd.dev)
            xs = noised(sd, p["z_sharp"], t, e)
            a = float(sd.ac[t])
            img = {}
            for s in (0, 1):
                ep = eps_at(sd, xs, t, p["cond"], s)
                x0 = (xs.float() - (1 - a) ** 0.5 * ep) / a ** 0.5
                img[s] = decode(sd, x0)
            st = blur_stats(img[0], img[1], p["R"])
            out.append(dict(case=p["cid"], t=t, **st))
    return out


@torch.no_grad()
def sample(sd, prompt, seed, scale):
    """sd.sample (plain CFG) with the slider on at `scale` while t <= start_t."""
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    emb = torch.cat([uncond, cond])
    z = sd.init_latent(seed)
    on = 0
    for kk, t in enumerate(sd.ts):
        STATE["scale"] = float(scale) if int(t) <= FROZEN["start_t"] else 0.0
        on += STATE["scale"] != 0
        try:
            out = sd.eps(torch.cat([z, z]), t, emb)
        finally:
            STATE["scale"] = 0.0
        eu, ec = out[:1].float(), out[1:2].float()
        e = eu + C.CFG * (ec - eu)
        a = sd.alpha_at(kk)
        zf = z.float()
        x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
        e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
        z = sd.sched.step(e, t, zf).prev_sample.to(sd.dt)
    return sd.to_uint8(z), dict(steps_on=on, scale=scale)


def pipeline_eval(sd, name, cases, tag):
    rows, tiles = [], []
    for cid, prompt, noun, seed in cases:
        ref = Mx.arr(Image.open(RUN.ref_path(SPLIT_T, cid)))
        R = Mx.load_regions(RUN.reg_path(SPLIT_T, cid))
        row = [ref]
        for s in FROZEN["scales"]:
            img, info = sample(sd, prompt, seed, s)
            p = A / "images" / f"{name}_s{s}" / f"{cid}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(p)
            rows.append(dict(slider=name, set=tag, case=cid, scale=s, **blur_stats(ref, img, R)))
            row.append(img)
        row.append(targets(ref, R)[name])
        tiles.append(row)
    sheet(A / f"sheet_{name}_{tag}.jpg", tiles, ["reference"] + [f"slider x{s}" for s in FROZEN["scales"]] +
          [f"{name} target"], [c[0] for c in cases])
    return rows


def dev_eval(ctx, sd, name):
    done = {r["key"] for r in G.records()}
    for cid, prompt, noun, seed in G.eligible():
        S = None
        for s in FROZEN["scales"]:
            key = f"sl_{name}|s{s}"
            if f"dev|{cid}|{key}|cab" in done:
                continue
            if S is None:
                S = RUN.scorer(ctx, "dev", cid)
            t0 = time.time()
            img, info = sample(sd, prompt, seed, s)
            G.score_and_log(ctx, cid, key, img, time.time() - t0, info)
            G.score_and_log(ctx, cid, key + "|cab", G3.colour_ab(img, S.ref), 0.0, info)


# ------------------------------------------------------------------ commands
def cmd_smoke(ctx):
    assert (A / "prep.json").exists(), "run prep first"
    sd = ctx.sd
    mods = inject(sd)
    seen, _ = train_cases()
    cid, prompt, noun, seed = seen[0]
    ref = Mx.arr(Image.open(RUN.ref_path(SPLIT_T, cid)))
    z0, i0 = sample(sd, prompt, seed, 0)
    P = load_pairs(sd, seen[:2])
    before = [w.clone() for w in lora_params(sd)]
    t0 = time.time()
    tr = train(sd, P, "bg", 20)
    per_step = (time.time() - t0) / 20
    changed = sum(bool((w - b).abs().sum() > 0) for w, b in zip(lora_params(sd), before))
    z1, _ = sample(sd, prompt, seed, 0)
    t1 = time.time()
    s1, i1 = sample(sd, prompt, seed, 1)
    per_img = time.time() - t1
    nf = len(seen) * len(FROZEN["fixed_t"]) * 6
    est = (2 * FROZEN["steps"] * per_step + 2 * (FROZEN["steps"] // FROZEN["eval_every"] + 1) * nf * per_step / 3
           + 2 * (12 * 3 + 10 * 3) * per_img * 1.3) / 60
    rep = dict(case=cid, n_lora=len(mods), scale0_vs_ref=mad(z0, ref), scale0_after_training_vs_ref=mad(z1, ref),
               scale1_after_20_steps_vs_ref=mad(s1, ref), first_grad=tr["first_grad"],
               params_changed=changed, n_params=len(before), loss_first=tr["hist"][0]["loss"],
               sec_per_train_step=per_step, sec_per_image=per_img, est_total_min=est, steps_on=i1["steps_on"])
    rep["ok"] = bool(rep["n_lora"] == 160 and rep["scale0_vs_ref"] < 0.5 and rep["scale0_after_training_vs_ref"] < 0.5
                     and tr["first_grad"]["finite"] and tr["first_grad"]["up"] > 0 and tr["first_grad"]["n_up_nonzero"] > 0.9 * len(mods)
                     and changed == len(before) and np.isfinite(rep["loss_first"]))
    reset(sd)
    C.jdump(rep, A / "smoke.json")
    print(json.dumps(rep, indent=1))
    print(f"estimated full run: ~{est:.0f} min")
    print("smoke ok:", rep["ok"])


def freeze():
    mods = (sys.modules[__name__], G, G3, G5)
    h = hashlib.sha256(b"".join(Path(m.__file__).read_bytes() for m in mods)).hexdigest()
    fp = A / "frozen.json"
    old = C.jload(fp)
    if old is None:
        C.jdump(dict(sha256=h, frozen=FROZEN, started=time.strftime("%F %T"), **G.env_info()), fp)
    elif old["sha256"] != h:
        raise SystemExit("a script changed after the plan was frozen; stop")
    print("frozen sha256", h)


def cmd_run(ctx):
    assert C.jload(A / "smoke.json", {}).get("ok"), "run prep and smoke first"
    freeze()
    sd = ctx.sd
    inject(sd)
    seen, unseen = train_cases()
    P = load_pairs(sd, seen)
    F = fixed_set(P)
    for name in FROZEN["targets"]:
        wp, rp = A / f"slider_{name}.pt", A / f"audit_{name}.json"
        if not wp.exists():
            print(f"training slider '{name}' on {len(P)} pairs, {FROZEN['steps']} steps", flush=True)
            reset(sd)
            fits = [dict(step=0, **fit_audit(sd, P, name, F))]
            tr = train(sd, P, name, FROZEN["steps"],
                       log=lambda step: fits.append(dict(step=step, **fit_audit(sd, P, name, F))))
            change = float(torch.stack([m.up.weight.norm() for m in sd._lora]).norm())
            torch.save(dict(state=state(sd), frozen=FROZEN), wp)
            C.jdump(dict(train=tr, fit=fits, up_weight_norm_end=change), rp)
            print(f"  fit pref start {fits[0]['pref']:+.5f} -> end {fits[-1]['pref']:+.5f} "
                  f"({fits[-1]['pref_pos']}/{fits[-1]['n']} > 0)", flush=True)
        load(sd, torch.load(wp, weights_only=True)["state"])
        au = C.jload(rp)
        if "onestep" not in au:
            au["onestep"] = onestep(sd, P)
            C.jdump(au, rp)
        if "pipeline" not in au:
            print(f"  sampling '{name}' on seen and unseen cases", flush=True)
            au["pipeline"] = pipeline_eval(sd, name, seen, "seen") + pipeline_eval(sd, name, unseen, "unseen")
            C.jdump(au, rp)
        print(f"  dev cases for '{name}'", flush=True)
        dev_eval(ctx, sd, name)
        torch.cuda.empty_cache()
    print("run complete")


def med(rows, k):
    v = [r[k] for r in rows if np.isfinite(r[k])]
    return float(np.median(v)) if v else float("nan")


def cmd_summary(ctx):
    prep = C.jload(A / "prep.json")
    out = dict(frozen=FROZEN, prep=prep, sliders={})
    print("A. pairs (median over seen pairs; DoG ratio < 1 = blurrier than sharp)")
    for k in FROZEN["targets"]:
        pr = [r[k] for r in prep["pairs"]]
        print(f"   {k:5s} pixel bgDoG {med(pr, 'pixel_dog_bg'):.2f} subjDoG {med(pr, 'pixel_dog_subj'):.2f}   "
              f"after VAE bgDoG {med(pr, 'vae_dog_bg'):.2f} subjDoG {med(pr, 'vae_dog_subj'):.2f} dE {med(pr, 'vae_dE'):.2f}")
    for name in FROZEN["targets"]:
        au = C.jload(A / f"audit_{name}.json")
        if not au:
            continue
        fg, f0, f1 = au["train"]["first_grad"], au["fit"][0], au["fit"][-1]
        print(f"\n=== slider '{name}' ===")
        print(f"B. grad step 1: up {fg['up']:.3e} ({fg['n_up_nonzero']}/{fg['n_modules']} nonzero), "
              f"down {fg['down']:.3e}; up-weight norm at end {au['up_weight_norm_end']:.3e}; "
              f"train {au['train']['sec'] / 60:.1f} min")
        h = au["train"]["hist"]
        print(f"   loss ema: step {h[1]['step']} {h[1]['ema']:.4f} -> step {h[-1]['step']} {h[-1]['ema']:.4f}")
        print("C. fixed-set fit (pref > 0: +1 slider prefers the target over sharp)")
        for f in au["fit"]:
            print(f"   step {f['step']:5d} pref {f['pref']:+.5f} ({f['pref_pos']:2d}/{f['n']} > 0)  "
                  f"L(+1,target)-L(0,target) {f['loss_plus_target_vs_base']:+.5f}  "
                  f"L(-1,sharp)-L(0,sharp) {f['loss_minus_sharp_vs_base']:+.5f}")
        print("D. one-step x0 from noised sharp latent, slider +1 vs 0")
        for t in FROZEN["onestep_t"]:
            rr = [r for r in au.get("onestep", []) if r["t"] == t]
            if rr:
                print(f"   t={t}: bgDoG {med(rr, 'dog_bg'):.2f}  subjDoG {med(rr, 'dog_subj'):.2f}  dE {med(rr, 'dE'):.2f}")
        print("E. full sampling vs reference (median)")
        for tag in ("seen", "unseen"):
            for s in FROZEN["scales"]:
                rr = [r for r in au.get("pipeline", []) if r["set"] == tag and r["scale"] == s]
                if rr:
                    print(f"   {tag:6s} x{s}: bgDoG {med(rr, 'dog_bg'):.2f}  subjDoG {med(rr, 'dog_subj'):.2f}  "
                          f"dE {med(rr, 'dE'):.2f}  MAD {med(rr, 'mad'):.1f}")
        out["sliders"][name] = dict(first_grad=fg, fit=au["fit"], onestep=au.get("onestep"), pipeline=au.get("pipeline"))
    recs = G.records()
    R = RUN.rules()
    rows = []
    for k in [d + p for d in DEV_KEYS for p in ("", "|cab")]:
        rr = [r for r in recs if r["cfg_key"] == k]
        if rr:
            r = G.row(k, rr, R)
            r["gate"] = bool(r["response"] >= 7 and r["resp_and_pres"] >= 7)
            rows.append(r)
    out["dev"] = rows
    print("\nF. dev cases, pareto48 scorer   reference: gs|mid|m1|cab ON+PRES 3, resp+pres 5, blur_x 0.322")
    for r in rows:
        print(f"   {r['cfg_key']:16s} ON+PRES={r['on_target_and_pres']:2d} resp+pres={r['resp_and_pres']:2d} "
              f"on={r['on_target']:2d} r={r['r_med_measurable']:.2f} pres={r['preserved']:2d} blur_x={r['blur_x']:.3f} "
              f"scene={r['scene']:.3f} dE={r['de_med']:.2f} subjDINO={r['dino_subj']:.3f} {'gate' if r['gate'] else ''}")
    C.jdump(out, A / "summary.json")
    print("""
How to read it
  C pref stays ~0 or negative     -> the slider cannot even memorise the pairs: objective/injection problem
  C ok, D bgDoG < 1 but E ~ 1     -> learned in the training setup but lost in full sampling (start_t, CFG, scale)
  bg and whole both blur subject  -> blur is learned but not localized (needs mask/attention in the slider)
  seen blurs, unseen does not     -> memorised, does not generalize (needs more pairs)
  A: if after-VAE bgDoG is near 1 -> the latent barely carries the target blur; any latent method will struggle""")
    print("wrote", A / "summary.json")


def sheet(path, tiles, cols, labels, w=160):
    from PIL import ImageDraw
    canvas = Image.new("RGB", (60 + w * len(cols), 18 + w * len(tiles)), "white")
    d = ImageDraw.Draw(canvas)
    for j, c in enumerate(cols):
        d.text((60 + j * w + 4, 3), c, fill="black")
    for i, row in enumerate(tiles):
        d.text((4, 18 + i * w + w // 2), labels[i], fill="black")
        for j, im in enumerate(row):
            canvas.paste(Image.fromarray(np.clip(f64(im), 0, 255).astype(np.uint8)).resize((w, w)), (60 + j * w, 18 + i * w))
    canvas.save(path, quality=88)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    A.mkdir(parents=True, exist_ok=True)
    ctx = RUN.Ctx()
    dict(prep=cmd_prep, smoke=cmd_smoke, run=cmd_run, summary=cmd_summary)[cmd](ctx)
