"""Grounded self-attention + NA-RFM steering on SD 1.5: if the reference's layout is locked, does Evelyn's blur
direction add background blur without changing the scene? Scored with Evelyn's round-48 Pareto scorer (same
prompts, seeds, sampler, regions, metrics and rules as q2-pareto48). Brian Chen with Claude (AI), Nov 2026.

Why. NA-RFM's learned direction separates sharp from blurred activations (test AUC about 1.0), but pushing along it
changes scene structure together with appearance (pareto48, mid layer, m1, all steps: 7/10 respond, 0/10 preserved;
median Delta E 15 at m1 and 20 at m2, mostly from the early steps: early-only m2 gives Delta E 19, late-only 4).
Bokeh Diffusion's grounded self-attention, Attention(Q_ref, [K_tgt, K_ref], [V_tgt, V_tgt]), takes the layout
(queries, half of the keys) from the unedited image and the appearance (values) from the edited one. Qingsong's
suggestion (Nov 30): keep that attention and let NA-RFM, not a blur prompt, supply the blur. In newctl52 the
training-free grounded attention with a blur prompt (bd|k50) kept the scene best of the stage-A arms (median scene
0.062); the attention arms that kept the scene failed preservation on colour shift (Delta E > 4).

Primary endpoint (Evelyn, Nov 30: "requested blur attainment and preservation"): pareto48's on_target
(|r - 3 px| <= 1.33, r measurable) AND preserved. Also reported: response AND preserved, medians, failure reasons,
knob monotonicity, paired comparisons (exact sign tests, no multiple-comparison adjustment: exploratory).

Every arm: layer mid_block, w = 0.7, s = 4 m, gamma = gamma0 m (gamma0 from Evelyn's smoke.json), the case prompt
unchanged (no blur words). The direction and the NA filters are Evelyn's round-48 files (release narfm-r48),
checked against the hashes in her manifest48.json. Grounded arms run grounded self-attention in every
self-attention layer at every one of the 50 steps (newctl's bd|k50), in both UNet calls: the CFG pair and the hooked
conditional branch (grounded on the reference's conditional rows).
  nr|m2       NA-RFM alone, steered at all steps: Evelyn's sampler, no attention control (same-GPU control).
  gs|m{m}     grounded + NA-RFM, steered at all steps. m = 2, 4, 8 (Evelyn's grid stopped at 2; her m2 blurs about
              half as much as BokehDiff, so the requested 3 px may need more).
  gsrand|m{m} as gs with pareto48's random control direction (seeded Gaussian, seed 777, same |h| scaling, same NA
              term): is it the learned direction or any push of that size?
  gsna0|m{m}  as gs with the NA term off (gamma = 0). The NA term adds a latent-space mean-patch difference that
              attention control cannot hold back (median |NA| / |RFM| in pareto48: 0.9 to 4).
  gsml|m{m}   as gs, steered only at steps 17-49 (pareto48's middle + late): early pushes changed colour most.
  g0|m0       grounded attention alone, no steering (s = 0, gamma = 0): does attention alone change the image?
  nrand|m{m}  random direction without attention control (Evelyn's specificity control at the same strength).
Stage 1 (run first, all cases): gs|m2, nr|m2, gs|m4, gsrand|m4, gsna0|m4, gsml|m4, gs|m8.
Stage 2 (Evelyn's Nov 30 table at m4: {none, learned, random} x {without, with reference attention}):
                                 g0|m0, nr|m4, nrand|m4.
Stage 3:                         gsrand|m8, gsna0|m8, gsml|m8.
Explicit-target guidance (TFG) x attention is not run here: it needs Evelyn's predictor and is too slow on a 1080 Ti.

usage (repo root, branch q2-pareto48; P48_OUT set; Evelyn's directions.pt and na_filters.pt in $P48_OUT/narfm/;
NA-RFM code via: bash scripts/setup_narfm.sh):
  python steering/gsteer/gsteer.py refs      # only for a new P48_OUT: dev references, regions, rules48.json
  python steering/gsteer/gsteer.py smoke     # hashes, exact match with Evelyn's sampler, identity, counts, timing
  python steering/gsteer/gsteer.py run       # freezes this file's hash and the GPU type, then stage 1, stage 2;
                                             # resumable (rerun the same command after a pod is killed)
  python steering/gsteer/gsteer.py summary   # table, monotonicity, paired tests, Pareto plot, contact sheet
"""
import hashlib, json, os, sys, time
from math import comb
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
P48 = ROOT / "steering" / "pareto48"
sys.path.insert(0, str(P48))
import common48 as C          # noqa: E402
import metrics48 as Mx        # noqa: E402
import prompts48 as PR        # noqa: E402
import run48 as RUN           # noqa: E402

EVE = dict(smoke=P48 / "results" / "smoke.json", manifest=P48 / "results" / "manifest48.json",
           records=P48 / "results" / "records.jsonl", rules=P48 / "results" / "rules48.json")
FROZEN = dict(
    split="dev",
    layer="mid", w=C.W_HOOK, s_per_m=C.S_BASE, ground_steps=C.STEPS,
    ground_layers="every self-attention layer (attn1), both UNet calls, as newctl bd|k50",
    steer_steps=dict(all="0-49", gsml="17-49 (middle + late)"),
    random_seed=777,
    stages=[["gs|m2", "nr|m2", "gs|m4", "gsrand|m4", "gsna0|m4", "gsml|m4", "gs|m8"],
            ["g0|m0", "nr|m4", "nrand|m4"],
            ["gsrand|m8", "gsna0|m8", "gsml|m8"]],
    primary="on_target and preserved (requested blur attainment and preservation)",
)
ARMS = [k for s in FROZEN["stages"] for k in s]
MIDLATE = list(C.SCHEDULES["middle"]) + list(C.SCHEDULES["late"])
A = C.OUT / "gsteer"
NEWCTL = [C.OUT / "newctl" / "records.jsonl", ROOT / "outputs" / "newctl52" / "newctl" / "records.jsonl"]


# ------------------------------------------------------------------ attention control (newctl's bd kind)
class Ctl:
    """Self-attention processor. plain/record run the stock AttnProcessor2_0 (record also caches to_q/to_k
    output); inject computes SDPA(Q_ref, [K_tgt, K_ref], [V_tgt, V_tgt]) with the reference rows in st['src']."""

    def __init__(self, name, st):
        from diffusers.models.attention_processor import AttnProcessor2_0
        self.name, self.st, self.plain = name, st, AttnProcessor2_0()

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *a, **kw):
        st = self.st
        if st["mode"] == "record":
            st["rec"][self.name] = (attn.to_q(hidden_states), attn.to_k(hidden_states))
        if st["mode"] != "inject" or self.name not in st["src"]:
            return self.plain(attn, hidden_states, encoder_hidden_states, attention_mask, temb, *a, **kw)
        q_ref, k_ref = st["src"][self.name]
        B, h = hidden_states.shape[0], attn.heads
        if q_ref.shape[0] != B:
            raise RuntimeError(f"{self.name}: reference rows {q_ref.shape[0]} != batch {B}")
        v = attn.to_v(hidden_states)
        d = v.shape[-1] // h
        sh = lambda x: x.view(B, -1, h, d).transpose(1, 2)
        q = sh(q_ref)
        k = torch.cat([sh(attn.to_k(hidden_states)), sh(k_ref)], 2)
        vv = torch.cat([sh(v), sh(v)], 2)
        out = F.scaled_dot_product_attention(q, k, vv, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(B, -1, h * d).to(q.dtype)
        out = attn.to_out[1](attn.to_out[0](out))
        if attn.residual_connection:
            out = out + hidden_states
        st["applied"] += 1
        return out / attn.rescale_output_factor


def install(sd):
    if getattr(sd, "_gsteer", None) is not None:
        return sd._gsteer
    st = dict(mode="plain", rec={}, src={}, applied=0)
    procs, self_layers = {}, []
    for name, p in sd.unet.attn_processors.items():
        if ".attn1." in name:
            procs[name] = Ctl(name, st)
            self_layers.append(name)
        else:
            procs[name] = p
    sd.unet.set_attn_processor(procs)
    sd._gsteer = (st, self_layers)
    return sd._gsteer


# ------------------------------------------------------------------ samplers (arithmetic of common48.SD.sample)
def _cfg_step(sd, z, out, kk, t):
    eu, ec = out[:1].float(), out[1:2].float()
    e = eu + C.CFG * (ec - eu)
    a = sd.alpha_at(kk)
    zf = z.float()
    x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
    e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
    return sd.sched.step(e, t, zf).prev_sample.to(sd.dt)


@torch.no_grad()
def ref_pass(sd, st, prompt, seed):
    """Plain CFG pass of the case prompt (same batch shape as SD.sample); caches every self-attention layer's
    query and key at every step on the CPU (rows: uncond, cond)."""
    emb = torch.cat([sd.embed([""]), sd.embed([prompt])])
    z = sd.init_latent(seed)
    cache = []
    for kk, t in enumerate(sd.ts):
        st.update(mode="record", rec={})
        out = sd.eps(torch.cat([z, z]), t, emb)
        cache.append({n: (q.cpu(), k.cpu()) for n, (q, k) in st["rec"].items()})
        z = _cfg_step(sd, z, out, kk, t)
    st.update(mode="plain", rec={})
    return sd.to_uint8(z), cache


def parse(key):
    """'gs|m4' -> dict(family, m, ground, dir, na, steps)."""
    fam, m = key.split("|")[:2]
    return dict(family=fam, m=float(m[1:]), ground=fam not in ("nr", "nrand"),
                dir="rand" if fam in ("gsrand", "nrand") else "rfm",
                na=fam != "gsna0", steps=MIDLATE if fam == "gsml" else list(C.SCHEDULES["all"]))


@torch.no_grad()
def sample(sd, st, cache, prompt, seed, arm, d, na, g0):
    """common48.SD.sample with NA-RFM at the arm's steps: uncond + cond in one CFG call, the hooked conditional
    branch in its own call, x0 = x0_cfg + s (x0_hook - x0_cond) + gamma (W_class - W_full)(z/sqrt(a), sigma).
    With arm['ground'] every self-attention layer of both calls runs grounded on the reference rows."""
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    emb = torch.cat([uncond, cond])
    z = sd.init_latent(seed)
    h = sd.hook(FROZEN["layer"])
    h.calls = h.applied = 0
    st["applied"] = 0
    s = FROZEN["s_per_m"] * arm["m"]
    gam = g0 * arm["m"] if arm["na"] else 0.0
    steps = set(arm["steps"])
    ratio = []
    for kk, t in enumerate(sd.ts):
        on = kk in steps
        src = None
        if arm["ground"] and kk < FROZEN["ground_steps"]:
            src = {n: (q.to(sd.dev), k.to(sd.dev)) for n, (q, k) in cache[kk].items()}
        try:
            st.update(mode="inject" if src else "plain", src=src or {})
            out = sd.eps(torch.cat([z, z]), t, emb)
            if on:
                if src:
                    st.update(src={n: (q[1:2], k[1:2]) for n, (q, k) in src.items()})
                h.d, h.w, h.rows = d, FROZEN["w"], (0, 1)
                try:
                    eh = sd.eps(z, t, cond).float()
                finally:
                    h.d, h.rows = None, None
        finally:
            st.update(mode="plain", src={})
        eu, ec = out[:1].float(), out[1:2].float()
        e = eu + C.CFG * (ec - eu)
        a = sd.alpha_at(kk)
        zf = z.float()
        x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
        if on:
            x0h = (zf - (1 - a) ** 0.5 * eh) / a ** 0.5
            x0c = (zf - (1 - a) ** 0.5 * ec) / a ** 0.5
            rfm_term = s * (x0h - x0c)
            x0 = x0 + rfm_term
            if gam != 0:
                cls, full = na
                sig, xe = sd.sigma_at(kk), zf / a ** 0.5
                na_term = gam * (cls.denoise(xe, sig) - full.denoise(xe, sig)).view_as(x0)
                x0 = x0 + na_term
                ratio.append(float(na_term.norm() / (rfm_term.norm() + 1e-12)))
        e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
        z = sd.sched.step(e, t, zf).prev_sample.to(sd.dt)
    return sd.to_uint8(z), dict(hook_applied=h.applied, attn_applied=st["applied"], steps_steered=len(steps),
                                na_ratio=float(np.median(ratio)) if ratio else None)


# ------------------------------------------------------------------ helpers
def mad(x, y):
    return float(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64)).mean())


def sha16(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16] if Path(p).exists() else None


def check_files():
    exp = C.jload(EVE["manifest"])["checkpoints"]
    got = {k: sha16(C.OUT / "narfm" / f"{k}.pt") for k in ("directions", "na_filters")}
    return all(got[k] == exp[k] for k in got), got, {k: exp[k] for k in got}


def gamma0():
    return float(C.jload(EVE["smoke"])["narfm_gamma0"])


def load_steer(ctx):
    ok, got, exp = check_files()
    if not ok:
        raise SystemExit(f"Evelyn's files missing or different in {C.OUT / 'narfm'}: got {got}, expected {exp}")
    try:
        na = ctx.na
    except ImportError as err:
        raise SystemExit(f"NA-RFM code not found ({err}); run: bash scripts/setup_narfm.sh")
    d = ctx.dirs[FROZEN["layer"]].float().reshape(-1).cuda()
    dr = C.seeded_random_direction(d.numel(), FROZEN["random_seed"]).cuda()
    return d, dr, na


def eligible():
    el = set(RUN.eligible_cases("dev"))
    return [c for c in PR.cases("dev") if c[0] in el]


def read_jsonl(p):
    """Last record per key; a line cut off by a killed pod is skipped (that image is simply made again)."""
    out = {}
    if Path(p).exists():
        for i, line in enumerate(Path(p).open()):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                print(f"skipping unreadable line {i + 1} of {p}", flush=True)
                continue
            out[r["key"]] = r
    return list(out.values())


def records():
    return read_jsonl(A / "records.jsonl")


def img_path(key, cid):
    return A / "images" / key.replace("|", "_") / f"{cid}.png"


def save_img(key, cid, img):
    p = img_path(key, cid)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(p)


def score_and_log(ctx, cid, key, img, wall, extra):
    save_img(key, cid, img)
    S = RUN.scorer(ctx, "dev", cid)
    m = Mx.judge(S.score(img.astype(np.float64)), RUN.rules())
    rec = dict(key=f"dev|{cid}|{key}", split="dev", case=cid, method=key.split("|")[0], cfg_key=key, wall_s=wall,
               img_std=float(img.std()), **extra, **m)
    with (A / "records.jsonl").open("a") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")
    print(f"{cid} {key:10s} r={m['r']:.2f} dog={m['dog_bg']:.3f} scene={m['scene']:.3f} dE={m['de']:.2f} "
          f"resp={m['response']} pres={m['preserved']} on={m['on_target']} {wall:.0f}s", flush=True)


def env_info():
    import diffusers
    return dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, diffusers=diffusers.__version__,
                p48_out=str(C.OUT))


# ------------------------------------------------------------------ commands
def cmd_refs(ctx):
    rp = C.OUT / "rules48.json"
    if not rp.exists():
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(EVE["rules"].read_text())
    files, cov = RUN.make_refs(ctx, "dev")
    A.mkdir(parents=True, exist_ok=True)
    C.jdump(cov, A / "ref_coverage.json")
    print("refs:", len(files) // 2, "eligible:", RUN.eligible_cases("dev"))


def cmd_smoke(ctx):
    rep = dict(**env_info())
    ok_files, got, exp = check_files()
    rep.update(files_ok=ok_files, files_got=got, files_expected=exp)
    rules_here = C.jload(C.OUT / "rules48.json", {}).get("rules")
    rep["rules_ok"] = rules_here == C.jload(EVE["rules"])["rules"]
    if not (ok_files and rep["rules_ok"]):
        print(json.dumps(rep, indent=1))
        raise SystemExit("fix the files above first (Evelyn's .pt files in $P48_OUT/narfm/, rules48.json in $P48_OUT)")
    sd = ctx.sd
    st, layers = install(sd)
    d, dr, na = load_steer(ctx)
    g0 = gamma0()
    cid, prompt, noun, seed = eligible()[0]
    saved = np.asarray(Image.open(RUN.ref_path("dev", cid)).convert("RGB"))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    ref, cache = ref_pass(sd, st, prompt, seed)
    t_ref = time.time() - t0
    plain = sd.sample(prompt, seed)[0]
    eve, _ = sd.sample(prompt, seed, dict(layer=FROZEN["layer"], d=d, w=FROZEN["w"], s=FROZEN["s_per_m"] * 2,
                                          gamma=g0 * 2, steps=C.SCHEDULES["all"], na=na))
    t0 = time.time()
    nr, i_nr = sample(sd, st, cache, prompt, seed, parse("nr|m2"), d, na, g0)
    t_nr = time.time() - t0
    idn, _ = sample(sd, st, cache, prompt, seed, dict(parse("gs|m2"), m=0.0), d, na, g0)
    t0 = time.time()
    gs, i_gs = sample(sd, st, cache, prompt, seed, parse("gs|m2"), d, na, g0)
    t_gs = time.time() - t0
    n_cases = len(eligible())
    est = [((len(s) - ("nr|m2" in s)) * t_gs + ("nr|m2" in s) * t_nr + t_ref) * n_cases / 3600
           for s in FROZEN["stages"]]
    rep.update(case=cid, gamma0=g0, self_layers=len(layers), refpass_vs_sample=mad(ref, plain),
               refpass_vs_saved=mad(ref, saved), ours_vs_evelyn_sampler_nr_m2=mad(nr, eve),
               gs_m0_vs_ref=mad(idn, ref), nr_m2_vs_ref=mad(nr, ref), gs_m2_vs_ref=mad(gs, ref),
               gs_m2_vs_nr_m2=mad(gs, nr), hook_applied_gs=i_gs["hook_applied"],
               attn_applied_gs=i_gs["attn_applied"], attn_applied_nr=i_nr["attn_applied"],
               na_ratio_nr_m2=i_nr["na_ratio"], na_ratio_gs_m2=i_gs["na_ratio"],
               seconds=dict(ref=t_ref, nr=t_nr, gs=t_gs), estimated_hours_per_stage=est,
               peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    rep["cross_gpu_refs"] = bool(rep["refpass_vs_saved"] > 0.5)
    rep["ok"] = bool(rep["refpass_vs_sample"] < 0.5 and rep["refpass_vs_saved"] < 2.0
                     and rep["ours_vs_evelyn_sampler_nr_m2"] < 0.5 and rep["gs_m0_vs_ref"] < 1.0
                     and rep["nr_m2_vs_ref"] > 2.0
                     and rep["hook_applied_gs"] == C.STEPS and rep["attn_applied_nr"] == 0
                     and rep["attn_applied_gs"] == 2 * len(layers) * C.STEPS)
    A.mkdir(parents=True, exist_ok=True)
    C.jdump(rep, A / "smoke.json")
    Image.fromarray(np.concatenate([ref, eve, nr, gs], 1)).save(A / "smoke_ref_evelyn_nr_gs.png")
    print(json.dumps(rep, indent=1))
    print(f"\nsmoke ok: {rep['ok']}   estimated hours on this GPU: stage 1 {est[0]:.1f}, stage 2 {est[1]:.1f}")


def freeze():
    h = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fp = A / "frozen.json"
    old = C.jload(fp)
    env = env_info()
    if old is None:
        C.jdump(dict(sha256=h, frozen=FROZEN, gamma0=gamma0(), files=check_files()[1],
                     started=time.strftime("%F %T"), **env), fp)
    elif old["sha256"] != h:
        raise SystemExit(f"gsteer.py changed after the plan was frozen ({old['sha256'][:12]} -> {h[:12]}); stop")
    elif old["gpu"] != env["gpu"] and os.environ.get("GSTEER_ALLOW_GPU_CHANGE") != "1":
        raise SystemExit(f"started on {old['gpu']}, this pod has {env['gpu']}: relaunch on {old['gpu']}")
    print("frozen sha256", h)


def cmd_run(ctx):
    smk = C.jload(A / "smoke.json")
    assert smk and smk["ok"], "run smoke first and check that it prints: smoke ok: True"
    freeze()
    sd = ctx.sd
    st, layers = install(sd)
    d, dr, na = load_steer(ctx)
    g0 = gamma0()
    done = {r["key"] for r in records()}
    cases = eligible()
    n_tot = sum(f"dev|{c[0]}|{k}" not in done for c in cases for k in ARMS)
    n_done, t_start = 0, time.time()
    print(f"{n_tot} images to make on {torch.cuda.get_device_name(0)} ({len(cases)} cases)", flush=True)
    for si, arms in enumerate(FROZEN["stages"], 1):
        for cid, prompt, noun, seed in cases:
            mine = [k for k in arms if f"dev|{cid}|{k}" not in done]
            if not mine:
                continue
            ref, cache = ref_pass(sd, st, prompt, seed)
            save_img("refpass", cid, ref)
            dref = mad(ref, RUN.scorer(ctx, "dev", cid).ref)
            for key in mine:
                arm = parse(key)
                t0 = time.time()
                img, info = sample(sd, st, cache, prompt, seed, arm, dr if arm["dir"] == "rand" else d, na, g0)
                score_and_log(ctx, cid, key, img, time.time() - t0, dict(info, refpass_vs_saved=dref))
                n_done += 1
                el = time.time() - t_start
                print(f"   [{n_done}/{n_tot}] {el / 3600:.2f} h so far, about "
                      f"{el / n_done * (n_tot - n_done) / 3600:.2f} h left", flush=True)
            del cache
            torch.cuda.empty_cache()
        print(f"stage {si} complete", flush=True)
    print("run complete")


# ------------------------------------------------------------------ summary
def fails(r, R):
    f = []
    if not r["dino_subj"] >= R["dino_subj"]:
        f.append("dino_subj")
    if not r["iou"] >= R["iou"]:
        f.append("iou")
    if not r["shift"] <= R["shift"]:
        f.append("shift")
    if np.isfinite(r["subj_sharp"]) and not r["subj_sharp"] >= R["subj_sharp"]:
        f.append("subj_sharp")
    if not r["de"] <= R["de"]:
        f.append("de")
    if not r["scene"] <= R["scene"]:
        f.append("scene")
    return f


def row(key, rr, R=None):
    med = lambda f: float(np.nanmedian([r[f] for r in rr])) if rr else float("nan")
    out = dict(cfg_key=key, n=len(rr), blur_x=1 - med("dog_bg"), scene=med("scene"), dino_subj=med("dino_subj"),
               iou=med("iou"),
               on_target_and_pres=sum(bool(r["on_target"]) and bool(r["preserved"]) for r in rr),
               resp_and_pres=sum(bool(r["response"]) and bool(r["preserved"]) for r in rr),
               on_target=sum(bool(r["on_target"]) for r in rr), response=sum(bool(r["response"]) for r in rr),
               preserved=sum(bool(r["preserved"]) for r in rr), measurable=sum(bool(r["measurable"]) for r in rr))
    if R is not None:
        out["de_med"] = med("de")
        rs = [r["r"] for r in rr if r["measurable"]]
        out["r_med_measurable"] = float(np.median(rs)) if rs else float("nan")
        fl = [fails(r, R) for r in rr if not r["preserved"]]
        out["fail_counts"] = {k: sum(k in f for f in fl) for k in ("dino_subj", "iou", "shift", "subj_sharp", "de",
                                                                    "scene")}
        out["fail_de_only"] = sum(f == ["de"] for f in fl)
    return out


def monotone(recs, keys):
    """Mean over cases of the share of adjacent knob steps that lower the background DoG ratio (more blur)."""
    by = {}
    for r in recs:
        by.setdefault(r["case"], {})[r["cfg_key"]] = r["dog_bg"]
    fr = []
    for d in by.values():
        v = [d.get(k) for k in keys]
        if any(x is None or not np.isfinite(x) for x in v):
            continue
        fr.append(np.mean([v[i + 1] < v[i] for i in range(len(v) - 1)]))
    return dict(share=float(np.mean(fr)) if fr else float("nan"), n=len(fr))


def sign_p(k, n):
    if n == 0:
        return float("nan")
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)


def paired(recs, a, b, field):
    ra = {r["case"]: r for r in recs if r["cfg_key"] == a}
    rb = {r["case"]: r for r in recs if r["cfg_key"] == b}
    dd = [ra[c][field] - rb[c][field] for c in sorted(set(ra) & set(rb))
          if np.isfinite(ra[c][field]) and np.isfinite(rb[c][field])]
    lo, hi = sum(x < 0 for x in dd), sum(x > 0 for x in dd)
    return dict(a=a, b=b, field=field, n=len(dd), median_a_minus_b=float(np.median(dd)) if dd else float("nan"),
                a_lower=lo, a_higher=hi, sign_p=sign_p(lo, lo + hi))


def context(cases):
    """Reference points on the same cases: Evelyn's A30 records (repo) and newctl52 (this project's 1080 Ti run)."""
    pts = {}
    ev = read_jsonl(EVE["records"])
    for key, label in (("narfm|mid|m1|all", "Evelyn NA-RFM m1"), ("narfm|mid|m2|all", "Evelyn NA-RFM m2"),
                       ("random|mid|m1|all", "Evelyn random m1"), ("bokeh", "BokehDiff"), ("posthoc", "post-hoc")):
        rr = [r for r in ev if r["cfg_key"] == key and r["case"] in cases and r.get("split") == "dev"]
        if rr:
            pts[label] = row(key, rr)
    nc = next((p for p in NEWCTL if p.exists()), None)
    if nc:
        rn = read_jsonl(nc)
        for key, label in (("prompt", "blur prompt"), ("bd|k50", "bd + blur prompt"), ("pnp|k50", "PnP + blur prompt")):
            rr = [r for r in rn if r["cfg_key"] == key and r["case"] in cases]
            if rr:
                pts[label] = row(key, rr)
    return pts


def cmd_summary(ctx):
    recs = records()
    R = RUN.rules()
    keys = [k for k in ARMS if any(r["cfg_key"] == k for r in recs)]
    rows = [row(k, [r for r in recs if r["cfg_key"] == k], R) for k in keys]
    by_case = {}
    for r in recs:
        if r["cfg_key"].startswith("gs|"):
            by_case.setdefault(r["case"], []).append(bool(r["on_target"]) and bool(r["preserved"]))
    oracle = dict(cases=len(by_case), any_gs_strength_on_target_and_pres=sum(any(v) for v in by_case.values()),
                  note="oracle over gs strengths m2/m4/m8: an upper bound, not a method")
    mono = {"gs m2-m4-m8": monotone(recs, ["gs|m2", "gs|m4", "gs|m8"])}
    for fam in ("gsrand", "gsna0", "gsml"):
        mono[f"{fam} m4-m8"] = monotone(recs, [f"{fam}|m4", f"{fam}|m8"])
    tests = [paired(recs, "gs|m2", "nr|m2", f) for f in ("dog_bg", "scene", "de")]
    for m in (4, 8):
        tests += [paired(recs, f"gs|m{m}", f"gsrand|m{m}", f) for f in ("dog_bg", "scene")]
        tests += [paired(recs, f"gs|m{m}", f"gsna0|m{m}", f) for f in ("dog_bg", "de")]
        tests += [paired(recs, f"gs|m{m}", f"gsml|m{m}", f) for f in ("dog_bg", "scene", "de")]
    for a, b in (("gs|m4", "nr|m4"), ("gsrand|m4", "nrand|m4"), ("g0|m0", "nr|m0")):
        tests += [paired(recs, a, b, f) for f in ("dog_bg", "scene", "de", "dino_subj")]
    tests = [t for t in tests if t["n"]]
    grid = {f"{rowname} / {col}": next((r for r in rows if r["cfg_key"] == k), None)
            for rowname, ks in (("none", (None, "g0|m0")), ("learned m4", ("nr|m4", "gs|m4")),
                                ("random m4", ("nrand|m4", "gsrand|m4")))
            for col, k in zip(("without attention", "with attention"), ks) if k}
    cases = sorted({r["case"] for r in recs})
    ctxp = context(set(cases))
    fz = C.jload(A / "frozen.json", {})
    C.jdump(dict(frozen=FROZEN, run=fz, rows=rows, evelyn_table_m4=grid, oracle=oracle, monotonicity=mono,
                 paired=tests, context=ctxp,
                 cases=cases), A / "summary.json")
    print(f"GPU {fz.get('gpu')}  cases {len(cases)}  primary = on_target AND preserved")
    for r in rows:
        print(f"{r['cfg_key']:10s} n={r['n']:2d} ON+PRES={r['on_target_and_pres']} resp+pres={r['resp_and_pres']} "
              f"on={r['on_target']} pres={r['preserved']} blur_x={r['blur_x']:.3f} scene={r['scene']:.3f} "
              f"dE={r['de_med']:.2f} subjDINO={r['dino_subj']:.3f} iou={r['iou']:.3f} r={r['r_med_measurable']:.2f} fails={r['fail_counts']} dE_only={r['fail_de_only']}")
    print("oracle:", oracle)
    print("monotonicity:", mono)
    for t in tests:
        print(f"{t['a']} vs {t['b']} {t['field']}: n={t['n']} median diff={t['median_a_minus_b']:+.3f} "
              f"lower={t['a_lower']} higher={t['a_higher']} sign p={t['sign_p']:.3f}")
    for k, v in ctxp.items():
        print(f"context {k:20s} n={v['n']:2d} ON+PRES={v['on_target_and_pres']} resp+pres={v['resp_and_pres']} "
              f"blur_x={v['blur_x']:.3f} scene={v['scene']:.3f}")
    plot(rows, ctxp)
    sheet(cases)
    print("wrote", A / "summary.json", A / "pareto_gsteer.png", A / "sheet_gsteer.jpg")


def plot(rows, ctxp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = dict(gs=("#2a6fdb", "o", "grounded attn + NA-RFM"), gsml=("#1b9e77", "P", "grounded, steer steps 17-49"),
                 gsna0=("#e07b39", "D", "grounded, NA term off"), gsrand=("#8a8f98", "s", "grounded, random direction"),
                 nr=("#b23a48", "v", "NA-RFM alone"), nrand=("#6b4c9a", "^", "random direction alone"),
                 g0=("#000000", "o", "grounded attention alone"))
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.axhline(0.15, color="#999999", lw=1, ls="--")
    ax.text(0.005, 0.153, "preservation limit (scene 0.15)", fontsize=7, color="#666666")
    for label, v in ctxp.items():
        star = label in ("BokehDiff", "post-hoc")
        ax.scatter([v["blur_x"]], [v["scene"]], marker="*" if star else "x", s=150 if star else 40,
                   color="#444444" if star else "#bbbbbb", zorder=2)
        ax.annotate(label, (v["blur_x"], v["scene"]), xytext=(4, 4), textcoords="offset points", fontsize=7,
                    color="#555555")
    for fam, (col, mk, lab) in style.items():
        rr = [r for r in rows if r["cfg_key"].split("|")[0] == fam]
        if not rr:
            continue
        ax.scatter([r["blur_x"] for r in rr], [r["scene"] for r in rr], color=col, marker=mk, s=55, label=lab,
                   zorder=3, edgecolors="white", linewidths=0.8)
        for r in rr:
            ax.annotate(r["cfg_key"].split("|")[1], (r["blur_x"], r["scene"]), xytext=(4, -10),
                        textcoords="offset points", fontsize=7, color=col)
    ax.set_xlabel("blur added = 1 - median background DoG ratio (higher = blurrier)")
    ax.set_ylabel("median scene change vs blur-matched reference (lower = better)")
    ax.set_title("Grounded self-attention + NA-RFM, pareto48 dev cases")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(A / "pareto_gsteer.png", dpi=150)


def sheet(cases, w=160):
    cols = ["reference", "nr|m2", "gs|m2", "gs|m4", "gs|m8", "gsrand|m4", "gsna0|m4", "gsml|m4"]
    canvas = Image.new("RGB", (w * len(cols), 18 + w * len(cases)), "white")
    dr = ImageDraw.Draw(canvas)
    for j, k in enumerate(cols):
        dr.text((j * w + 3, 3), k, fill="black")
        for i, cid in enumerate(cases):
            p = RUN.ref_path("dev", cid) if k == "reference" else img_path(k, cid)
            if Path(p).exists():
                canvas.paste(Image.open(p).convert("RGB").resize((w, w)), (j * w, 18 + i * w))
    canvas.save(A / "sheet_gsteer.jpg", quality=90)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    A.mkdir(parents=True, exist_ok=True)
    ctx = RUN.Ctx()
    dict(refs=cmd_refs, smoke=cmd_smoke, run=cmd_run, summary=cmd_summary)[sys.argv[1]](ctx)
