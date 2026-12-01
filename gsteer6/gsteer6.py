"""Round 6: grounded self-attention + Evelyn's NA-RFM (mid) + a low-frequency latent lock (dev cases, exploration).
Brian Chen with Claude (AI), Dec 2026.

Why. Round 3 (gs, mid, chroma-only colour transfer): as strength grows, blur grows and Delta E grows almost in
step. d01, d08 and d11 reach the 3 px target at m1 but fail preservation on Delta E alone (4.1-4.4, limit 4), even
AFTER the global colour transfer: the remaining shift is local. Blur removes high spatial frequencies; colour and
layout live in low ones. So: before every UNet call, pull the target latent's low frequencies toward the reference
trajectory's latent at the same step, and leave high frequencies free for the blur (Dynamic Frequency Modulation,
arXiv 2602.10662, as already implemented in newctl52's freq_blend):
  F(z) <- w F(z_ref) + (1 - w) F(z),   w(t, f) = c(t) exp(-(|f| / |f|max)^2 / (2 (alpha sigma)^2))
  c(t) = exp((t - T) / T) (DFM, strong early, 0.37 late) or c = 1 ("flat": the same lock at every step).
Locks:  dfm05 = alpha 0.5, sigma 0.4 (newctl52's selected setting)
        dfm02 = alpha 0.2, sigma 0.4 (narrower: colour and coarse layout only)
        flat02 = alpha 0.2, sigma 0.4, c = 1
Generation arms (grounded in every self-attention layer at every step, NA on, layer mid, w 0.7, s 4m):
  gs|m1 (no lock, paired baseline) and {dfm05, dfm02, flat02} x {m1, m1.5, m2}
Each image scored as generated and |cab. Primary endpoint: on_target AND preserved. Also printed: the oracle over
strengths per lock (best strength chosen per case: an upper bound, not a method).
Caveat: Delta E is itself a low-pass colour difference, so a low-frequency lock helps it by design; read the
sheet to judge whether the blur is real.

usage (repo root; P48_OUT = the folder with gsteer refs, rules48.json and narfm/; gsteer..gsteer3 in place):
  python steering/gsteer6/gsteer6.py smoke
  python steering/gsteer6/gsteer6.py run
  python steering/gsteer6/gsteer6.py summary
"""
import collections, hashlib, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for _d in ("gsteer", "gsteer2", "gsteer3"):
    sys.path.insert(0, str(ROOT / "steering" / _d))
import gsteer as G            # noqa: E402
import gsteer2 as G2          # noqa: E402
import gsteer3 as G3          # noqa: E402

C, Mx, RUN = G.C, G.Mx, G.RUN
A = C.OUT / "gsteer6"
G.A = A
LOCKS = dict(none=None, dfm05=dict(alpha=0.5, sigma=0.4, flat=False), dfm02=dict(alpha=0.2, sigma=0.4, flat=False),
             flat02=dict(alpha=0.2, sigma=0.4, flat=True))
GEN = ["gs|none|m1"] + [f"gs|{lk}|m{m}" for lk in ("dfm05", "dfm02", "flat02") for m in ("1", "1.5", "2")]
POST = ["", "|cab"]
FROZEN = dict(gen=GEN, post=POST, locks=LOCKS, split="dev")
_DN = {}


def freq_blend(z_tgt, z_ref, t, alpha, sigma, flat, T=1000.0):
    H, W = z_tgt.shape[-2:]
    key = (H, W, str(z_tgt.device))
    if key not in _DN:
        yy, xx = torch.meshgrid(torch.arange(H) - H // 2, torch.arange(W) - W // 2, indexing="ij")
        dd = (yy.double() ** 2 + xx.double() ** 2).sqrt()
        _DN[key] = (dd / dd.max()).to(z_tgt.device)
    dn = _DN[key]
    c = 1.0 if flat else float(np.exp((float(t) - T) / T))
    w = c * torch.exp(-dn ** 2 / (2 * (alpha * sigma) ** 2))
    ft = torch.fft.fftshift(torch.fft.fft2(z_tgt.double()), dim=(-2, -1))
    fr = torch.fft.fftshift(torch.fft.fft2(z_ref.double()), dim=(-2, -1))
    f = w * fr + (1 - w) * ft
    return torch.fft.ifft2(torch.fft.ifftshift(f, dim=(-2, -1))).real.to(z_tgt.dtype)


@torch.no_grad()
def ref_pass(sd, st, prompt, seed):
    """gsteer.ref_pass that also keeps the reference latent entering every step."""
    emb = torch.cat([sd.embed([""]), sd.embed([prompt])])
    z = sd.init_latent(seed)
    cache, zs = [], []
    for kk, t in enumerate(sd.ts):
        zs.append(z.clone())
        st.update(mode="record", rec={})
        out = sd.eps(torch.cat([z, z]), t, emb)
        cache.append({n: (q.cpu(), k.cpu()) for n, (q, k) in st["rec"].items()})
        z = G._cfg_step(sd, z, out, kk, t)
    st.update(mode="plain", rec={})
    return sd.to_uint8(z), cache, zs


def parse(key):
    fam, lock, m = key.split("|")
    return dict(lock=LOCKS[lock], m=float(m[1:]))


@torch.no_grad()
def sample(sd, st, cache, zs, prompt, seed, arm, d, na, g0):
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    emb = torch.cat([uncond, cond])
    z = sd.init_latent(seed)
    h = sd.hook("mid")
    h.calls = h.applied = 0
    st["applied"] = 0
    s, gam = G.FROZEN["s_per_m"] * arm["m"], g0 * arm["m"]
    blends = 0
    for kk, t in enumerate(sd.ts):
        if arm["lock"] is not None:
            z = freq_blend(z, zs[kk], t, **arm["lock"])
            blends += 1
        src = {n: (q.to(sd.dev), k.to(sd.dev)) for n, (q, k) in cache[kk].items()}
        try:
            st.update(mode="inject", src=src)
            out = sd.eps(torch.cat([z, z]), t, emb)
            st.update(src={n: (q[1:2], k[1:2]) for n, (q, k) in src.items()})
            h.d, h.w, h.rows = d, G.FROZEN["w"], (0, 1)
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
        x0h = (zf - (1 - a) ** 0.5 * eh) / a ** 0.5
        x0c = (zf - (1 - a) ** 0.5 * ec) / a ** 0.5
        rfm_term = s * (x0h - x0c)
        x0 = x0 + rfm_term
        if gam != 0:
            cls, full = na
            sig, xe = sd.sigma_at(kk), zf / a ** 0.5
            na_term = gam * (cls.denoise(xe, sig) - full.denoise(xe, sig)).view_as(x0)
            x0 = x0 + na_term
        e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
        z = sd.sched.step(e, t, zf).prev_sample.to(sd.dt)
    return sd.to_uint8(z), dict(hook_applied=h.applied, attn_applied=st["applied"], blends=blends)


def cmd_smoke(ctx):
    sd = ctx.sd
    st, layers = G.install(sd)
    d, dr, na = G.load_steer(ctx)
    g0 = G.gamma0()
    cid, prompt, noun, seed = G.eligible()[0]
    ref, cache, zs = ref_pass(sd, st, prompt, seed)
    a, _ = G.sample(sd, st, cache, prompt, seed, G.parse("gs|m1"), d, na, g0)
    b, _ = sample(sd, st, cache, zs, prompt, seed, parse("gs|none|m1"), d, na, g0)
    z0, i0 = sample(sd, st, cache, zs, prompt, seed, dict(parse("gs|dfm05|m1"), m=0.0), d, na, g0)
    l1, i1 = sample(sd, st, cache, zs, prompt, seed, parse("gs|dfm05|m1"), d, na, g0)
    rep = dict(case=cid, nolock_vs_gsteer=G.mad(a, b), lock_strength0_vs_ref=G.mad(z0, ref), lock_m1_vs_ref=G.mad(l1, ref),
               nolock_m1_vs_ref=G.mad(b, ref), blends=i1["blends"], hook_applied=i1["hook_applied"])
    rep["ok"] = bool(rep["nolock_vs_gsteer"] == 0 and rep["lock_strength0_vs_ref"] < 1.0 and rep["blends"] == C.STEPS
                     and rep["hook_applied"] == C.STEPS)
    A.mkdir(parents=True, exist_ok=True)
    C.jdump(rep, A / "smoke.json")
    Image.fromarray(np.concatenate([ref, b, l1], 1)).save(A / "smoke_ref_nolock_lock.png")
    print(rep)
    print("smoke ok:", rep["ok"])


def freeze():
    h = hashlib.sha256(b"".join(Path(m.__file__).read_bytes() for m in (sys.modules[__name__], G, G2, G3))).hexdigest()
    fp = A / "frozen.json"
    old = C.jload(fp)
    if old is None:
        C.jdump(dict(sha256=h, frozen=FROZEN, started=time.strftime("%F %T"), **G.env_info()), fp)
    elif old["sha256"] != h:
        raise SystemExit("a script changed after the plan was frozen; stop")
    print("frozen sha256", h)


def cmd_run(ctx):
    assert C.jload(A / "smoke.json", {}).get("ok"), "run smoke first"
    freeze()
    sd = ctx.sd
    st, layers = G.install(sd)
    d, dr, na = G.load_steer(ctx)
    g0 = G.gamma0()
    done = {r["key"] for r in G.records()}
    for cid, prompt, noun, seed in G.eligible():
        mine = [k for k in GEN if f"dev|{cid}|{k}|cab" not in done]
        if not mine:
            continue
        S = RUN.scorer(ctx, "dev", cid)
        ref, cache, zs = ref_pass(sd, st, prompt, seed)
        for key in mine:
            t0 = time.time()
            img, info = sample(sd, st, cache, zs, prompt, seed, parse(key), d, na, g0)
            G.score_and_log(ctx, cid, key, img, time.time() - t0, info)
            G.score_and_log(ctx, cid, key + "|cab", G3.colour_ab(img, S.ref), 0.0, info)
        del cache, zs
        torch.cuda.empty_cache()
    print("run complete")


def cmd_summary(ctx):
    recs = list(G.records())
    R = RUN.rules()
    keys = [g + p for g in GEN for p in POST]
    rows = [G.row(k, [r for r in recs if r["cfg_key"] == k], R) for k in keys if any(r["cfg_key"] == k for r in recs)]
    oracle = {}
    for lk in ("dfm05", "dfm02", "flat02"):
        for post in POST:
            by = collections.defaultdict(list)
            for r in recs:
                if r["cfg_key"].startswith(f"gs|{lk}|") and r["cfg_key"].endswith(post) and \
                        (post or not r["cfg_key"].endswith("|cab")):
                    by[r["case"]].append(bool(r["on_target"]) and bool(r["preserved"]))
            oracle[lk + post] = sum(any(v) for v in by.values())
    tests = [G.paired(recs, f"gs|{lk}|m1|cab", "gs|none|m1|cab", f) for lk in ("dfm05", "dfm02", "flat02")
             for f in ("de", "dog_bg", "scene")]
    tests = [t for t in tests if t["n"]]
    cases = sorted({r["case"] for r in recs})
    C.jdump(dict(frozen=FROZEN, rows=rows, oracle=oracle, paired=tests, cases=cases), A / "summary.json")
    print(f"cases {len(cases)}   round-3 reference: gs|m1|cab ON+PRES 3, gs|m0.75|cab resp+pres 8")
    for r in sorted(rows, key=lambda r: (-r["on_target_and_pres"], -r["resp_and_pres"])):
        print(f"{r['cfg_key']:18s} ON+PRES={r['on_target_and_pres']:2d} resp+pres={r['resp_and_pres']:2d} "
              f"on={r['on_target']:2d} pres={r['preserved']:2d} blur_x={r['blur_x']:.3f} scene={r['scene']:.3f} "
              f"dE={r['de_med']:.2f} dE_only={r['fail_de_only']} subjDINO={r['dino_subj']:.3f}")
    print("oracle over m1/m1.5/m2 (upper bound, not a method):", oracle)
    for t in tests:
        print(f"{t['a']} vs {t['b']} {t['field']}: median diff={t['median_a_minus_b']:+.3f} "
              f"lower={t['a_lower']} higher={t['a_higher']} sign p={t['sign_p']:.3f}")
    sheet(cases)
    print("wrote", A / "summary.json", A / "sheet_gsteer6.jpg")


def sheet(cases, w=160):
    from PIL import ImageDraw
    cols = ["reference", "gs|none|m1|cab", "gs|dfm05|m1|cab", "gs|dfm05|m2|cab", "gs|dfm02|m1|cab",
            "gs|dfm02|m2|cab", "gs|flat02|m1|cab", "gs|flat02|m2|cab"]
    canvas = Image.new("RGB", (w * len(cols), 18 + w * len(cases)), "white")
    dr = ImageDraw.Draw(canvas)
    for j, k in enumerate(cols):
        dr.text((j * w + 3, 3), k, fill="black")
        for i, cid in enumerate(cases):
            p = RUN.ref_path("dev", cid) if k == "reference" else G.img_path(k, cid)
            if Path(p).exists():
                canvas.paste(Image.open(p).convert("RGB").resize((w, w)), (j * w, 18 + i * w))
    canvas.save(A / "sheet_gsteer6.jpg", quality=90)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    A.mkdir(parents=True, exist_ok=True)
    ctx = RUN.Ctx()
    dict(smoke=cmd_smoke, run=cmd_run, summary=cmd_summary)[sys.argv[1]](ctx)
