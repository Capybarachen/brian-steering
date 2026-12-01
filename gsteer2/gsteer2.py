"""Round 2 of grounded self-attention + NA-RFM (follows gsteer.py; same refs, scorer and rules). Brian Chen with
Claude (AI), Dec 2026.

gsteer (round 1) found: grounding keeps the layout (m2: scene 0.55 -> 0.19, IoU 0.57 -> 0.96, blur kept) and the
learned direction blurs where a random one does not, but every image still fails Delta E > 4 (colour shift) and
from m4 the subject blurs too. This round tests two fixes and a finer strength grid:
  colour transfer  post-hoc, global, per image: match the output's Lab channel statistics to the reference's.
                   ct  = mean and standard deviation (Reinhard);  ctm = mean only.
                   Global statistics only: no spatial low-pass matching (that would copy the metric's own filter).
  background only  the steering update (s (x0_hook - x0_cond) + NA term) is multiplied in latent space by a
                   background mask: 1 - the reference's subject mask dilated by 16 px, averaged to 64 x 64.
                   The subject mask is the scorer's own region of the reference (available at generation time,
                   since the reference is generated first); this is stated as a limitation.
Generation arms (all grounded in every self-attention layer at every step, NA on, layer mid, w 0.7, s 4m):
  gs|m1 gs|m2 gs|m3          steered at all steps
  gsml|m2 gsml|m3            steered at steps 17-49
  gsbg|m2 gsbg|m4 gsbg|m6    steered at all steps, background-masked update
Each image is scored three times: as generated, |ct and |ctm. Primary endpoint unchanged: on_target AND preserved.

usage (repo root; P48_OUT = the gsteer folder that already has refs, rules48.json and narfm/):
  python steering/gsteer2/gsteer2.py smoke
  python steering/gsteer2/gsteer2.py run
  python steering/gsteer2/gsteer2.py summary
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "steering" / "gsteer"))
import gsteer as G            # noqa: E402

C, Mx, RUN = G.C, G.Mx, G.RUN

A = C.OUT / "gsteer2"
G.A = A                       # gsteer's record/image helpers write here
GEN = ["gs|m2", "gsbg|m4", "gs|m1", "gs|m3", "gsml|m2", "gsml|m3", "gsbg|m2", "gsbg|m6"]
POST = ["", "|ct", "|ctm"]
FROZEN = dict(gen=GEN, post=POST, dilate_px=16, mask_res=64, base="gsteer FROZEN (layer, w, s, gamma, grounding)")


# ------------------------------------------------------------------ colour transfer
def to_lab(a):
    return Mx._lab(a)


def from_lab(lab):
    fy = (lab[..., 0] + 16) / 116
    fx, fz = fy + lab[..., 1] / 500, fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    xyz = np.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    lin = np.clip(xyz @ np.linalg.inv(M).T, 0, 1)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(srgb * 255, 0, 255)


def colour_transfer(out, ref, std=True):
    lo, lr = to_lab(out.astype(np.float64)), to_lab(ref.astype(np.float64))
    mo, mr = lo.reshape(-1, 3).mean(0), lr.reshape(-1, 3).mean(0)
    if std:
        so, sr = lo.reshape(-1, 3).std(0) + 1e-6, lr.reshape(-1, 3).std(0)
        lo = (lo - mo) / so * sr + mr
    else:
        lo = lo - mo + mr
    return np.round(from_lab(lo)).astype(np.uint8)


# ------------------------------------------------------------------ background mask and sampler
def bg_mask(R, dev):
    subj = binary_dilation(R["subject"], iterations=FROZEN["dilate_px"])
    bg = 1.0 - subj.astype(np.float32)
    k = bg.shape[0] // FROZEN["mask_res"]
    m = bg.reshape(FROZEN["mask_res"], k, FROZEN["mask_res"], k).mean((1, 3))
    return torch.from_numpy(m).to(dev).view(1, 1, *m.shape)


@torch.no_grad()
def sample(sd, st, cache, prompt, seed, arm, d, na, g0, mask=None):
    """gsteer.sample with the steering update multiplied by `mask` (latent resolution) when given."""
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    emb = torch.cat([uncond, cond])
    z = sd.init_latent(seed)
    h = sd.hook(G.FROZEN["layer"])
    h.calls = h.applied = 0
    st["applied"] = 0
    s = G.FROZEN["s_per_m"] * arm["m"]
    gam = g0 * arm["m"] if arm["na"] else 0.0
    steps = set(arm["steps"])
    for kk, t in enumerate(sd.ts):
        on = kk in steps
        src = None
        if arm["ground"] and kk < G.FROZEN["ground_steps"]:
            src = {n: (q.to(sd.dev), k.to(sd.dev)) for n, (q, k) in cache[kk].items()}
        try:
            st.update(mode="inject" if src else "plain", src=src or {})
            out = sd.eps(torch.cat([z, z]), t, emb)
            if on:
                if src:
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
        if on:
            x0h = (zf - (1 - a) ** 0.5 * eh) / a ** 0.5
            x0c = (zf - (1 - a) ** 0.5 * ec) / a ** 0.5
            rfm_term = s * (x0h - x0c)
            x0 = x0 + (rfm_term if mask is None else mask * rfm_term)
            if gam != 0:
                cls, full = na
                sig, xe = sd.sigma_at(kk), zf / a ** 0.5
                na_term = gam * (cls.denoise(xe, sig) - full.denoise(xe, sig)).view_as(x0)
                x0 = x0 + (na_term if mask is None else mask * na_term)
        e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
        z = sd.sched.step(e, t, zf).prev_sample.to(sd.dt)
    return sd.to_uint8(z), dict(hook_applied=h.applied, attn_applied=st["applied"])


def gen_one(ctx, sd, st, cache, cid, prompt, seed, key, d, na, g0):
    arm = G.parse(key.replace("gsbg", "gs"))
    mask = bg_mask(RUN.scorer(ctx, "dev", cid).R, sd.dev) if key.startswith("gsbg") else None
    return sample(sd, st, cache, prompt, seed, arm, d, na, g0, mask)


def score_all(ctx, cid, key, img, wall, info):
    ref = RUN.scorer(ctx, "dev", cid).ref
    G.score_and_log(ctx, cid, key, img, wall, info)
    G.score_and_log(ctx, cid, key + "|ct", colour_transfer(img, ref, True), 0.0, info)
    G.score_and_log(ctx, cid, key + "|ctm", colour_transfer(img, ref, False), 0.0, info)


# ------------------------------------------------------------------ commands
def cmd_smoke(ctx):
    sd = ctx.sd
    st, layers = G.install(sd)
    d, dr, na = G.load_steer(ctx)
    g0 = G.gamma0()
    cid, prompt, noun, seed = G.eligible()[0]
    ref, cache = G.ref_pass(sd, st, prompt, seed)
    S = RUN.scorer(ctx, "dev", cid)
    a, _ = G.sample(sd, st, cache, prompt, seed, G.parse("gs|m2"), d, na, g0)
    b, _ = sample(sd, st, cache, prompt, seed, G.parse("gs|m2"), d, na, g0, None)
    ones = torch.ones(1, 1, 64, 64, device=sd.dev)
    c, _ = sample(sd, st, cache, prompt, seed, G.parse("gs|m2"), d, na, g0, ones)
    zeros = torch.zeros(1, 1, 64, 64, device=sd.dev)
    z0, _ = sample(sd, st, cache, prompt, seed, G.parse("gs|m2"), d, na, g0, zeros)
    t0 = time.time()
    bg, _ = gen_one(ctx, sd, st, cache, cid, prompt, seed, "gsbg|m4", d, na, g0)
    t_gen = time.time() - t0
    m = bg_mask(S.R, sd.dev)
    prev = C.OUT / "gsteer" / "images" / "gs_m2" / f"{cid}.png"
    rep = dict(case=cid, ours_vs_gsteer_sample=G.mad(a, b), mask_ones_vs_none=G.mad(b, c),
               mask_zeros_vs_ref=G.mad(z0, ref), round1_image_vs_now=G.mad(np.asarray(Image.open(prev)), a)
               if prev.exists() else None, mask_bg_fraction=float(m.mean()),
               ct_identity=G.mad(colour_transfer(ref, ref), ref), ctm_identity=G.mad(colour_transfer(ref, ref, False), ref),
               de_gs_m2=Mx.delta_e(S.ref, a.astype(np.float64)),
               de_gs_m2_ct=Mx.delta_e(S.ref, colour_transfer(a, S.ref).astype(np.float64)),
               seconds_per_gen=t_gen, estimated_minutes=t_gen * len(GEN) * len(G.eligible()) / 60 * 1.6)
    rep["ok"] = bool(rep["ours_vs_gsteer_sample"] == 0 and rep["mask_ones_vs_none"] == 0
                     and rep["mask_zeros_vs_ref"] < 1.0 and rep["ct_identity"] < 1.0)
    A.mkdir(parents=True, exist_ok=True)
    C.jdump(rep, A / "smoke.json")
    Image.fromarray(np.concatenate([ref, a, colour_transfer(a, S.ref), bg], 1)).save(A / "smoke_ref_gs_ct_bg.png")
    print(json.dumps(rep, indent=1))
    print(f"\nsmoke ok: {rep['ok']}   estimated minutes: {rep['estimated_minutes']:.0f}")


def freeze():
    h = hashlib.sha256(Path(__file__).read_bytes() + Path(G.__file__).read_bytes()).hexdigest()
    fp = A / "frozen.json"
    old = C.jload(fp)
    if old is None:
        C.jdump(dict(sha256=h, frozen=FROZEN, started=time.strftime("%F %T"), **G.env_info()), fp)
    elif old["sha256"] != h:
        raise SystemExit("gsteer2.py or gsteer.py changed after the plan was frozen; stop")
    print("frozen sha256", h)


def cmd_run(ctx):
    smk = C.jload(A / "smoke.json")
    assert smk and smk["ok"], "run smoke first"
    freeze()
    sd = ctx.sd
    st, layers = G.install(sd)
    d, dr, na = G.load_steer(ctx)
    g0 = G.gamma0()
    done = {r["key"] for r in G.records()}
    for cid, prompt, noun, seed in G.eligible():
        mine = [k for k in GEN if f"dev|{cid}|{k}|ctm" not in done]
        if not mine:
            continue
        ref, cache = G.ref_pass(sd, st, prompt, seed)
        for key in mine:
            t0 = time.time()
            img, info = gen_one(ctx, sd, st, cache, cid, prompt, seed, key, d, na, g0)
            score_all(ctx, cid, key, img, time.time() - t0, info)
        del cache
        torch.cuda.empty_cache()
    print("run complete")


def cmd_summary(ctx):
    recs = G.records()
    R = RUN.rules()
    keys = [g + p for g in GEN for p in POST]
    rows = [G.row(k, [r for r in recs if r["cfg_key"] == k], R) for k in keys if any(r["cfg_key"] == k for r in recs)]
    tests = []
    for g in GEN:
        tests += [G.paired(recs, g + "|ct", g, f) for f in ("de", "scene", "dog_bg")]
    for m in (2,):
        tests += [G.paired(recs, f"gsbg|m{m}", f"gs|m{m}", f) for f in ("dog_bg", "scene", "de", "dino_subj")]
    tests = [t for t in tests if t["n"]]
    cases = sorted({r["case"] for r in recs})
    C.jdump(dict(frozen=FROZEN, rows=rows, paired=tests, cases=cases), A / "summary.json")
    print(f"cases {len(cases)}  primary = on_target AND preserved")
    for r in rows:
        print(f"{r['cfg_key']:14s} ON+PRES={r['on_target_and_pres']:2d} resp+pres={r['resp_and_pres']:2d} "
              f"pres={r['preserved']:2d} on={r['on_target']:2d} blur_x={r['blur_x']:.3f} scene={r['scene']:.3f} "
              f"dE={r['de_med']:.2f} subjDINO={r['dino_subj']:.3f} fails={r['fail_counts']}")
    for t in tests:
        print(f"{t['a']} vs {t['b']} {t['field']}: median diff={t['median_a_minus_b']:+.3f} "
              f"lower={t['a_lower']} higher={t['a_higher']} sign p={t['sign_p']:.3f}")
    sheet(cases)
    print("wrote", A / "summary.json", A / "sheet_gsteer2.jpg")


def sheet(cases, w=160):
    from PIL import ImageDraw
    cols = ["reference", "gs|m2", "gs|m2|ct", "gs|m3|ct", "gsml|m3|ct", "gsbg|m4", "gsbg|m4|ct", "gsbg|m6|ct"]
    canvas = Image.new("RGB", (w * len(cols), 18 + w * len(cases)), "white")
    dr = ImageDraw.Draw(canvas)
    for j, k in enumerate(cols):
        dr.text((j * w + 3, 3), k, fill="black")
        for i, cid in enumerate(cases):
            p = RUN.ref_path("dev", cid) if k == "reference" else G.img_path(k, cid)
            if Path(p).exists():
                canvas.paste(Image.open(p).convert("RGB").resize((w, w)), (j * w, 18 + i * w))
    canvas.save(A / "sheet_gsteer2.jpg", quality=90)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    A.mkdir(parents=True, exist_ok=True)
    ctx = RUN.Ctx()
    dict(smoke=cmd_smoke, run=cmd_run, summary=cmd_summary)[sys.argv[1]](ctx)
