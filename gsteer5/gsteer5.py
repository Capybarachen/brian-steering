"""Round 5: a background-only blur direction, extracted by masked difference of means from our own aligned pairs,
then applied only at background positions of mid_block under grounded self-attention. Dev cases for evaluation;
the direction is learned on 24 separate training prompts (seeds 401-424) that are never scored.
Brian Chen with Claude (AI), Dec 2026.

Why. Rounds 1-4: under grounding, Evelyn's NA-RFM direction at mid_block blurs the background but weakly
(gs|mid|m1|cab: blur_x 0.32, 3/10 on target AND preserved); stronger pushes or other layers (attn, late) smear or
add noise to the whole image, subject included. Her direction was learned from whole images (CamEdit pairs) as one
81920-d vector over all 8 x 8 positions, so it pushes subject and background alike. Few-shot concept-extraction
work on diffusion transformers (arXiv 2611.19440) extracts localized concepts with a masked difference of means
over the region where the concept appears and steers only inside a mask taken from an unsteered generation.
Direction. 24 training prompts -> sharp reference (SD 1.5, same sampler) -> subject mask (pareto48 regions) ->
target = background disk-blurred at r 4 px (linear light), subject kept, 2 px feathered seam. Both images are
VAE-encoded, noised with the same noise at 5 DDIM steps (5, 15, 25, 35, 45), and passed through the UNet (cond,
the prompt). u = mean over pairs, steps and background positions of (h_blur - h_sharp) at mid_block output, a
1280-d channel direction, unit-normalized. Pairs 1-18 train u; pairs 19-24 check it (held-out projection test).
Steering (hooked conditional branch only, all 50 steps, grounded in both UNet calls, NA term off):
  h[:, :, p] += w |h[:, :, p]| u m_p,  w = 0.7, m_p = background fraction of position p (subject dilated 16 px);
  x0 = x0_cfg + s (x0_hook - x0_cond), s = 4m (same scale as all earlier rounds).
Arms: bd|m1 bd|m2 bd|m4 (position-masked); bdl|m2 bdl|m4 (+ latent background mask on the update, as gsbg);
      ud|m2 (same u applied at every position: is the spatial mask needed?);
      rd|m2 (random unit 1280-d direction, seed 777, position-masked: is it u or any push?).
Each image scored as generated and |cab (chroma-only colour transfer, round 3). Reference point: gs|mid|m1|cab.

usage (repo root; P48_OUT = the folder with gsteer refs, rules48.json and narfm/; gsteer..gsteer4 in place):
  python steering/gsteer5/gsteer5.py prep      # training refs, pairs, direction, held-out check
  python steering/gsteer5/gsteer5.py smoke     # w = 0 equals plain grounding; hook fires every step
  python steering/gsteer5/gsteer5.py run
  python steering/gsteer5/gsteer5.py summary
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
for _d in ("gsteer", "gsteer2", "gsteer3", "gsteer4"):
    sys.path.insert(0, str(ROOT / "steering" / _d))
import gsteer as G            # noqa: E402
import gsteer2 as G2          # noqa: E402
import gsteer3 as G3          # noqa: E402

C, Mx, PR, RUN = G.C, G.Mx, G.PR, G.RUN
A = C.OUT / "gsteer5"
G.A = A
TRAIN = [
    ("a gray cat sleeping on a sofa, a living room with bookshelves and lamps behind it", "cat"),
    ("a man in a red jacket standing on a hiking trail, mountains and pine trees behind him", "man"),
    ("a bowl of ramen on a wooden counter, a busy noodle shop behind it", "bowl"),
    ("a white goat standing in a farmyard, a wooden barn and fences behind it", "goat"),
    ("a young woman in a green dress, a flower market with many stalls behind her", "woman"),
    ("a blue bicycle parked by a canal, old brick houses and boats behind it", "bicycle"),
    ("a brown teddy bear sitting on a bed, a bedroom with posters and shelves behind it", "teddy bear"),
    ("a black dog running on a beach, waves and rocky cliffs behind it", "dog"),
    ("an orange pumpkin on a porch step, autumn trees and a house behind it", "pumpkin"),
    ("a girl with braids holding a balloon, a fairground with rides behind her", "girl"),
    ("a silver laptop on a desk, an office with windows and plants behind it", "laptop"),
    ("a red apple on a kitchen table, a kitchen with cabinets and jars behind it", "apple"),
    ("a fisherman in a yellow coat on a pier, a harbor with ships behind him", "fisherman"),
    ("a white cup of tea on a garden table, a garden with roses and hedges behind it", "cup"),
    ("a spotted cow standing in a pasture, rolling hills and trees behind it", "cow"),
    ("an elderly woman with glasses reading, a cafe with tables and people behind her", "woman"),
    ("a green backpack on a park bench, a park with paths and trees behind it", "backpack"),
    ("a swan floating on a pond, reeds and willow trees behind it", "swan"),
    ("a wooden chair on a balcony, a city with rooftops behind it", "chair"),
    ("a boy in a blue cap holding a kite, a grassy field and trees behind him", "boy"),
    ("a stack of books on a library table, tall shelves full of books behind it", "books"),
    ("a fox sitting in the snow, a snowy forest behind it", "fox"),
    ("a red umbrella on a rainy street, shops and street lights behind it", "umbrella"),
    ("a cyclist in a helmet on a road, a countryside with fields behind him", "cyclist"),
]
SPLIT_T = "train5"
N_FIT = 18
EXTRACT_STEPS = [5, 15, 25, 35, 45]
R_TARGET = 4.0
_orig_cases = PR.cases


def _cases(split):
    if split == SPLIT_T:
        return [(f"t{i + 1:02d}", p + PR.SUFFIX, n, 401 + i) for i, (p, n) in enumerate(TRAIN)]
    return _orig_cases(split)


PR.cases = _cases
GEN = ["bd|m2", "bd|m1", "bd|m4", "bdl|m2", "bdl|m4", "ud|m2", "rd|m2"]
POST = ["", "|cab"]
FROZEN = dict(gen=GEN, post=POST, w=0.7, s_per_m=G.FROZEN["s_per_m"], r_target=R_TARGET, n_fit=N_FIT,
              extract_steps=EXTRACT_STEPS, na="off", ground="every self-attention layer, both calls, all steps")


# ------------------------------------------------------------------ masks, pairs, direction
def bg_soft(subject, res, dilate=16):
    bg = 1.0 - binary_dilation(subject, iterations=dilate).astype(np.float32)
    k = bg.shape[0] // res
    return bg.reshape(res, k, res, k).mean((1, 3))


def make_pair(a, subject):
    blurred = Mx.disk_blur(a, R_TARGET)
    keep = gaussian_filter(binary_dilation(subject, iterations=2).astype(np.float64), 2.0)[..., None]
    return np.clip(keep * a + (1 - keep) * blurred, 0, 255)


@torch.no_grad()
def encode(sd, a):
    x = torch.from_numpy(a / 127.5 - 1).permute(2, 0, 1)[None].float().to(sd.dev)
    return sd.vae32.encode(x).latent_dist.mean * sd.sf


class Capture:
    def __init__(self, module):
        self.on, self.last = False, None
        module.register_forward_hook(self.fn)

    def fn(self, mod, inp, out):
        if self.on:
            self.last = (out[0] if isinstance(out, tuple) else out).detach().float()
        return out


def mid_module(sd):
    return sd.unet.mid_block


def cmd_prep(ctx):
    A.mkdir(parents=True, exist_ok=True)
    files, cov = RUN.make_refs(ctx, SPLIT_T)
    sd = ctx.sd
    cap = Capture(mid_module(sd))
    diffs, rows = [], []
    for i, (cid, prompt, noun, seed) in enumerate(PR.cases(SPLIT_T)):
        a = Mx.arr(Image.open(RUN.ref_path(SPLIT_T, cid)))
        R = Mx.load_regions(RUN.reg_path(SPLIT_T, cid))
        if R["subj_area"] < 0.005 or R["bg_area"] < 0.02:
            rows.append(dict(case=cid, used=False))
            continue
        b = make_pair(a, R["subject"])
        Image.fromarray(np.concatenate([a, b], 1).astype(np.uint8)).save(A / f"pair_{cid}.jpg", quality=85)
        za, zb = encode(sd, a), encode(sd, b)
        m8 = torch.from_numpy(bg_soft(R["subject"], 8)).to(sd.dev)
        cond = sd.embed([prompt])
        g = torch.Generator().manual_seed(1000 + i)
        per = []
        for kk in EXTRACT_STEPS:
            t = sd.ts[kk]
            a_t = sd.alpha_at(kk)
            n = torch.randn(za.shape, generator=g).to(sd.dev)
            hs = []
            for z0 in (za, zb):
                zt = (a_t ** 0.5 * z0 + (1 - a_t) ** 0.5 * n).to(sd.dt)
                cap.on = True
                sd.eps(zt, t, cond)
                cap.on = False
                hs.append(cap.last[0])
            dpos = (hs[1] - hs[0])                       # 1280 x 8 x 8
            per.append(dict(d=(dpos * m8).sum((1, 2)) / m8.sum(), hs=hs[0], hb=hs[1], m8=m8))
        diffs.append(per)
        rows.append(dict(case=cid, used=True, bg8=float(m8.mean())))
    fit, val = diffs[:N_FIT], diffs[N_FIT:]
    u = torch.stack([p["d"] for pair in fit for p in pair]).mean(0)
    u = u / u.norm()
    per_step = [torch.stack([pair[j]["d"] for pair in fit]).mean(0) for j in range(len(EXTRACT_STEPS))]
    cos_steps = [float(torch.nn.functional.cosine_similarity(x, u, dim=0)) for x in per_step]
    wins, tot = 0, 0
    for pair in val:
        for p in pair:
            m = p["m8"] > 0.5
            ps = torch.einsum("chw,c->hw", p["hs"], u)[m]
            pb = torch.einsum("chw,c->hw", p["hb"], u)[m]
            wins += int((pb > ps).sum())
            tot += int(m.sum())
    rep = dict(n_pairs=len(diffs), n_fit=len(fit), n_val=len(val), cos_step_vs_u=cos_steps,
               heldout_bg_positions_blur_scores_higher=wins / max(tot, 1), heldout_positions=tot, cases=rows)
    torch.save(dict(u=u.cpu(), frozen=FROZEN), A / "bgdir.pt")
    C.jdump(rep, A / "prep.json")
    print(json.dumps({k: v for k, v in rep.items() if k != "cases"}, indent=1))
    print("pairs used:", sum(r["used"] for r in rows), "of", len(rows), " direction saved to", A / "bgdir.pt")


# ------------------------------------------------------------------ steering
class BgHook:
    """h[:, :, p] += w |h[:, :, p]| u m_p on rows [lo, hi) while armed (mid_block output)."""

    def __init__(self, module):
        self.u, self.m, self.w, self.rows, self.applied = None, None, 0.0, None, 0
        module.register_forward_hook(self.fn)

    def fn(self, mod, inp, out):
        if self.u is None or self.rows is None:
            return out
        lo, hi = self.rows
        h = out[lo:hi].float()
        delta = self.w * h.norm(dim=1, keepdim=True) * self.u.view(1, -1, 1, 1) * self.m
        new = out.clone()
        new[lo:hi] = (h + delta).to(out.dtype)
        self.applied += 1
        return new


def get_hook(sd):
    if getattr(sd, "_bghook", None) is None:
        sd._bghook = BgHook(mid_module(sd))
    return sd._bghook


def parse(key):
    fam, m = key.split("|")
    return dict(fam=fam, m=float(m[1:]), pos_mask=fam != "ud", latent_mask=fam == "bdl", rand=fam == "rd")


@torch.no_grad()
def sample(sd, st, cache, prompt, seed, arm, u, R):
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    emb = torch.cat([uncond, cond])
    z = sd.init_latent(seed)
    h = get_hook(sd)
    h.applied = 0
    st["applied"] = 0
    m8 = torch.from_numpy(bg_soft(R["subject"], 8)).to(sd.dev).view(1, 1, 8, 8) if arm["pos_mask"] \
        else torch.ones(1, 1, 8, 8, device=sd.dev)
    m64 = torch.from_numpy(bg_soft(R["subject"], 64)).to(sd.dev).view(1, 1, 64, 64) if arm["latent_mask"] else None
    s = G.FROZEN["s_per_m"] * arm["m"]
    for kk, t in enumerate(sd.ts):
        src = {n: (q.to(sd.dev), k.to(sd.dev)) for n, (q, k) in cache[kk].items()}
        try:
            st.update(mode="inject", src=src)
            out = sd.eps(torch.cat([z, z]), t, emb)
            st.update(src={n: (q[1:2], k[1:2]) for n, (q, k) in src.items()})
            h.u, h.m, h.w, h.rows = u, m8, FROZEN["w"], (0, 1)
            try:
                eh = sd.eps(z, t, cond).float()
            finally:
                h.u, h.rows = None, None
        finally:
            st.update(mode="plain", src={})
        eu, ec = out[:1].float(), out[1:2].float()
        e = eu + C.CFG * (ec - eu)
        a = sd.alpha_at(kk)
        zf = z.float()
        x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
        x0h = (zf - (1 - a) ** 0.5 * eh) / a ** 0.5
        x0c = (zf - (1 - a) ** 0.5 * ec) / a ** 0.5
        upd = s * (x0h - x0c)
        x0 = x0 + (upd if m64 is None else m64 * upd)
        e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
        z = sd.sched.step(e, t, zf).prev_sample.to(sd.dt)
    return sd.to_uint8(z), dict(hook_applied=h.applied, attn_applied=st["applied"])


def load_u(sd):
    d = torch.load(A / "bgdir.pt", weights_only=True)
    u = d["u"].float().to(sd.dev)
    g = torch.Generator().manual_seed(777)
    r = torch.randn(u.numel(), generator=g)
    return u, (r / r.norm()).to(sd.dev)


def cmd_smoke(ctx):
    sd = ctx.sd
    st, layers = G.install(sd)
    u, ur = load_u(sd)
    cid, prompt, noun, seed = G.eligible()[0]
    R = RUN.scorer(ctx, "dev", cid).R
    ref, cache = G.ref_pass(sd, st, prompt, seed)
    z0, i0 = sample(sd, st, cache, prompt, seed, dict(parse("bd|m2"), m=0.0), u, R)
    b2, i2 = sample(sd, st, cache, prompt, seed, parse("bd|m2"), u, R)
    rep = dict(case=cid, strength0_vs_ref=G.mad(z0, ref), bd_m2_vs_ref=G.mad(b2, ref),
               hook_applied=i2["hook_applied"], attn_applied=i2["attn_applied"])
    rep["ok"] = bool(rep["strength0_vs_ref"] < 1.0 and rep["hook_applied"] == C.STEPS
                     and rep["attn_applied"] == 2 * len(layers) * C.STEPS and rep["bd_m2_vs_ref"] > 0.5)
    C.jdump(rep, A / "smoke.json")
    Image.fromarray(np.concatenate([ref, b2], 1)).save(A / "smoke_ref_bd_m2.png")
    print(rep)
    print("smoke ok:", rep["ok"])


def freeze():
    mods = (sys.modules[__name__], G, G2, G3)
    h = hashlib.sha256(b"".join(Path(m.__file__).read_bytes() for m in mods) + (A / "bgdir.pt").read_bytes())
    fp = A / "frozen.json"
    old = C.jload(fp)
    if old is None:
        C.jdump(dict(sha256=h.hexdigest(), frozen=FROZEN, started=time.strftime("%F %T"), **G.env_info()), fp)
    elif old["sha256"] != h.hexdigest():
        raise SystemExit("a script or the direction changed after the plan was frozen; stop")
    print("frozen sha256", h.hexdigest())


def cmd_run(ctx):
    assert C.jload(A / "smoke.json", {}).get("ok"), "run prep and smoke first"
    freeze()
    sd = ctx.sd
    st, layers = G.install(sd)
    u, ur = load_u(sd)
    done = {r["key"] for r in G.records()}
    for cid, prompt, noun, seed in G.eligible():
        mine = [k for k in GEN if f"dev|{cid}|{k}|cab" not in done]
        if not mine:
            continue
        S = RUN.scorer(ctx, "dev", cid)
        ref, cache = G.ref_pass(sd, st, prompt, seed)
        for key in mine:
            arm = parse(key)
            t0 = time.time()
            img, info = sample(sd, st, cache, prompt, seed, arm, ur if arm["rand"] else u, S.R)
            G.score_and_log(ctx, cid, key, img, time.time() - t0, info)
            G.score_and_log(ctx, cid, key + "|cab", G3.colour_ab(img, S.ref), 0.0, info)
        del cache
        torch.cuda.empty_cache()
    print("run complete")


def cmd_summary(ctx):
    recs = G.records()
    R = RUN.rules()
    keys = [g + p for g in GEN for p in POST]
    rows = [G.row(k, [r for r in recs if r["cfg_key"] == k], R) for k in keys if any(r["cfg_key"] == k for r in recs)]
    for r in rows:
        r["gate"] = bool(r["response"] >= 7 and r["resp_and_pres"] >= 7)
    tests = [G.paired(recs, "bd|m2", "rd|m2", "dog_bg"), G.paired(recs, "bd|m2", "ud|m2", "dino_subj"),
             G.paired(recs, "bd|m2", "ud|m2", "dog_bg")]
    tests = [t for t in tests if t["n"]]
    cases = sorted({r["case"] for r in recs})
    C.jdump(dict(frozen=FROZEN, prep=C.jload(A / "prep.json"), rows=rows, paired=tests, cases=cases),
            A / "summary.json")
    print(f"cases {len(cases)}   reference: gs|mid|m1|cab ON+PRES 3, resp+pres 5, blur_x 0.322, subjDINO 0.969")
    for r in sorted(rows, key=lambda r: (-r["on_target_and_pres"], -r["resp_and_pres"])):
        print(f"{r['cfg_key']:12s} ON+PRES={r['on_target_and_pres']:2d} resp+pres={r['resp_and_pres']:2d} "
              f"on={r['on_target']:2d} meas={r['measurable']:2d} r={r['r_med_measurable']:.2f} pres={r['preserved']:2d} "
              f"blur_x={r['blur_x']:.3f} scene={r['scene']:.3f} dE={r['de_med']:.2f} subjDINO={r['dino_subj']:.3f} "
              f"{'gate' if r['gate'] else ''}")
    for t in tests:
        print(f"{t['a']} vs {t['b']} {t['field']}: median diff={t['median_a_minus_b']:+.3f} "
              f"lower={t['a_lower']} higher={t['a_higher']} sign p={t['sign_p']:.3f}")
    sheet(cases)
    print("wrote", A / "summary.json", A / "sheet_gsteer5.jpg")


def sheet(cases, w=160):
    from PIL import ImageDraw
    cols = ["reference", "bd|m1|cab", "bd|m2|cab", "bd|m4|cab", "bdl|m4|cab", "ud|m2|cab", "rd|m2|cab"]
    canvas = Image.new("RGB", (w * len(cols), 18 + w * len(cases)), "white")
    dr = ImageDraw.Draw(canvas)
    for j, k in enumerate(cols):
        dr.text((j * w + 3, 3), k, fill="black")
        for i, cid in enumerate(cases):
            p = RUN.ref_path("dev", cid) if k == "reference" else G.img_path(k, cid)
            if Path(p).exists():
                canvas.paste(Image.open(p).convert("RGB").resize((w, w)), (j * w, 18 + i * w))
    canvas.save(A / "sheet_gsteer5.jpg", quality=90)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    A.mkdir(parents=True, exist_ok=True)
    ctx = RUN.Ctx()
    dict(prep=cmd_prep, smoke=cmd_smoke, run=cmd_run, summary=cmd_summary)[sys.argv[1]](ctx)
