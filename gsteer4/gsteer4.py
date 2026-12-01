"""Round 4 of grounded self-attention + NA-RFM (dev cases only; exploration). Brian Chen with Claude (AI), Dec 2026.

Where we are: on our own 12 new holdout prompts, gs|m0.75|cab (grounded, mid layer, chroma-only colour transfer)
kept the scene with some blur in 8/10 cases (Delta E fixed), but no image reached the requested 3 px blur
(on target AND preserved 0/10); its blur (0.22) is about half of BokehDiff's (0.53). The holdout prompts are now
used, so this round goes back to dev; any winner needs a fresh test set afterwards.
Question: can the blur be made stronger without breaking colour and scene? Two directions:
  1. the steering layer. All rounds so far pushed at mid_block (8 x 8, the layer that sets layout). Evelyn's
     round-48 directions also exist for up_blocks.1.attentions.1 ("attn", 16 x 16) and up_blocks.2.resnets.2
     ("late", 32 x 32), closer to texture. Same w 0.7, s 4m, NA term, grounding.
  2. NA term off with stronger steering. In round 1 the no-NA arm blurred more but shifted colour; the chroma-only
     colour transfer (cab) now fixes colour after generation.
Generation arms (grounded in every self-attention layer at every step):
  gs|mid|m1 gs|mid|m2  gs|attn|m1 gs|attn|m2 gs|attn|m4  gs|late|m1 gs|late|m2 gs|late|m4
  gsna0|mid|m1.5 gsna0|mid|m2 gsna0|mid|m3
Each image is scored as generated and |cab. Primary endpoint: on_target AND preserved. Also printed: how many
images have a measurable blur radius r and its median, since "requested blur attainment" needs r near 3 px.

usage (repo root; P48_OUT = the folder with gsteer refs, rules48.json and narfm/; gsteer..gsteer3 in place):
  python steering/gsteer4/gsteer4.py run
  python steering/gsteer4/gsteer4.py summary
"""
import hashlib, sys, time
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
A = C.OUT / "gsteer4"
G.A = A
GEN = ["gs|mid|m1", "gs|attn|m2", "gs|late|m2", "gsna0|mid|m2", "gs|mid|m2", "gs|attn|m1", "gs|attn|m4",
       "gs|late|m1", "gs|late|m4", "gsna0|mid|m1.5", "gsna0|mid|m3"]
POST = ["", "|cab"]
FROZEN = dict(gen=GEN, post=POST, split="dev")


def parse(key):
    fam, layer, m = key.split("|")
    return dict(layer=layer, m=float(m[1:]), na=fam != "gsna0")


@torch.no_grad()
def sample(sd, st, cache, prompt, seed, arm, d, na, g0):
    """gsteer.sample (grounded in both UNet calls, steering at all steps) at the arm's layer."""
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    emb = torch.cat([uncond, cond])
    z = sd.init_latent(seed)
    h = sd.hook(arm["layer"])
    h.calls = h.applied = 0
    st["applied"] = 0
    s = G.FROZEN["s_per_m"] * arm["m"]
    gam = g0 * arm["m"] if arm["na"] else 0.0
    for kk, t in enumerate(sd.ts):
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
        x0 = x0 + s * (x0h - x0c)
        if gam != 0:
            cls, full = na
            sig, xe = sd.sigma_at(kk), zf / a ** 0.5
            x0 = x0 + gam * (cls.denoise(xe, sig) - full.denoise(xe, sig)).view_as(x0)
        e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
        z = sd.sched.step(e, t, zf).prev_sample.to(sd.dt)
    return sd.to_uint8(z), dict(hook_applied=h.applied, attn_applied=st["applied"], layer=arm["layer"])


def freeze():
    h = hashlib.sha256(b"".join(Path(m.__file__).read_bytes()
                                for m in (sys.modules[__name__], G, G2, G3))).hexdigest()
    fp = A / "frozen.json"
    old = C.jload(fp)
    if old is None:
        C.jdump(dict(sha256=h, frozen=FROZEN, started=time.strftime("%F %T"), **G.env_info()), fp)
    elif old["sha256"] != h:
        raise SystemExit("a script changed after the plan was frozen; stop")
    print("frozen sha256", h)


def cmd_smoke(ctx):
    """gs|mid|m2 here must equal gsteer's gs|m2 exactly (same arithmetic), and every layer's hook must fire."""
    sd = ctx.sd
    st, layers = G.install(sd)
    G.load_steer(ctx)
    na, g0 = ctx.na, G.gamma0()
    cid, prompt, noun, seed = G.eligible()[0]
    ref, cache = G.ref_pass(sd, st, prompt, seed)
    dm = ctx.dirs["mid"].float().reshape(-1).cuda()
    a, _ = G.sample(sd, st, cache, prompt, seed, G.parse("gs|m2"), dm, na, g0)
    b, ib = sample(sd, st, cache, prompt, seed, parse("gs|mid|m2"), dm, na, g0)
    rep = dict(case=cid, mid_vs_gsteer=G.mad(a, b), hooks={})
    for layer in ("attn", "late"):
        dl = ctx.dirs[layer].float().reshape(-1).cuda()
        img, info = sample(sd, st, cache, prompt, seed, parse(f"gs|{layer}|m2"), dl, na, g0)
        rep["hooks"][layer] = dict(applied=info["hook_applied"], vs_ref=G.mad(img, ref))
    rep["ok"] = bool(rep["mid_vs_gsteer"] == 0 and all(v["applied"] == C.STEPS for v in rep["hooks"].values()))
    A.mkdir(parents=True, exist_ok=True)
    C.jdump(rep, A / "smoke.json")
    print(rep)
    print("smoke ok:", rep["ok"])


def cmd_run(ctx):
    assert C.jload(A / "smoke.json", {}).get("ok"), "run smoke first"
    freeze()
    sd = ctx.sd
    st, layers = G.install(sd)
    G.load_steer(ctx)
    na, g0 = ctx.na, G.gamma0()
    dirs = {k: ctx.dirs[k].float().reshape(-1).cuda() for k in ("mid", "attn", "late")}
    done = {r["key"] for r in G.records()}
    for cid, prompt, noun, seed in G.eligible():
        mine = [k for k in GEN if f"dev|{cid}|{k}|cab" not in done]
        if not mine:
            continue
        ref, cache = G.ref_pass(sd, st, prompt, seed)
        S = RUN.scorer(ctx, "dev", cid)
        for key in mine:
            arm = parse(key)
            t0 = time.time()
            img, info = sample(sd, st, cache, prompt, seed, arm, dirs[arm["layer"]], na, g0)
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
    cases = sorted({r["case"] for r in recs})
    C.jdump(dict(frozen=FROZEN, rows=rows, cases=cases), A / "summary.json")
    print(f"cases {len(cases)}   reference points: gs|m0.75|cab dev blur_x 0.265, BokehDiff 0.525")
    for r in sorted(rows, key=lambda r: (-r["on_target_and_pres"], -r["resp_and_pres"])):
        print(f"{r['cfg_key']:18s} ON+PRES={r['on_target_and_pres']:2d} resp+pres={r['resp_and_pres']:2d} "
              f"on={r['on_target']:2d} meas={r['measurable']:2d} r={r['r_med_measurable']:.2f} pres={r['preserved']:2d} "
              f"blur_x={r['blur_x']:.3f} scene={r['scene']:.3f} dE={r['de_med']:.2f} subjDINO={r['dino_subj']:.3f} "
              f"{'gate' if r['gate'] else ''}")
    sheet(cases)
    print("wrote", A / "summary.json", A / "sheet_gsteer4.jpg")


def sheet(cases, w=160):
    from PIL import ImageDraw
    cols = ["reference", "gs|mid|m1|cab", "gs|attn|m2|cab", "gs|attn|m4|cab", "gs|late|m2|cab", "gs|late|m4|cab",
            "gsna0|mid|m2|cab", "gsna0|mid|m3|cab"]
    canvas = Image.new("RGB", (w * len(cols), 18 + w * len(cases)), "white")
    dr = ImageDraw.Draw(canvas)
    for j, k in enumerate(cols):
        dr.text((j * w + 3, 3), k, fill="black")
        for i, cid in enumerate(cases):
            p = RUN.ref_path("dev", cid) if k == "reference" else G.img_path(k, cid)
            if Path(p).exists():
                canvas.paste(Image.open(p).convert("RGB").resize((w, w)), (j * w, 18 + i * w))
    canvas.save(A / "sheet_gsteer4.jpg", quality=90)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    A.mkdir(parents=True, exist_ok=True)
    ctx = RUN.Ctx()
    dict(smoke=cmd_smoke, run=cmd_run, summary=cmd_summary)[sys.argv[1]](ctx)
