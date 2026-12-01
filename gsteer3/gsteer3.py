"""Round 3 of grounded self-attention + NA-RFM (dev cases only; the 12 confirm prompts stay ungenerated, as in
pareto48's rules, until a configuration passes the dev gate). Brian Chen with Claude (AI), Dec 2026.

Round 2 found: strength m1 keeps colour close (median Delta E 4.2) and full colour transfer (ct, Lab mean + std)
gives 3/10 on target AND preserved, but ct also undoes part of the blur (blur_x 0.32 -> 0.20): matching the
lightness standard deviation restores global contrast. Mean-only transfer (ctm) keeps the blur but fixes less.
This round:
  1. a finer strength grid around m1, with steering at all steps and at steps 17-49 only, and background-only;
  2. a third colour fix, cab: chroma (a, b) mean and std matched, lightness mean only (lightness contrast, which
     carries the blur, is left alone);
  3. the pareto48 dev gate printed per configuration: >= 7/10 respond AND >= 7/10 respond and preserved.
Generation arms (grounded in every self-attention layer at every step, NA on, layer mid, w 0.7, s 4m):
  gs|m0.5 gs|m0.75 gs|m1 gs|m1.25 gs|m1.5      steered at all steps
  gsml|m1 gsml|m1.5 gsml|m2                    steered at steps 17-49
  gsbg|m1 gsbg|m1.5                            background-masked update
Each image is scored as generated, |ct, |ctm and |cab. Primary endpoint unchanged: on_target AND preserved.

usage (repo root; P48_OUT = the folder with gsteer refs, rules48.json and narfm/; gsteer and gsteer2 in place):
  python steering/gsteer3/gsteer3.py run
  python steering/gsteer3/gsteer3.py summary
"""
import hashlib, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "steering" / "gsteer"))
sys.path.insert(0, str(ROOT / "steering" / "gsteer2"))
import gsteer as G            # noqa: E402
import gsteer2 as G2          # noqa: E402

C, Mx, RUN = G.C, G.Mx, G.RUN
A = C.OUT / "gsteer3"
G.A = A
GEN = ["gs|m1", "gs|m0.5", "gs|m0.75", "gs|m1.25", "gs|m1.5", "gsml|m1", "gsml|m1.5", "gsml|m2", "gsbg|m1",
       "gsbg|m1.5"]
POST = ["", "|ct", "|ctm", "|cab"]
FROZEN = dict(gen=GEN, post=POST, split="dev", gate="respond >= 7 and respond_and_preserved >= 7 of 10")


def colour_ab(out, ref):
    lo, lr = G2.to_lab(out.astype(np.float64)), G2.to_lab(ref.astype(np.float64))
    fo, fr = lo.reshape(-1, 3), lr.reshape(-1, 3)
    mo, mr, so, sr = fo.mean(0), fr.mean(0), fo.std(0) + 1e-6, fr.std(0)
    lo[..., 0] = lo[..., 0] - mo[0] + mr[0]
    lo[..., 1:] = (lo[..., 1:] - mo[1:]) / so[1:] * sr[1:] + mr[1:]
    return np.round(G2.from_lab(lo)).astype(np.uint8)


def score_all(ctx, cid, key, img, wall, info):
    ref = RUN.scorer(ctx, "dev", cid).ref
    G.score_and_log(ctx, cid, key, img, wall, info)
    G.score_and_log(ctx, cid, key + "|ct", G2.colour_transfer(img, ref, True), 0.0, info)
    G.score_and_log(ctx, cid, key + "|ctm", G2.colour_transfer(img, ref, False), 0.0, info)
    G.score_and_log(ctx, cid, key + "|cab", colour_ab(img, ref), 0.0, info)


def freeze():
    h = hashlib.sha256(b"".join(Path(m.__file__).read_bytes() for m in (sys.modules[__name__], G, G2))).hexdigest()
    fp = A / "frozen.json"
    old = C.jload(fp)
    if old is None:
        C.jdump(dict(sha256=h, frozen=FROZEN, started=time.strftime("%F %T"), **G.env_info()), fp)
    elif old["sha256"] != h:
        raise SystemExit("a script changed after the plan was frozen; stop")
    print("frozen sha256", h)


def cmd_run(ctx):
    assert C.jload(C.OUT / "gsteer2" / "smoke.json", {}).get("ok"), "run gsteer2 smoke first"
    A.mkdir(parents=True, exist_ok=True)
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
        ref, cache = G.ref_pass(sd, st, prompt, seed)
        for key in mine:
            t0 = time.time()
            img, info = G2.gen_one(ctx, sd, st, cache, cid, prompt, seed, key, d, na, g0)
            score_all(ctx, cid, key, img, time.time() - t0, info)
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
    tests = []
    for g in GEN:
        tests += [G.paired(recs, g + "|cab", g + "|ct", "dog_bg"), G.paired(recs, g + "|cab", g, "de")]
    tests = [t for t in tests if t["n"]]
    cases = sorted({r["case"] for r in recs})
    C.jdump(dict(frozen=FROZEN, rows=rows, paired=tests, cases=cases), A / "summary.json")
    print(f"cases {len(cases)}   gate = respond >= 7 and respond+preserved >= 7")
    for r in sorted(rows, key=lambda r: (-r["on_target_and_pres"], -r["resp_and_pres"])):
        print(f"{r['cfg_key']:16s} ON+PRES={r['on_target_and_pres']:2d} resp+pres={r['resp_and_pres']:2d} "
              f"resp={r['response']:2d} pres={r['preserved']:2d} blur_x={r['blur_x']:.3f} scene={r['scene']:.3f} "
              f"dE={r['de_med']:.2f} dE_only={r['fail_de_only']} gate={'PASS' if r['gate'] else '-'}")
    for t in tests:
        print(f"{t['a']} vs {t['b']} {t['field']}: median diff={t['median_a_minus_b']:+.3f} "
              f"lower={t['a_lower']} higher={t['a_higher']} sign p={t['sign_p']:.3f}")
    sheet(cases)
    print("wrote", A / "summary.json", A / "sheet_gsteer3.jpg")


def sheet(cases, w=160):
    from PIL import ImageDraw
    cols = ["reference", "gs|m0.75", "gs|m0.75|cab", "gs|m1", "gs|m1|cab", "gs|m1|ct", "gsml|m1.5|cab",
            "gsbg|m1.5|cab"]
    canvas = Image.new("RGB", (w * len(cols), 18 + w * len(cases)), "white")
    dr = ImageDraw.Draw(canvas)
    for j, k in enumerate(cols):
        dr.text((j * w + 3, 3), k, fill="black")
        for i, cid in enumerate(cases):
            p = RUN.ref_path("dev", cid) if k == "reference" else G.img_path(k, cid)
            if Path(p).exists():
                canvas.paste(Image.open(p).convert("RGB").resize((w, w)), (j * w, 18 + i * w))
    canvas.save(A / "sheet_gsteer3.jpg", quality=90)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    A.mkdir(parents=True, exist_ok=True)
    ctx = RUN.Ctx()
    dict(run=cmd_run, summary=cmd_summary)[sys.argv[1]](ctx)
