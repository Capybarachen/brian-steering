"""Our own held-out test of grounded self-attention + NA-RFM: 12 NEW prompt-seed pairs (seeds 301-312), written in
this file before any of them was generated, in the style of pareto48's prompts (one clear subject named by the
noun the subject masker looks for, a textured background, the same suffix) and different from all dev and confirm
prompts. pareto48's own 12 confirm prompts stay ungenerated. Brian Chen with Claude (AI), Dec 2026.

Selection (fixed from the round-3 dev results, written and hashed in selection.json before any holdout output):
  gsbg|m1|cab    background-masked steering, m1, chroma-only colour transfer   (dev: 5/10 on target AND preserved,
                 respond AND preserved 7/10, passed the dev gate)
  gs|m0.75|cab   whole-image steering, m0.75, chroma-only colour transfer       (dev: 3/10, 8/10, passed the gate)
Both are grounded in every self-attention layer at every step, NA on, layer mid, w 0.7, s 4m (gsteer FROZEN).
Bars (as pareto48 README): primary on_target AND preserved; "promising" needs respond AND preserved >= 8 of 12
(scaled to the eligible count: >= 2/3). Every number is reported, pass or fail; nothing is changed after freezing.
Not run here: SD + BokehDiff and post-hoc disk blur (they need the DSMLP BokehDiff setup).

usage (repo root; P48_OUT = the folder with gsteer refs, rules48.json and narfm/; gsteer, gsteer2, gsteer3 in place):
  python steering/gholdout/gholdout.py run
  python steering/gholdout/gholdout.py summary
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for d in ("gsteer", "gsteer2", "gsteer3"):
    sys.path.insert(0, str(ROOT / "steering" / d))
import gsteer as G            # noqa: E402
import gsteer2 as G2          # noqa: E402
import gsteer3 as G3          # noqa: E402

C, Mx, PR, RUN = G.C, G.Mx, G.PR, G.RUN
A = C.OUT / "gholdout"
SPLIT = "holdout"
HOLDOUT = [
    ("a red parrot perched on a railing, a tropical garden with palm trees behind it", "parrot"),
    ("a chef in a white uniform holding a pan, a busy restaurant kitchen behind him", "chef"),
    ("a blue ceramic vase on a wooden shelf, a library with stacked books behind it", "vase"),
    ("a brown rabbit sitting in the grass, a flower meadow and bushes behind it", "rabbit"),
    ("an old woman knitting on a porch chair, a village street with houses behind her", "woman"),
    ("a green tractor parked in a field, a barn and rows of crops behind it", "tractor"),
    ("a glass of orange juice on a breakfast table, a sunny kitchen with plants behind it", "glass"),
    ("a deer standing at the edge of a forest, birch trees and ferns behind it", "deer"),
    ("a guitar leaning against an amplifier, a stage with lights and speakers behind it", "guitar"),
    ("a teenage boy riding a skateboard, a graffiti wall and a skate park behind him", "boy"),
    ("a yellow rubber duck on the edge of a bathtub, a tiled bathroom with shelves behind it", "rubber duck"),
    ("a penguin standing on a rock, an icy shore with snowy hills behind it", "penguin"),
]
_orig_cases = PR.cases


def _cases(split):
    if split == SPLIT:
        return [(f"h{i + 1:02d}", p + PR.SUFFIX, n, 301 + i) for i, (p, n) in enumerate(HOLDOUT)]
    return _orig_cases(split)


PR.cases = _cases
SELECT = ["gsbg|m1|cab", "gs|m0.75|cab"]
BAR = dict(promising="respond_and_preserved >= 2/3 of eligible (8 of 12)", primary="on_target and preserved")


def records():
    return G.read_jsonl(A / "records.jsonl")


def img_path(key, cid):
    return A / "images" / key.replace("|", "_") / f"{cid}.png"


def log(ctx, cid, key, img, wall, info):
    p = img_path(key, cid)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(p)
    S = RUN.scorer(ctx, SPLIT, cid)
    m = Mx.judge(S.score(img.astype(np.float64)), RUN.rules())
    rec = dict(key=f"{SPLIT}|{cid}|{key}", split=SPLIT, case=cid, cfg_key=key, wall_s=wall, **info, **m)
    with (A / "records.jsonl").open("a") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")
    print(f"{cid} {key:14s} r={m['r']:.2f} dog={m['dog_bg']:.3f} scene={m['scene']:.3f} dE={m['de']:.2f} "
          f"resp={m['response']} pres={m['preserved']} on={m['on_target']}", flush=True)


def eligible():
    el = set(RUN.eligible_cases(SPLIT))
    return [c for c in PR.cases(SPLIT) if c[0] in el]


def freeze():
    h = hashlib.sha256(b"".join(Path(m.__file__).read_bytes() for m in (sys.modules[__name__], G, G2, G3))).hexdigest()
    fp = A / "selection.json"
    old = C.jload(fp)
    if old is None:
        C.jdump(dict(sha256=h, select=SELECT, bar=BAR, prompts=HOLDOUT, frozen_gsteer=G.FROZEN, started=time.strftime("%F %T"),
                     **G.env_info()), fp)
    elif old["sha256"] != h:
        raise SystemExit("a script changed after the selection was frozen; stop")
    print("selection frozen", h)


def cmd_run(ctx):
    A.mkdir(parents=True, exist_ok=True)
    freeze()
    files, cov = RUN.make_refs(ctx, SPLIT)
    C.jdump(cov, A / "ref_coverage.json")
    cases = eligible()
    print(f"eligible holdout cases: {[c[0] for c in cases]}", flush=True)
    sd = ctx.sd
    st, layers = G.install(sd)
    d, dr, na = G.load_steer(ctx)
    g0 = G.gamma0()
    done = {r["key"] for r in records()}
    for cid, prompt, noun, seed in cases:
        mine = [k for k in SELECT if f"{SPLIT}|{cid}|{k}" not in done]
        if not mine:
            continue
        ref, cache = G.ref_pass(sd, st, prompt, seed)
        S = RUN.scorer(ctx, SPLIT, cid)
        for key in mine:
            gen = key.rsplit("|", 1)[0]
            arm = G.parse(gen.replace("gsbg", "gs"))
            mask = G2.bg_mask(S.R, sd.dev) if gen.startswith("gsbg") else None
            t0 = time.time()
            raw, info = G2.sample(sd, st, cache, prompt, seed, arm, d, na, g0, mask)
            wall = time.time() - t0
            log(ctx, cid, gen, raw, wall, info)
            log(ctx, cid, key, G3.colour_ab(raw, S.ref), 0.0, info)
        del cache
        torch.cuda.empty_cache()
    print("run complete")


def cmd_summary(ctx):
    recs = records()
    R = RUN.rules()
    keys = []
    for k in SELECT:
        keys += [k.rsplit("|", 1)[0], k]
    rows = [G.row(k, [r for r in recs if r["cfg_key"] == k], R) for k in keys if any(r["cfg_key"] == k for r in recs)]
    n_el = len(eligible())
    for r in rows:
        r["promising"] = bool(r["resp_and_pres"] * 3 >= 2 * n_el)
    C.jdump(dict(select=SELECT, bar=BAR, eligible=n_el, rows=rows), A / "summary.json")
    print(f"holdout: {n_el} eligible cases   promising bar = respond+preserved >= 2/3 of eligible")
    for r in rows:
        print(f"{r['cfg_key']:14s} n={r['n']:2d} ON+PRES={r['on_target_and_pres']:2d} resp+pres={r['resp_and_pres']:2d} "
              f"resp={r['response']:2d} pres={r['preserved']:2d} blur_x={r['blur_x']:.3f} scene={r['scene']:.3f} "
              f"dE={r['de_med']:.2f} fails={r['fail_counts']} {'PROMISING' if r['promising'] else ''}")
    sheet([c[0] for c in eligible()])
    print("wrote", A / "summary.json", A / "sheet_holdout.jpg")


def sheet(cases, w=160):
    from PIL import ImageDraw
    cols = ["reference"] + [x for k in SELECT for x in (k.rsplit("|", 1)[0], k)]
    canvas = Image.new("RGB", (w * len(cols), 18 + w * len(cases)), "white")
    dr = ImageDraw.Draw(canvas)
    for j, k in enumerate(cols):
        dr.text((j * w + 3, 3), k, fill="black")
        for i, cid in enumerate(cases):
            p = RUN.ref_path(SPLIT, cid) if k == "reference" else img_path(k, cid)
            if Path(p).exists():
                canvas.paste(Image.open(p).convert("RGB").resize((w, w)), (j * w, 18 + i * w))
    canvas.save(A / "sheet_holdout.jpg", quality=90)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ctx = RUN.Ctx()
    dict(run=cmd_run, summary=cmd_summary)[sys.argv[1]](ctx)
