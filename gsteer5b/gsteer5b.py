"""Round 5b: the round-5 background direction u, pushed the other way (-u). Round 5 showed +u made the background
SHARPER in 7/10 dev cases (dog_bg > 1; d03 2.13), so the sign of the effect in generation may be the opposite of
the sign measured on encoded images. Same sampler, masks, scorer and colour transfer as gsteer5; only u -> -u.
Arms: nbd|m1 nbd|m2 nbd|m4 (position-masked), nbdl|m2 nbdl|m4 (+ latent mask). Brian Chen with Claude (AI), Dec 2026.

usage (repo root, after gsteer5 prep):  python steering/gsteer5b/gsteer5b.py run   then   ... summary
"""
import sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "steering" / "gsteer5"))
import gsteer5 as G5          # noqa: E402

G, C, RUN = G5.G, G5.C, G5.RUN
A = C.OUT / "gsteer5b"
G.A = A
GEN = ["nbd|m2", "nbd|m1", "nbd|m4", "nbdl|m2", "nbdl|m4"]


def parse(key):
    fam, m = key.split("|")
    return dict(fam=fam, m=float(m[1:]), pos_mask=True, latent_mask=fam == "nbdl", rand=False)


def cmd_run(ctx):
    A.mkdir(parents=True, exist_ok=True)
    sd = ctx.sd
    st, layers = G.install(sd)
    u, ur = G5.load_u(sd)
    done = {r["key"] for r in G.records()}
    for cid, prompt, noun, seed in G.eligible():
        mine = [k for k in GEN if f"dev|{cid}|{k}|cab" not in done]
        if not mine:
            continue
        S = RUN.scorer(ctx, "dev", cid)
        ref, cache = G.ref_pass(sd, st, prompt, seed)
        for key in mine:
            t0 = time.time()
            img, info = G5.sample(sd, st, cache, prompt, seed, parse(key), -u, S.R)
            G.score_and_log(ctx, cid, key, img, time.time() - t0, info)
            G.score_and_log(ctx, cid, key + "|cab", G5.G3.colour_ab(img, S.ref), 0.0, info)
        del cache
        torch.cuda.empty_cache()
    print("run complete")


def cmd_summary(ctx):
    recs = G.records()
    R = RUN.rules()
    keys = [g + p for g in GEN for p in ("", "|cab")]
    rows = [G.row(k, [r for r in recs if r["cfg_key"] == k], R) for k in keys if any(r["cfg_key"] == k for r in recs)]
    print(f"cases {len({r['case'] for r in recs})}   (+u in round 5: bd|m2 blur_x -0.036)")
    for r in sorted(rows, key=lambda r: (-r["on_target_and_pres"], -r["resp_and_pres"])):
        print(f"{r['cfg_key']:12s} ON+PRES={r['on_target_and_pres']:2d} resp+pres={r['resp_and_pres']:2d} "
              f"on={r['on_target']:2d} pres={r['preserved']:2d} blur_x={r['blur_x']:.3f} scene={r['scene']:.3f} "
              f"dE={r['de_med']:.2f} subjDINO={r['dino_subj']:.3f}")
    C.jdump(dict(rows=rows), A / "summary.json")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ctx = RUN.Ctx()
    dict(run=cmd_run, summary=cmd_summary)[sys.argv[1]](ctx)
