# steering experiments (DSC180A, Q2)

Background blur in SD 1.5 while keeping the scene. The scripts plug into Evelyn's repo
(`DSC180-Capstone`, branch `q2-pareto48`). Copy each folder into that repo's `steering/` and set
`P48_OUT` to the output folder before running.



| Folder | What it is | Main result |
|---|---|---|
| `gsteer` | Round 1: grounded self-attention (BokehDiff-style) + Evelyn's NA-RFM steering | Scene kept much better (scene 0.55 → 0.19), but ΔE > 4 everywhere, so 0/10 |
| `gsteer2` | Round 2: colour transfer, background mask | Colour transfer helps ΔE but undoes some of the blur |
| `gsteer3` | Round 3: chroma-only colour transfer (`cab`) | `gsbg|m1|cab` passes the gate (5/10 on target and preserved) |
| `gholdout` | 12 new scenes I made myself (validation) | 8/10 respond and preserved, but 0/10 reach the requested blur (r ≈ 1.2 px, barely visible) |
| `gsteer4` | Round 4: steering at other layers (attn, late) | Smear or noise; subject destroyed |
| `gsteer5`, `gsteer5b` | Round 5: background-only direction (masked difference of means) | +u sharpens; −u blurs but weakly |
| `gsteer6` | Round 6: low-frequency latent lock (DFM) | Fixes colour but removes the blur too |
| `slider7` | Evelyn's exp 2: Concept-Sliders overfit audit | Pairs fine, LoRA learns the difference in the loss, but sampling breaks (x1 sharper and oversaturated, x2/x4 collapse) |

Overall: the training-free methods give mild blur with the scene kept, but not the requested ~3 px.
The first slider config is over-trained; next step is a checkpoint sweep with LoRA active only at low noise.

Each script's docstring explains the design and how to run it (`prep` / `smoke` / `run` / `summary`).
Result files (images, json) are not in the repo.
