# CIS submission package – scientific revision (2026-12-23)

This folder contains the revised Complex & Intelligent Systems (CIS) manuscript on the Springer Nature `sn-jnl` template (December 2024, v3.1).

**Status: WORKING REVISION, not submission-ready.** The method text and evidence discipline have been aligned with the latest shared-parameter 20-agent code (author decision, 2026-12-23). Numerical experiment entries are intentionally reserved (`\TBD` / `\pending{}` in red) because the pre-specified 3-seed runs were not complete when this draft was prepared. Replace every reserved entry with final-checkpoint logs before submission.

## Files
- `main.tex` – revised manuscript source (pdfLaTeX + BibTeX; or pdfLaTeX, BibTeX, pdfLaTeX, pdfLaTeX).
- `references.bib` – bibliography including five added method citations: PPO, GAE, Transformer attention, GAT, GraphSAGE.
- `sn-jnl.cls` – official Springer Nature class (v3.1, Dec 2024).
- `sn-basic.bst` – Springer Basic numbered reference style.
- `Figures/` – original figure files retained in the package; the obsolete architecture/experiment figures are no longer referenced by the revised manuscript.
- Backup of the pre-revision old version is outside this folder at `paper/main_before_20261223_revision.tex`; it is not in the ZIP.

## What changed on 2026-12-23
- **Title and claims:** title is now “Shared-parameter multi-agent PPO with full-body graph attention and causal temporal fusion for humanoid inclined-ladder climbing”; the old “MAPPO/CTDE/19-DoF/512-dimensional/98.25% best-of-checkpoint/35% overhead” claims are removed. The main model is a shared-parameter 20-agent PPO with a centralized critic; a single 20-D joint-action policy is the control.
- **Method:** rewritten against the repaired 20-agent code: 20 body-joint agents share the actor; each agent uses its own spatial token plus global temporal context; one centralized critic uses the global fused state. A new 20-joint controller maps each agent action to a bounded residual target for its joint. The 20-joint full-body graph (15 serial links from the Webots Darwin-op proto plus a 10-edge torso-root clique; 25 undirected edges), CBAM image encoder producing 16 spatial tokens and a global vector, 16↔20 bidirectional spatial cross-attention, causal temporal self- and cross-attention over a 20-step history, per-episode history replay in PPO. The final fusion is honestly described as a concatenation plus projection, not an extra bidirectional attention layer.
- **Reward:** rewritten to match the latest code (post-action distance shape/proximity reward, contact reward +50/+15, failure penalty −2/−3, time cost −0.05 t, invalid-episode rule).
- **Experiments:** old result figures/tables with invalid best-of-checkpoint numbers removed. The Experiments section is a pre-registered-style result layout with explicit placeholders (`\TBD`) for the primary comparison of the 20-agent model, single joint-action control, single-component ablations, external comparisons and training curves.
- **References:** citations in Related Work are aligned with the stored bibliography entries; missing method references were added.
- Author names/order, affiliation, corresponding e-mail, funding and competing-interest/ethics statements remain the values confirmed by the authors on 2026-12-22. Data/Code availability and Author contributions still need to be completed by the authors.

## Compile verification (2026-12-23, Tectonic local)
- `tectonic paper/CIS_submission/main.tex --outdir paper/_cis_compile_check --keep-logs` → exit 0, **18 pages**, no undefined citation, no multiply-defined label.
- No overfull hbox; only standard Tectonic font/object duplicate notices from included class/graphics files.
- CIS static checker: abstract 239 words (within 150–280), 6 keywords, 7 top-level sections, 15 numbered equations, 6 tables, 38 unique citations; the only remaining problem reported is the intentional Author-contributions placeholder “To be completed”; one manual prompt is to audit the bidirectional attention claim (the code audit and tests are in `docs/CIS_evidence/test_cis_repairs_output.txt` and `tests/test_cis_repairs.py`).
- Preview: `paper/CIS_main_compiled_preview.pdf`; source copy: `paper/CIS_main.tex`.

## Before submitting
1. Fill `\TBD`/`\pending{}` entries from final-checkpoint logs: main vs single/joint vs base; three targeted ablations; per-seed counts and all-attempt success; optional external baselines only if compatible implementations exist.
2. Update abstract/conclusion with result-supported statements; do not use significance wording without a test.
3. Complete Data/Code availability URLs and Author contributions (author questionnaire).
4. Recompile in Overleaf with pdfLaTeX and clear remaining placeholders; verify no undefined refs/citations.
5. See `docs/CIS_实验计划_20261223.md`, `docs/CIS_最新代码评估_20261223.md`, and `tests/test_cis_repairs.py` for the evidence/audit trail.
