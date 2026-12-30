# Evaporating solutions of the spherically symmetric Einstein–Polyakov equations: existence up to the critical radius and the mass-loss law with explicit error bounds

**Arhan Canli** (Quantavane). Preprint, version 1.0, 31 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

## The question
In semiclassical gravity the metric is classical and quantum fields act on it through their mean stress tensor. A hole then radiates, and its mass changes slowly. The usual argument computes the rate on a metric that does not change and then changes the mass accordingly. Is this a true statement about *exact* solutions of the equations, for the whole long time, and with which error?

For the full semiclassical Einstein equation we cannot answer this. This preprint answers it for a well-known **model**: spherical symmetry, and as the only source the two-dimensional stress tensor of Davies, Fulling, Unruh and Polyakov for N massless fields, divided by 4πr², together with a collapsing shell of light of mass M.

## What was known
The model and its physical picture are not ours. D. A. Lowe (arXiv:hep-th/9209008) introduced it with the same shell of light and solved it numerically; R. Parentani and T. Piran (arXiv:hep-th/9405007) solved the same equations numerically for a pulse of light. P.-M. Ho, Y. Matsuo and Y. Yokokura (arXiv:1912.12855) obtained the leading rate K/(64m²) by matched expansions in K. S. Djordjević and V. Radovanović (arXiv:2506.09946) solved the same equations with the same shell to first order in ħ; there the curvature already becomes infinite at r = √K directly behind the shell. M. Varadarajan (arXiv:2406.09176) derived the equations from a scalar field with a special coupling, studied the horizon and the balance law at infinity, and asked why the two rates agree. Exactly solvable evaporating models in two dimensions are known since J. G. Russo, L. Susskind and L. Thorlacius (arXiv:hep-th/9206070). For the semiclassical equation with a four-dimensional field S. Massar (arXiv:gr-qc/9411039) derived Hawking's law with the back-reaction by an argument of self-consistency, without error bounds. Section 1.3 of the paper gives the full credits.

## Results
Units G = c = 1, K = Nħ/(12π). For N = 1, √K is 0.16 Planck lengths.

- **Theorem 1, every mass M > 0.** There is a unique exact solution of the model for r > √K, as long as its apparent horizon is outside r = √K. There is exactly one apparent horizon. It is time-like, it shrinks all the time, and it comes as close to r = √K as we like. The outgoing energy density is positive.
- **The sphere r = √K is a curvature singularity inside the trapped region from the start**, not only at the end. The solution covers the outside of this sphere.
- **Theorem 2, M ≥ 11√K.** The solution contains a piece of future null infinity on which the Bondi mass m falls from M to 11√K. On this piece, for all Bondi times u ≥ 9M ln(40M²/K) (u = 0 is the light ray that leaves the shell at the radius of about 4M),

      dm/du = − K/(64 m²) · (1 + ε) ,     |ε| ≤ 6.4 K/m² ,

  with an explicit bound for the transient before this time, and |m³ − M³ + 3Ku/64| ≤ 25 K M. At the apparent horizon, with m_A half its radius, v the advanced time and a factor e^ψ that the paper bounds,

      | dm_A/dv + e^ψ K/(64 m_A²) | ≤ K²/(55 m_A⁴) ,     without a transient.

- **Theorem 3, the next order.** The rate at infinity gets the factor 1 − K/(8m²), the rate at the horizon (divided by e^ψ) the factor 1 + 3K/(8m_A²). The two numbers belong to different masses and different clocks; each implies the other.
- **Proposition 4.** For M ≥ 0.98√K the light rays that cross the horizon at a radius of at least 2.2√K, and all earlier ones, still reach future null infinity.

All proofs are by hand.

## What is not shown
- This is a model. The fields have no angular modes, nothing is scattered back, the tangential pressure is zero by assumption, and the terms with four derivatives of the metric are absent. The preprint proves nothing about the full semiclassical Einstein equation; Section 8 of the paper contains only a remark on it.
- Nothing is said about the end of the process: whether the horizon arrives at √K after a finite time, what comes after, or what happens to quantum information.
- For M = 11√K itself the law with the error 6.4 K/m² is empty, because the mass is below 11√K before the transient has died out; it has content from M = 11.2√K on.

## How it works
The equations reduce to one equation for the outgoing flux along light rays. Its source has the sign of the mass. So the flux is positive, this keeps the mass positive, and the horizon, of which there is only one, shrinks. For a large mass the flux forgets its past after a time of a few M. So it follows the value that belongs to the present mass, and errors do not add up over the long time M³/K.

## Program
`programs/check_model.py` (Python 3.12, numpy) needs one to two minutes, one thread and little memory. No proof uses it. It checks the constants of the paper, integrates the model in floating-point arithmetic, puts the result into the four original equations by numerical differentiation, and compares it on a grid with the bounds of Theorem 2 on their whole domain for M = 12√K, with both corrections of Theorem 3, and with Theorem 1 and Proposition 4 for M = 1 and 2 (units √K). It contains controls, that is wrong equations and wrong coefficients that must be found out. It ends with exactly one line `RESULT ALL CHECKS PASSED`.

```
cd programs
pip install numpy==2.5.4
./run_and_check.sh python3 check_model.py
```

## Relation to our other preprints
[quantavane-slow-evaporation-flat](https://github.com/arhancanli/quantavane-slow-evaporation-flat): the full semiclassical Einstein equation with a four-dimensional field, but only approximate solutions with an error bound. Here: exact solutions, but only of the model.

The search for earlier work was limited; the last section of the paper says what was looked at. We make no claim of priority.

## Status
Not peer reviewed, and nobody outside the project has checked it. The proofs have not been formalized in a proof assistant. AI tools were used for assistance in all parts of this work: finding and writing the proofs, the program, the literature search, the internal checks and the text. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Program: MIT (`LICENSE-CODE`).
