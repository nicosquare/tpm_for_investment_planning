# The a priori bound on the encoding error, eq. (16) of Section III-C

**Status (27 Nov 2026).** Option A is in the paper and the letter, in purple, for review:

- Section III-C, paragraph "Relaxed limit and a posteriori verification": the bound (16).
- Section IV-A: δ = 0.25 against the measured 0.12.
- Letter v2, comment 4.1 (iii): the bound replaces "we do not derive an analytical bound". The author note stays until the text is accepted.
- The measured overestimate was re-measured on 26 Nov over every plan of every fit, DC and AC (`experiments/encoding/remeasure.py`, `notebooks/encoding_overestimate.ipynb`).

Notation is the paper's. In the 25 Nov version of this note the names differed:

| Paper (and now this note) | 25 Nov draft |
|---|---|
| β, the bound | Δ |
| ω, segment width of $\widehat E$; $\omega_E$, the widest segment | $h$, $h_E$ |
| $R$, segments per curve | $R$, $R_H$ |
| $z$, argument of the logarithm | $s$ |
| cut-off $10^{-3}$ (no symbol) | τ |

The names changed because τ is the inadequacy threshold, Δ is the energy not served, $h(x)$ are the planning constraints, and $s_{a,n}$ are the selectors.

---

## 0. The idea in one paragraph

The encoding replaces two smooth functions by chords: the exponential, inside the sum node, and the logarithm, outside it. A chord of a convex function lies above it, and a chord of a concave function lies below it. So each curve errs in a known direction, and the size of the error on a segment depends only on how wide the segment is. Hoeffding's lemma gives that size in closed form: $\omega^2/8$ for a segment of width ω. The maximum is exact, enforced with binaries, so these chords and the children dropped below the cut-off are the only errors. Each encoded circuit output therefore sits in a known band around its exact value. The constraint uses the difference of two outputs, so in the worst case the two bands add. That sum is β.

## 1. What is approximated

The constraint (15) is on the inadequate outcome:

$$
\widehat\ell(x)=\widehat o(x,y=0)-\widehat o(x)\le\log\varepsilon,
\qquad
\ell(x)=\log p_\theta(y=0\mid x)=o(x,y=0)-o(x).
$$

Each of the two circuit outputs is the logarithm of one sum node with $d=C=128$ children (eqs. (9) and (13)):

$$
o = v + \log S,\qquad S=\sum_a e^{r_a},\qquad r_a=t_a-v\le0 .
$$

The largest child has $r_a=0$, so $S\in[1,d]$.

The encoded output (eq. (14)) is

$$
\widehat o = v+\widehat H(\widehat S),\qquad \widehat S=\sum_a \widehat E(r_a).
$$

- **The maximum $v$ is exact** (eq. (11), with binary selectors).
- **Leaves and product nodes are exact**: they are linear in the plan's binaries.

So only three things can err:

1. the chord $\widehat E$ of the exponential;
2. the cut-off: $\widehat E=0$ for $r<\log 10^{-3}$;
3. the chord $\widehat H$ of the logarithm.

## 2. The error of each piece

**(a) The exponential, kept children.** On a segment of width ω, write the point as a fraction θ ∈ [0,1] of the way along it. The ratio of chord to function is

$$
\frac{\widehat E(r)}{e^{r}}=\bigl(1-\theta+\theta e^{\omega}\bigr)e^{-\theta\omega}\;\ge 1 .
$$

It is at least 1 because the exponential is convex, so the chord lies above it. It does not depend on where the segment is, only on its width.

The right-hand side is $\mathbb E\,e^{\omega(X-\theta)}$ for $X\sim\text{Bernoulli}(\theta)$, a variable in $[0,1]$. **Hoeffding's lemma** bounds it by $e^{\omega^2/8}$ for every θ. So

$$
1\le \frac{\widehat E(r)}{e^{r}}\le e^{\omega^2/8}.
$$

The notebook checks this numerically: the maximum excess is $-5\cdot10^{-15}$.

**(b) The exponential, dropped children.** Below the cut-off, $\widehat E=0<e^{r}$: the error goes the other way. Each dropped child is worth less than $10^{-3}$ of the largest, so at most $d-1$ of them lose at most $(d-1)\,10^{-3}$ in total.

**(c) The logarithm.** The logarithm is concave, so its chord lies below it. Substituting $z=e^{u}$ turns it into the same computation as (a). Between knots in ratio $q$,

$$
0\le \log z-\widehat H(z)\le \frac{(\log q)^2}{8}.
$$

Our knots of $\widehat H$ are log-spaced on $[1,d]$ with $R$ segments, so $\log q=(\log d)/R$ and the error is at most $(\log d)^2/(8R^2)$.

$\widehat H$ is always evaluated inside its knots, because $\widehat E(0)=1$ exactly and $\widehat E\le1$, so $\widehat S\in[1,d]$.

## 3. One circuit output

Let $\omega_E$ be the widest segment of $\widehat E$ above the cut-off.

**Upward.** Every kept child is at most $e^{\omega_E^2/8}$ times too large, dropped children add 0, and $\widehat H\le\log$:

$$
\widehat o-o=\underbrace{\widehat H(\widehat S)-\log\widehat S}_{\le 0}+\underbrace{\log\frac{\widehat S}{S}}_{\le\,\omega_E^2/8}\;\le\;\frac{\omega_E^2}{8}.
$$

**Downward.** The dropped children are missing, but $\widehat S\ge1$. So
$S\le\widehat S+(d-1)10^{-3}\le\widehat S\,\bigl(1+(d-1)10^{-3}\bigr)$, and

$$
o-\widehat o\;\le\;\frac{(\log d)^2}{8R^2}+\log\bigl(1+(d-1)\,10^{-3}\bigr).
$$

So each output lies in the band $\bigl[\,o-\tfrac{(\log d)^2}{8R^2}-\log(1+(d-1)10^{-3}),\;o+\tfrac{\omega_E^2}{8}\,\bigr]$.

## 4. The difference: eq. (16)

$$
\widehat\ell-\ell=(\widehat o_{\text{num}}-o_{\text{num}})-(\widehat o_{\text{den}}-o_{\text{den}}).
$$

In the worst case, one output is at the top of its band and the other at the bottom, so the two band widths add:

$$
\bigl|\widehat\ell(x)-\ell(x)\bigr|\le\beta=\frac{\omega_E^{2}}{8}+\frac{(\log d)^{2}}{8R^{2}}+\log\bigl(1+(d-1)\,10^{-3}\bigr).\tag{16}
$$

It is the same in both directions. It holds for every plan, needs no fitted model beyond $d$, and needs no enumeration.

## 5. What it buys, and what it does not

- **Overestimates (losing good plans).** If a plan is feasible, $\ell(x)\le\log\varepsilon$. Then $\widehat\ell(x)\le\ell(x)+\beta\le\log\varepsilon+\beta$. A relaxed limit $\log\varepsilon+\delta$ with $\delta\ge\beta$ therefore never excludes a feasible plan.
- **Underestimates (admitting bad plans)** are not handled by the bound. They are handled by the verification: every incumbent is evaluated with the native SPN and rejected through a lazy constraint if it violates the constraint.

## 6. Numbers ($d=128$, nine knots, $R=8$)

| | $\omega_E$ | $\omega_E^2/8$ | $(\log d)^2/(8R^2)$ | cut-off term | **β** |
|---|---:|---:|---:|---:|---:|
| Our knots of $\widehat E$ (log-spaced in magnitude) | 2.50 | 0.781 | 0.046 | 0.120 | **0.945** (paper: 0.94) |
| Knots uniform in $r$ (not used) | 0.86 | 0.093 | 0.046 | 0.120 | **0.259** |

Our nine knots of $\widehat E$ are at $-6.91$ (the cut-off, $\log 10^{-3}$), $-4.41$, $-2.82$, $-1.80$, $-1.15$, $-0.74$, $-0.47$, $-0.30$ and $0$. The widest segment is the first one, $[-6.91,-4.41]$. The knots of $\widehat H$ are at $1$, $1.83$, $3.36$, $6.17$, $11.3$, $20.8$, $38.1$, $69.8$ and $128$.

The **measured** overestimate, the largest $\widehat\ell-\ell$ over every plan of every fit, from `remeasure.py`:

| Fits | Largest overestimate |
|---|---:|
| GEP | **0.1228** |
| Garver DC | 0.1007 |
| RTS-24 DC | 0.1004 |
| Garver AC | 0.1021 |
| RTS-24 AC | 0.1082 |

So δ = 0.25 is above every measured overestimate, though below the worst case β = 0.94. In our experiments it is the enumeration that certifies δ. The bound is what you would use when the plans cannot be enumerated.

## 7. Why our β is loose

The bound depends only on segment widths. Our knots of $\widehat E$ are dense near 0, which suits the absolute error of the large children, but that leaves one wide segment just above the cut-off. That segment sets $\omega_E$. With the same nine knots spread uniformly in $r$, β would be 0.259, about our δ. This is a design remark for future work. It is kept out of the paper, because it invites "why not use them?", which would mean rerunning every TPM solve.

The cut-off term, 0.120, is almost half of the uniform-knot value. A lower cut-off shrinks it but widens the domain of $\widehat E$. At $10^{-4}$ and nine uniform knots, β is 0.224.

## 8. A tighter value (not in the paper)

Section 3 takes every kept child at its worst ratio at once. A finer argument (Dinkelbach: in the worst case all active children sit at a common $r$) gives 0.405 for our knots, in place of 0.945. It is still above δ, and it is longer to state, so the paper uses the simple form (16).

## 9. Open

- Jakub's review of (16). The author note in the letter asked him for exactly this.
- Accepting the purple text in III-C, IV-A, the nomenclature (β, ω, ℓ) and the letter.
