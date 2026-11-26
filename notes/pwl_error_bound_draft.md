# Draft (25 Nov 2026): an analytical error bound for the piecewise-linear encoding

For the author note under Reviewer 4, comment 4.1, in `paper/response_to_reviewers_v2.tex`:

> If a bound in terms of the number of knots can be derived, add it to Section III-C and cite it here.

**Short answer: yes, a rigorous worst-case bound can be derived, in closed form, from standard interpolation error.**

- **How it scales:** it shrinks quadratically with the knot spacing, plus a constant term set by the 10⁻³ cut-off of $\widehat E$.
- **How tight it is:** on the knots we actually use, it is valid but looser than what we observe. At nine knots, the encoded inadequacy probability is at most **1.50×** its native value; the largest over-estimate observed on the enumerated plans is about 1.13×, a log ratio of 0.12.
- **The catch:** at nine knots the bound is **above** the fixed relaxation $\delta = 0.25$, so it does not by itself justify $\delta$. Section 4 below gives three ways to present it honestly.

Everything below uses the paper's notation (Section III-C, eqs. (10)–(16)). The numbers come from the curves the code builds (`oel/packages/sp-tpm/src/tpm/categorical_gurobi.py::curves`, the `PiecewiseBreakpointPolicy` in `piecewise.py`) with $d = C = 128$.

---

## 1. Setting

Each circuit output passes through one sum node with $d$ children. Leaves and product nodes are exact in the encoding: they are linear in the plan indicators, and the uncertainty marginalizes to one. So the only error is in the sum node, and it is the same for the numerator and the denominator of the ratio.

Exact output: $o = v + \log S$, with $S = \sum_a e^{r_a}$, $r_a = t_a - v \le 0$, and one $r_a = 0$, so $S \in [1, d]$.

Encoded output: $\widehat o = v + \widehat H(\widehat S)$, with $\widehat S = \sum_a \widehat E(r_a)$. The maximum $v$ is exact by (11).

The two curves:

- **$\widehat E$:** a chordal interpolant of $e^r$ on knots $0 = \rho_0 > \rho_1 > \dots$, log-spaced in magnitude down to $\log\tau$ with $\tau = 10^{-3}$. Below the cut-off it is zero: the guard drops children under $\tau$ of the largest.
- **$\widehat H$:** a chordal interpolant of $\log s$ on knots log-spaced on $[1, d]$.

Two facts make the bound easy:

1. **Signs are known.** $e^r$ is convex, so its chord lies above it: $\widehat E(r) \ge e^r$ on the knot region. Below the cut-off, $\widehat E(r) = 0 < e^r$. $\log s$ is concave, so $\widehat H(s) \le \log s$ everywhere.
2. **The domain is preserved.** $\widehat E(0) = 1$ exactly, and $\widehat E \le 1$ for $r \le 0$, so $\widehat S \in [1, d]$ and $\widehat H$ is always evaluated inside its knots.

## 2. Lemmas (chord error, closed form)

**Lemma 1 (exponential, one segment of width $h$).** On a segment $[\rho, \rho + h]$,
$$
1 \;\le\; \frac{\widehat E(r)}{e^r} \;\le\; \varrho(h) := \frac{e^h - 1}{h}\,\exp\!\Bigl(\frac{h}{e^h-1} - 1\Bigr) = 1 + \frac{h^2}{8} + O(h^3).
$$
*Proof.* Write $r = \rho + \theta h$. Then $\widehat E / e^r = \bigl(1 + \theta(e^h - 1)\bigr)e^{-\theta h}$. Setting the derivative to zero gives $\theta^\star = 1/h - 1/(e^h - 1)$; substituting gives $\varrho(h)$. The ratio does not depend on $\rho$, so the relative error depends only on the segment width. ∎

(Checked numerically: $\varrho(0.3) - 1 = 0.0113$ against $h^2/8 = 0.01125$.)

**Lemma 2 (logarithm, knots in ratio $q$).** On $[s_0, q s_0]$,
$$
0 \;\le\; \log s - \widehat H(s) \;\le\; \eta(q) := \log\varrho(\log q) = \frac{(\log q)^2}{8} + O\bigl((\log q)^3\bigr).
$$
*Proof.* With $s = e^u$, the chord of $\log$ between log-spaced knots is the chord of $u$ against $e^u$ seen from the other axis. The same stationarity computation gives $\eta(q) = \log\frac{q - 1}{\log q} - 1 + \frac{\log q}{q - 1}$, which equals $\log\varrho(\log q)$. ∎

The error does not depend on where the segment sits on $[1, d]$, so log-spaced knots are the minimax choice for $\widehat H$, which is what the code uses. With $R$ segments on $[1, d]$, $\log q = (\log d)/R$, so $\eta = (\log d)^2 / (8R^2) + O(R^{-3})$.

**Lemma 3 (sum over children).** Let $U = \sup \log\bigl(\widehat S / S\bigr)$ and $L_E = \sup \log\bigl(S / \widehat S\bigr)$ over all configurations of the $d - 1$ non-largest children. Both suprema are attained with all active children at a common $r$: by a Dinkelbach argument, each child independently maximizes $\widehat E(r) - \lambda e^r$. Hence
$$
U = \max_{n \le d-1}\,\sup_r \log\frac{1 + n\widehat E(r)}{1 + n e^r} \;\le\; \log \max_{\text{segments}} \varrho(h_j),
\qquad
L_E = \log\bigl(1 + (d-1)\tau\bigr).
$$
The cut-off term is attained when $d - 1$ children sit just below the cut-off.

## 3. The bound

For each circuit output,
$$
-\bigl(L_E + \eta\bigr) \;\le\; \widehat o - o \;\le\; U .
$$

In the constraint, the numerator and denominator errors combine with opposite signs. So for every plan,
$$
e^{-\Delta}\;\le\;\frac{\widehat p(\text{inadequate}\mid x)}{p_\theta(\text{inadequate}\mid x)}\;\le\;e^{\Delta},
\qquad
\Delta(R) = U(R) + \log\bigl(1 + (d-1)\tau\bigr) + \eta(R).
$$

**Corollary (no feasible plan is excluded).** If the relaxed limit uses $\delta \ge \Delta(R)$, every plan that is feasible under the native SPN satisfies the encoded constraint. This replaces "δ chosen so that…" in the paper, line 159, with a proof.

**Asymptotics.** With knot spacing $h$, $\Delta = \log(1 + (d-1)\tau) + O(h^2)$. The first term is set by the cut-off, not by the knots; it shrinks with $\tau$, at the cost of a wider $\widehat E$ domain.

### Numbers on the curves we use ($d = 128$, $\tau = 10^{-3}$)

| Knots | $U$ (numerator over-estimate) | $\log(1+127\tau)$ | $\eta$ | $\Delta$ | worst-case ratio $e^\Delta$ |
|---:|---:|---:|---:|---:|---:|
| 3 | 2.725 | 0.120 | 0.682 | 3.527 | 34.0 |
| 5 | 1.149 | 0.120 | 0.180 | 1.449 | 4.26 |
| **9** | **0.240** | **0.120** | **0.046** | **0.405** | **1.50** |
| 17 | 0.061 | 0.120 | 0.012 | 0.192 | 1.21 |
| max-only | – | – | – | $\log d = 4.852$ | 128 |

Nine-knot curves:

- **$\widehat E$:** knots at $-6.91$ (cut-off), $-4.41$, $-2.82$, $-1.80$, $-1.15$, $-0.74$, $-0.47$, $-0.30$, $0$.
- **$\widehat H$:** knots at $1$, $1.83$, $3.36$, $6.17$, $11.3$, $20.8$, $38.1$, $69.8$, $128$.

$U$ is dominated by the widest segment of $\widehat E$, $[-4.41, -2.82]$, and the transition segment above the cut-off.

The naive bound, which takes each child at its own worst relative error ($\log\max_j\varrho(h_j)$ in place of $U$), gives $\Delta = 0.90$ at nine knots. Lemma 3 is what brings it to 0.405.

## 3b. General closed-form bound (added 25 Nov, after "is there a general bound?")

The quantity in Lemma 1, $\bigl(1-\theta+\theta e^h\bigr)e^{-\theta h}$, is the moment-generating function at $h$ of $X-\theta$, with $X\sim\text{Bernoulli}(\theta)$. **Hoeffding's lemma** gives $\log\varrho(h)\le h^2/8$ for every $h$ and $\theta$. Checked numerically: $\max_h\bigl(\log\varrho(h)-h^2/8\bigr)=10^{-16}$ on $h\in(0,12]$.

Combined with Lemmas 2 and 3 (using only $U\le\log\max_j\varrho(h_j)$, which holds for any $d$):

> **Proposition.** For a sum node with $d$ children, an exponential curve whose widest segment above the cut-off $\log\tau$ has width $h_E$, and a logarithm curve with $R_H$ log-spaced segments on $[1,d]$, the encoded and native inadequacy probabilities of every plan satisfy
> $$
> \Bigl|\log\frac{\widehat p}{p_\theta}\Bigr| \;\le\; \Delta \;=\; \frac{h_E^2}{8} + \frac{(\log d)^2}{8R_H^2} + \log\bigl(1+(d-1)\tau\bigr).
> $$
> With $R_E$ segments **uniform in $r$** on $[\log\tau, 0]$, $h_E = \log(1/\tau)/R_E$, so
> $$
> \Delta \;=\; \frac{\log^2(1/\tau)}{8R_E^2} + \frac{\log^2 d}{8R_H^2} + \log\bigl(1+(d-1)\tau\bigr) \;=\; O(R^{-2}) + \log\bigl(1+(d-1)\tau\bigr).
> $$

It depends only on the number of knots, $d$ and $\tau$: no fitted model, no enumeration.

**Deeper circuits.** Our circuits have one sum node. For deeper ones, the same argument propagates bottom-up: a product node adds its children's error bounds, and a sum node adds its own $\Delta$ to the largest of its children's, because log-sum-exp is monotone and 1-Lipschitz in the sup norm. A remark can say so in one sentence.

### Numbers ($d=128$, $\tau=10^{-3}$, $R$ segments in each curve)

| $R$ (knots) | General bound, our knots ($h_E$) | General bound, knots uniform in $r$ | Instance-free tight value, our knots (Section 3) |
|---:|---:|---:|---:|
| 4 (5) | 2.811 (4.48) | 0.676 | 1.449 |
| **8 (9)** | **0.943 (2.49)** | **0.259** | **0.405** |
| 16 (17) | 0.343 (1.30) | 0.154 | 0.192 |

**What this shows.** Our exponential knots are log-spaced in magnitude, which is dense near 0 and favours the *absolute* error of the large children. That leaves one wide segment, $[-6.91,-4.41]$, just above the cut-off, and this segment drives the general bound. The proposition shows that the worst-case relative error depends only on segment width. So for this bound, knots **uniform in $r$** are the minimax choice: with the same nine knots they give $\Delta=0.259$, almost exactly our $\delta=0.25$.

Options this opens:

1. **Paper text:** state the proposition (general, closed form, $O(R^{-2})$), give our knots' value and the uniform-knot value, and keep δ = 0.25 certified by enumeration (option A). The remark on knot placement is an honest by-product.
2. **Knots uniform in $r$ with δ = Δ:** the guarantee becomes a priori, but every TPM solve would need rerunning. Post-submission material, or a sentence in the conclusion's future work.

Caveat: at $R=8$ the cut-off term (0.120) is almost half of the uniform-knot bound. Lowering $\tau$ to $10^{-4}$ makes it 0.013, but widens the exponential's domain: $\log(1/\tau)$ grows from 6.9 to 9.2, so the first term grows by $(9.2/6.9)^2$. Net effect at nine uniform knots: $\Delta$ goes from 0.259 at $\tau=10^{-3}$ to 0.224 at $\tau=10^{-4}$, which is below δ = 0.25. The optimal $\tau$ for given $R$ is a one-line minimization.

## 4. What this means for the paper and the letter

The bound proves what Section III-C currently claims empirically: that the relaxed limit excludes no feasible plan. But only if $\delta \ge \Delta(R)$, and at nine knots $\Delta = 0.405 > 0.25$. Three honest ways to present it:

**A. State the bound, and keep δ = 0.25 certified on the instances (my recommendation).**

- Section III-C gives Lemma 1 and Lemma 2 in one sentence each, then the bound $\Delta(R)$ and its $O(h^2)$ decay.
- It then says that, because all candidate plans are enumerated, the largest encoded-to-native ratio is measured directly (0.12 in log terms, under δ = 0.25). So for these instances no feasible plan is excluded. The bound covers cases where enumeration is impossible: there, setting δ = Δ(R) guarantees it.
- This answers "rigorous derivation or error bound" directly, and is accurate about which guarantee is used where.

**B. Set δ = Δ(R) and rerun.** This makes the guarantee a priori everywhere. With δ = 0.405 in place of 0.25, the relaxed constraint only admits more plans; the verification rejects the extra ones. Because 0.25 already exceeds every candidate's measured ratio, the returned plans should not change, only solve times. That is a rerun of every TPM MILP, though, which is not worth it before 1 Dec.

**C. Report the bound only in the letter.** Least work, but the reviewer asked for it in the paper.

The table also gives a clean answer to "in terms of the number of knots": $\Delta(R) - \log(1 + (d-1)\tau)$ falls roughly as $R^{-2}$, which is what Table V's measured errors show (2.1% at nine knots, 0.5% at seventeen).

## 5. Dependencies and things to check before writing it into the paper

1. **Open point 1 in `paper/sections/TEMPORARY_ch3_open_points_for_Nico.md`.** The code constrains the *inadequate* outcome, $\widehat o(x, y=0) - \widehat o(x) \le \log\varepsilon + \delta$. The bound above is written for that form, and it is the form in which "encoded risk ≤ $e^\delta$ × native risk" makes sense. Settle that point first; the bound then slots in after the rewritten (15).
2. **$d$ per system.** $d = C = 128$ is assumed for all three systems, with $d$ counting only children of nonzero weight. If some fits have fewer children, $\Delta$ is smaller: the cut-off term is $\log(1 + (d-1)\tau)$, and $\eta$ shrinks with $d$. Check `C` in each campaign's fit config.
3. **Exact suprema.** $U$ was computed on a fine grid in $r$, maximizing over $n \in \{1, 2, 4, \dots, 64, 127\}$. For the paper, compute it exactly per segment: with Dinkelbach, it is a one-dimensional root-find. I expect changes in the third decimal at most. This should go in a script under `experiments/encoding/` with a notebook, per our rules.
4. **The guard's transition segment.** The code's exponential guard has a transition of width $10^{-3}$ just above the cut-off. It is included in the numbers above, since they use the code's actual curves, but the text should mention it, or fold it into $\tau$.
5. **Wording for line 159 and open point 2.** "δ is chosen so that…" can become "for $\delta \ge \Delta(R)$, no feasible plan is excluded (Proposition X); we use δ = 0.25, which exceeds the largest encoded-to-native ratio over all enumerated candidate plans."

## 6. Possible text

**Section III-C**, after the paragraph on the curves (a sketch; it needs our usual language pass):

> Because the exponential is convex and the logarithm concave, each curve errs in a known direction, and its error on a segment depends only on the segment's width $h$: the relative error of $\widehat E$ is at most $\varrho(h)-1=h^2/8+O(h^3)$, and the absolute error of $\widehat H$ between knots in ratio $q$ is at most $\log\varrho(\log q)$. Summed over the children of a sum node, the encoded probability of an inadequate outcome is within a factor $e^{\pm\Delta}$ of its native value, where $\Delta$ is the sum of the largest over-estimate of $\widehat E$, the error $\log(1+(d-1)\cdot10^{-3})$ of the cut-off, and the largest error of $\widehat H$; with nine knots and $d=128$, $\Delta=0.41$.

**Letter, (iii):** replace "For the piecewise-linear encoding we do not derive an analytical bound" with a sentence citing the bound. Keep the measured 2.1% and the verification sentence. The letter can then say that the bound is a worst case, that the measured error is much smaller, and that the verification makes the returned plan's feasibility independent of both.

---

Nothing in the paper, the letter or the code has been changed. This draft is the only new file.
