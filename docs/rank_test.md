# Rank test: proof sketch and computation

Proof sketch and computational details for Proposition A.6 of the paper, whose notation is used
here.

## Proof sketch

Take the positions (i, j), i ≤ M and j ≤ c with c the output cap, in lexicographic order; V_M sums
over the positions where a token is drawn. Because 1ᵀ ξ_ij = 0, S_M and V_M lie in the
(C − 1)-dimensional space of contrasts. Let Q be a C × (C − 1) matrix whose orthonormal columns
span that space, S̃_M = Qᵀ S_M and Ṽ_M = Qᵀ V_M Q.

Let F_ij = σ(H_ij, π_ij). Since H_ij contains all earlier draws and returned lists, these σ-fields
are nested in the order of positions. Under (D), E[e_ij | H_ij, P_ij] = π_ij, which is
F_ij-measurable, so E[ξ_ij | F_ij] = 0, and
the conditional covariance of ξ_ij given F_ij is the (i, j) term of V_M. Hence S_M is a martingale
with respect to (F_ij) over the fixed array of Mc positions, with predictable quadratic variation
V_M. The increments are bounded, ‖ξ_ij‖ ≤ √2, so the conditional Lindeberg condition holds as the
smallest eigenvalue of B_M grows. For each fixed vector v, vᵀ B_M^{−1/2} S̃_M is then
asymptotically normal with variance vᵀ Σ v (Hall and Heyde, 1980, Corollary 3.1, pp. 58–59), and
the Cramér–Wold device gives B_M^{−1/2} S̃_M → N(0, Σ). By Slutsky's lemma,
S̃_Mᵀ Ṽ_M^{−1} S̃_M → χ²_{C−1}, and this equals S_Mᵀ V_M⁺ S_M because S_M and V_M lie in the
contrast space.

## Merging of categories

While more than two categories remain and a category after the first has an expected count
below 5, the last such category is merged into the one before it; if a category is still below 5
when two remain, the counts are reported without a test. Because the expected counts depend on the
returned probabilities, the merged categories are not fixed in advance, and for the merged
statistic the χ² reference is an approximation.

## Numerical details

Singular values of the merged V below 10⁻⁹ times the largest are treated as zero, and the degrees
of freedom are the remaining rank. Where the returned probabilities sum to more than one through
rounding, they are rescaled and nothing is left outside the list; the largest excess over one is
9.1 × 10⁻⁷.

Implementation: `rank_categories` and `rank_test` in `frozen/coin_add_stats.py`, with the positions
built by `positions` in `frozen/coin_add_analysis.py`. The first run's GPT statistic, computed
after that run with the second run's method, is in `reproduce/05_table2_bounds_gpt_rank_test.py`.
