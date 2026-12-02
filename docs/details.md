# Details

1. [Call records and audit files](#call-records-and-audit-files)
2. [Rerunning the calls](#rerunning-the-calls)
3. [Run settings](#run-settings)
4. [Rank test](#rank-test)
5. [Checks for drift and dependence](#checks-for-drift-and-dependence)

## Call records and audit files

Each line of a JSONL file in `data/run1/` and `data/run2/` is one call: `provider`, `model`,
`prompt`, `cond` (`fair`, `p0.3`, ...), `p` (stated probability of heads), `arm` (decoding setting),
`phase` (`mainA`, `mainB`, `main`: first run; `addA`, `addB`, `addL`: second run), `text`, `sent`
(request parameters), `usage` and time stamps. For GPT and DeepSeek, `tokens` lists each generated
token as `[token, logprob, [[token, logprob], ...]]` with the returned alternatives. For the open
models, `slot_answer` holds the answer position and the probabilities of heads and tails computed
from the full distribution. The open models' fair coin ran in rounds of 100 calls (`round`); round 0
repeats a format trial made before the first run and is excluded (Appendix C). The `.txt` files next
to the records are the checks printed during each run.

`data/audit/run1/` and `data/audit/run2/` hold the blind audit samples: `audit_answers.csv` is the
sheet given to the blind reader, `audit_key.csv` the model, prompt and rule label of each answer,
and `blind_labels.csv` the blind labels.

## Rerunning the calls

The notebooks in `notebooks/` rerun the calls (first run `coin_minimal_main_*`, second run
`coin_add_*`). They need your own API keys, stored as Kaggle Secrets, and a Kaggle GPU for the open
models. The commercial APIs cannot be seeded, so new calls will not reproduce the recorded answers.
The first run's API notebook no longer checks that its second batch starts 24 hours after the first;
the batches were sent 4 hours apart, one of the departures from the preregistration listed in
Appendix C of the paper.

## Run settings

Details of the runs beyond Appendix E of the paper.

**System messages.** We add none, but the open models' default chat templates insert one: Llama's
states a knowledge cutoff and a date, and Qwen's introduces the model as Qwen.

**Output caps.** Each cap is twice the longest answer in the format trial made before the first
run, and at least 256 tokens. The three calls that reached their cap were Llama's: one each at
p = 0.49 and p = 0.7 in the first run and one at p = 0.5 in the second.

**Sending.** The shuffle seed was 20261115 in the first run and 20261121 in the second, where the
shuffle also interleaves the p = 0.5 and fair-coin calls; the open models' sampler used the same
seeds. A failed call was to be re-sent once at the end of its batch; none failed.

**Dates.** The first run's calls were made on 16 November 2026, its two batches of API calls 4 hours
apart; the second run's on 22 November 2026, DeepSeek's two batches 4.07 hours apart.

## Rank test

Proof sketch and computational details for Proposition A.6 of the paper, whose notation is used here.

### Proof sketch

Take the positions (i, j), i ≤ M and j ≤ c with c the output cap, in lexicographic order; V_M sums
over the positions where a token is drawn. Because 1ᵀ ξ_ij = 0, S_M and V_M lie in the
(C − 1)-dimensional space of contrasts. Let Q be a C × (C − 1) matrix whose orthonormal columns
span that space, S̃_M = Qᵀ S_M and Ṽ_M = Qᵀ V_M Q.

Let F_ij = σ(H_ij, π_ij). Since H_ij contains all earlier draws and returned lists, these σ-fields
are nested in the order of positions. Under (D), E[e_ij | H_ij, P_ij] = π_ij, which is
F_ij-measurable, so E[ξ_ij | F_ij] = 0, and the conditional covariance of ξ_ij given F_ij is the
(i, j) term of V_M. Hence S_M is a martingale
with respect to (F_ij) over the fixed array of Mc positions, with predictable quadratic variation
V_M. The increments are bounded, ‖ξ_ij‖ ≤ √2, so the conditional Lindeberg condition holds as the
smallest eigenvalue of B_M grows. For each fixed vector v, vᵀ B_M^{−1/2} S̃_M is then
asymptotically normal with variance vᵀ Σ v (Hall and Heyde, 1980, Corollary 3.1, pp. 58–59), and
the Cramér–Wold device gives B_M^{−1/2} S̃_M → N(0, Σ). By Slutsky's lemma,
S̃_Mᵀ Ṽ_M^{−1} S̃_M → χ²_{C−1}, and this equals S_Mᵀ V_M⁺ S_M because S_M and V_M lie in the
contrast space.

### Merging of categories

While more than two categories remain and a category after the first has an expected count
below 5, the last such category is merged into the one before it; if a category is still below 5
when two remain, the counts are reported without a test. Because the expected counts depend on the
returned probabilities, the merged categories are not fixed in advance, and for the merged
statistic the χ² reference is an approximation.

### Numerical details

Singular values of the merged V below 10⁻⁹ times the largest are treated as zero, and the degrees
of freedom are the remaining rank. Where the returned probabilities sum to more than one through
rounding, they are rescaled and nothing is left outside the list; the largest excess over one is
9.1 × 10⁻⁷.

Implementation: `rank_categories` and `rank_test` in `frozen/coin_add_stats.py`, with the positions
built by `positions` in `frozen/coin_add_analysis.py`. The first run's GPT statistic, computed
after that run with the second run's method, is in `reproduce/05_table2_bounds_gpt_rank_test.py`.

## Checks for drift and dependence

Section 4.3 of the paper summarizes these checks.

Drift: first against second half of each batch and prompt (Mantel–Haenszel z). Lag-1:
correlation between consecutive answers, with its standard deviation under independence, in the
preregistered order (completion time in the first run, sending time in the second) and in the
other order. Batches: for the fair coin, the share of heads in the first and second batch, with
Fisher's exact test Holm-corrected over the three models (first run), or the difference between
the batches (second run). Values are statistic (p-value).

| Run | Model | Drift z (p) | Lag-1, preregistered order | Lag-1, other order | Batches |
|---|---|---|---|---|---|
| First | GPT | −0.46 (0.65) | −0.008 ± 0.021 (0.74) | −0.011 ± 0.021 (0.62) | 0.942 / 0.964 (0.40) |
| First | Claude | +1.19 (0.23) | +0.014 ± 0.023 (0.43) | +0.088 ± 0.022 (0.004) | 0.992 / 0.982 (0.40) |
| First | Gemini | −0.79 (0.43) | +0.001 ± 0.017 (0.98) | +0.006 ± 0.017 (0.74) | 0.780 / 0.740 (0.40) |
| Second | DeepSeek | −1.00 (0.32) | −0.002 ± 0.019 (0.98) | −0.002 ± 0.017 (0.98) | +0.005 (0.39) |
| Second | GPT | −1.74 (0.08) | −0.043 ± 0.043 (0.47) | −0.044 ± 0.044 (0.48) | |
| Second | Claude | −0.98 (0.33) | −0.053 ± 0.042 (0.14) | −0.003 ± 0.042 (0.93) | |
| Second | Gemini | +1.69 (0.09) | −0.044 ± 0.043 (0.32) | +0.006 ± 0.044 (0.91) | |
| Second | Llama | +0.58 (0.56) | +0.007 ± 0.067 (0.80) | | |

In the first run, the preregistered checks on GPT's reported probability of heads at the answer
position give a difference of −0.003 between the second and first halves of each batch
(p = 0.41), a lag-1 correlation of +0.016 (p = 0.45), and a difference of +0.007 between the
second and first batches (p = 0.04).

Claude's lag-1 correlation in sending order in the first run rests mainly on two of its four tails
in the first fair-coin batch, which came from requests sent 0.24 seconds apart.

DeepSeek's lag-1 standard deviation is below 1/√N because its series contain only four tails in
788 answers, split across the two batches.

Sources: `outputs/final_analysis_2026-11-16.txt`, `outputs/analysis_add_output.txt`,
`reproduce/16_appD_sending_order.py` (first run in sending order).
