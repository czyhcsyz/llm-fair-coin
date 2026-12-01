# Checks for drift and dependence (Section 4.3 of the paper)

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
