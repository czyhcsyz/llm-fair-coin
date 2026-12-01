# Run settings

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
