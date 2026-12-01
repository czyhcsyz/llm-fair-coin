# Fingerprints of the frozen files

SHA-256 of each file's text with leading and trailing whitespace removed
(`hashlib.sha256(open(f, encoding="utf-8").read().strip().encode()).hexdigest()`). The files are in `frozen/`.

| File | Run | Frozen | SHA-256 |
|---|---|---|---|
| `minimal.py` | first | 16 Nov 2026, before the calls | `c3a7079d31fdfc81aa3f29f9e78ad229caae4cc6c53e17745f8222635c1775bf` |
| `analysis_final.py` | first | 16 Nov 2026, after the calls and before any share of heads was computed | `3a0190aef7ca00c89c8c87a5779f76937c05982975757490b98875ee65490ada` |
| `coin_deepseek.py` | second | 21 Nov 2026, before the calls | `e206183114623bf5b9757c61db63d23d0c73fba9e06b4d9b5e8d436ceadba2b0` |
| `coin_add.py` | second | 21 Nov 2026, before the calls | `deb74f3ece71d84adbd940c3f7670c7f956713c6ca1d9d42ee6d0be44fb95bfc` |
| `coin_add_stats.py` | second | 21 Nov 2026, before the calls | `b4d5cf6225674f95b71f1baf825594b3f00a0b13949c0fbc525f18f8c468ce17` |
| `coin_add_analysis.py` | second | 21 Nov 2026, before the calls | `bc4b206eb88d966520c2d7fbe9554bb4d2208e31117fc13796d1d8751fe7088b` |
| `validate_add.py` | second | 21 Nov 2026, before the calls | `4433428d6fc3cd6a4e0f3b4f28f857207d0accccad7c0d2a320adee99e41e32a` |

The second run was preregistered on 20 November 2026. The run checks in `data/` print the fingerprints of
`minimal.py`, `coin_deepseek.py` and `coin_add.py`. `analysis_final.py` and `validate_add.py` differ from their
frozen versions in one comment each.
