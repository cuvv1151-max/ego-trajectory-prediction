# V3.3a | Checkpoint audit and open-loop comparison

Run python -m v3.evaluate with artifacts/v3/v32_results.zip and the original A3 inputs.
The audit checks the exact file set, training manifest, checkpoint hashes, run identities,
best epoch, finite weights and strict loading. It summarizes the GPU metrics in the
archive. It does not regenerate all trajectories. See [nine runs](../results/v33_open.csv).

The early stopping partition has 30,135 rows from 4,305 clips in 58 drives.
These rows were used for checkpoint selection. D16 selects the medoid of 16 draws.
Oracle ADE uses ground truth to pick the closest of those draws per row.
Distances are metres. Values are means over seeds 17, 37 and 73. SD is the sample
standard deviation of the three per-seed D16 ADEs.

| Encoder | Validation loss | D1 ADE | D16 ADE | SD | D16 FDE | Oracle ADE |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 0.019847 | 0.5313 | 0.4520 | 0.0029 | 1.0027 | 0.1954 |
| Mean | 0.019897 | 0.5294 | 0.4539 | 0.0028 | 1.0041 | 0.1983 |
| Attention | 0.019423 | 0.5321 | 0.4548 | 0.0059 | 1.0074 | 0.1978 |

Attention minus Flat D16 ADE is +1.5, +11.8 and -5.0 mm respectively.
The loss reduction depends on seed 73. There is no consistent D16 advantage.
Flat's 0.2567 m gap to oracle suggests testing a scorer on fixed draws. The gap
is an optimistic reference with future information. Keep frozen G unchanged.
Flat is a fresh training run and should not be substituted for G in Round 9.

## Development replay

Run python -m v3.replay CITY MAP --smoke for boston and singapore separately.
Seed 17 passed the first four clips of each city for all three modes with active
diffusion, six-second non-reactive H2 replay and finite metrics. Smoke writes no
replay files. Omit --smoke for the nine runs per city. Existing full results in
artifacts/v3/replays are checked against identifiers, input and model hashes.
Compare paired clips and resample entire drives before making closed-loop claims.
No Las Vegas samples are used.
