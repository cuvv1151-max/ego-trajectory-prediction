# Experiment report

## Data and split protocol

| Data | Split unit | Windows | Use |
|---|---|---:|---|
| nuScenes Trainval | 680 scenes | 20,468 | Fit model and normalizers |
| nuScenes Trainval | 170 scenes | 5,088 | Validation and ablations |
| nuPlan Mini | 11 drive groups | 9,258 | Frozen transfer evaluation |
| nuPlan Mini | 28 drive groups | 18,443 | Gate selection |
| nuPlan Mini | 13 drive groups | 10,786 | Gate test and later exploratory analysis |

The 64,043 windows overlap. The nuScenes split ranks entire scenes by SHA-256 of the scene token and uses the first fifth for validation. This is a custom split. nuPlan sampling uses the nearest lidar timestamp on a 0.5 s grid within each scene. Removing the two segment offsets from log names groups 64 files into 52 inferred drives. City-stratified hashing assigns the external set first, then locks a test subset of the reserve. Route overlap was not independently verified.

## Model inputs and controls

The constant-velocity baseline uses the last observed displacement and actual evaluation horizons. The forecast positions are labels only. The feature vector contains eight historical coordinates, four intervals, a candidate flag and two offsets, a relative-velocity flag and forward relative speed, two fitted ego motion terms, a motion validity flag and candidate forward speed. Ego motion uses a quadratic fit. Candidate speed uses a linear fit with at least three consecutive observations. Missing candidate fields default to zero. The training objective is squared error on standardized residuals with Adam, 30 epochs and batches of up to 256.

The source uses vehicle.car and the target uses the broader vehicle class. Native ego poses are used without independent reference-point calibration. The lead_deceleration slice requires a candidate and an ego speed drop greater than 1 m/s at the final interval. It makes no assertion about the lead vehicle braking.

## What changed the decision?

The direction filter compares two 17-feature models trained separately. It rejects tracks moving at least 1 m/s with forward cosine below −0.5 over about one second. The 21-feature motion model was also compared with a 23-feature variant adding direction validity and cosine. Direction reduced overall ADE from 0.808 to 0.803 m but increased deceleration ADE from 0.852 to 0.867 m. The original selector was retained.

For frozen transfer the paired change in window-weighted ADE was −0.202 m. Resampling 11 drive groups with replacement 10,000 times gave a descriptive 95% interval of −0.261 to −0.152 m. Low-speed windows account for 39.7% of external cases versus 15.8% of source validation.

At speeds below 0.5 m/s, maximum future displacement defines hold (≤0.5 m), creep (between 0.5 and 2 m) and start (≥2 m). These labels are evaluation-only. On development data, minimize ADE while limiting start ADE and FDE degradation to 0.05 and 0.10 m respectively. The selected rule scales the residual by 0.8 when both recent interval speeds fall below 0.05 m/s. The test set showed overall gains in all 13 drive groups but start ADE worsened in every group. See [paired intervals](../results/test_paired.csv).

## Exploratory follow-up

Merge consecutive same-label windows within each log and scene when the gap is at most 0.65 s. The 271 start windows yield 86 segments. Track the current candidate backward by ID. A candidate start requires a previous speed below 0.5 m/s followed by at least two intervals with forward speed ≥0.5 m/s. Ego onset uses two consecutive future intervals with speed ≥0.5 m/s. Compare the ends of the first qualifying intervals, taking the first detected candidate onset per segment. The 21 qualifying segments span nine drive groups. Sampling resolution and the limited history constrain the lag estimate.

A post-hoc replay restores the original prediction when the same candidate remains selected for five frames and both recent forward speeds reach 0.5 m/s. Start FDE falls from 3.551 to 3.522 m, still above the original 3.445 m. This analysis cannot establish lane membership or causal influence. Future evaluation should freeze the rule, use unseen logs and report hold, creep and start separately.
