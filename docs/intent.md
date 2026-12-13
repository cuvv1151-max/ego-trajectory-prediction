# Does motion classification help trajectory selection?

Keep the [distilled student](distill.md) as the single-model reference. Joint training improved start crossings relative to matched trajectory-only fine-tuning, but explicit reweighting did not reduce false movement. The initial classifier never predicted creep on development data.

![Motion classification confusion matrices](../figures/intent.png)

## Setup

The frozen Transformer produces four trajectories. The student scorer shares its two actor hidden layers with a new head that averages embeddings across candidates, appends observed speed capped at 2 m/s and predicts four logits. The generator stays frozen. The labels are motion proxies derived from logged positions. They do not establish driver intent.

For each anchor, compute speed over the last observed interval. Speed at least 0.5 m/s gives moving. Otherwise use maximum displacement from the anchor over the next 30 replay ticks (nominally three seconds). At most 0.5 m gives hold, at least 2 m gives start, and intermediate values give creep. Future motion enters only the targets. Training uses 14,805 overlapping anchors from 2,115 episodes on 24 training drives. Counts are 3,311 hold, 524 start, 242 creep and 10,728 moving.

For each seed (17, 37, 73), initialize from its student checkpoint. Run 12 epochs with shared shuffle order, Adam at 0.0005, batches of 256 and gradient norm cap 0.5. Use the existing trajectory objective (75% medoid and 25% recorded ADE). The matched control adds zero classification weight. Joint models add 0.15 times weighted cross-entropy. Initial weights use inverse square root of training counts. An exploratory follow-up uses inverse counts after reviewing the first confusion matrix.

At inference the auxiliary-only variant uses the original weighted trajectory decoder. The fusion variant reuses the same weights. For observed speed below 0.5 m/s it adds half the predicted log probability of each candidate's displacement class to its score before softmax. It blends four trajectories even when they disagree. All other decisions retain the original scores.

## Three-second classification

First decision per development episode, averaged across seeds. Support counts refer to unique episodes. Precision and recall are zero for classes with no predictions.

| Class | Support | Initial precision | Initial recall | Inverse-count precision | Inverse-count recall |
|---|---:|---:|---:|---:|---:|
| Hold | 380 | 89.55% | 94.74% | 91.58% | 83.51% |
| Start | 44 | 41.45% | 54.55% | 31.70% | 55.30% |
| Creep | 26 | 0.00% | 0.00% | 6.48% | 12.82% |
| Moving | 1,202 | 99.94% | 99.06% | 100.00% | 98.14% |

Overall accuracy was 95.32% versus 92.29%. Macro F1 was 0.596 versus 0.588. Moving accounts for most episodes and is defined directly by observed speed, which the head receives. Its high recall therefore provides little evidence about future motion. Under inverse counts, 8.6% of recorded holds were classified as creep.

## Six-second replay

The existing [closed-loop protocol](closed_loop.md) covers 1,652 episodes from 17 reused development drives. Its six-second horizon yields 94 starts and 332 holds, distinct from the three-second labels above. A crossing means simulated peak displacement reached 2 m in any direction. Neither a crossing nor a geometric overlap establishes real-world driving quality by itself. No test logs were loaded.

| Model | Mean error (m) | Final error (m) | Start crossing | Hold crossing | Off map |
|---|---:|---:|---:|---:|---:|
| Original student | 1.744 | 4.963 | 53.90% | 11.65% | 7.83% |
| Matched trajectory only | 1.751 | 4.988 | 52.48% | 11.24% | 7.85% |
| Auxiliary only | 1.752 | 4.989 | 54.96% | 11.45% | 7.95% |
| Auxiliary + fusion | 1.757 | 5.002 | 55.32% | 12.15% | 7.97% |
| Inverse counts only | 1.753 | 4.994 | 53.55% | 11.04% | 7.89% |
| Inverse counts + fusion | 1.757 | 5.005 | 54.96% | 11.95% | 7.89% |

Relative to matched trajectory-only training, the initial auxiliary loss changed start crossings by +2.48 percentage points (95% interval +0.69 to +4.81) and hold crossings by +0.20 points (-0.21 to +0.55). Adding fusion to that model raised hold crossings by 0.70 points (+0.21 to +1.23) with a start difference of +0.35 points (-0.72 to +1.67). Intervals resample whole drives 5,000 times after averaging paired episode differences across fixed seeds. They exclude retraining and model-selection uncertainty.

Next, separate observed speed from prediction. For low-speed anchors, evaluate a binary hold versus departure probability and a conditional displacement estimate. Select thresholds on training-drive folds before testing on fresh drives. Track false starts, recall and onset timing together.

## Reproduce

Complete [distillation](distill.md#reproduce). Retain the training tensors, student checkpoints, replay caches and distill_metrics files. Set MAP to the Pittsburgh GeoPackage in Bash.

~~~bash
for seed in 17 37 73
do
    python -m experiments.train_intent "$seed"
    python -m experiments.evaluate_intent "$MAP" "$seed"
done
python -m experiments.evaluate_intent summary
python -c "from pathlib import Path; import shutil; [shutil.copy(Path('artifacts/joint')/('intent_'+k+'.csv'), 'results') for k in ('training','scores','paired','classification','confusion')]"
python -m experiments.plot_intent
python -m unittest discover -s tests
~~~

[Training](../results/intent_training.csv) / [Classification](../results/intent_classification.csv) / [Confusion counts](../results/intent_confusion.csv) / [Replay scores](../results/intent_scores.csv) / [Paired intervals](../results/intent_paired.csv)
