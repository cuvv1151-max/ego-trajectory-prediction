# Four trajectory hypotheses and a matched single-query control

The four-query decoder covers more futures, but the score often selects a poor trajectory at starts. For a single prediction keep the one-query decoder as a development candidate. Neither result is a fresh test estimate. All numbers below use 48,023 overlapping Pittsburgh development windows from 17 previously examined drives. No test data were loaded.

## Results

| Output rule | ADE (m) | FDE (m) | Final error above 2 m | Any point outside map polygons |
|---|---:|---:|---:|---:|
| Previous frozen map model | 0.5903 | 1.4045 | 23.15% | 1.80% |
| Single learned query | 0.5435 | 1.2935 | 22.22% | 1.75% |
| Highest score of four | 0.5904 | 1.4096 | 24.79% | 2.16% |
| Probability-weighted coordinate mean | 0.5601 | 1.3380 | 22.69% | 1.78% |
| Best of four with hindsight | 0.3016 | 0.6821 | 6.38% | n/a |

The last row takes separate minima of whole-path ADE and final-point FDE. These may be different candidates. A miss in this row requires all four endpoints to be more than 2 m from truth. These are coverage measures requiring the recorded future. Coordinate averaging can blend incompatible paths. The first-ranked path has 0.0469 m higher ADE than the matched single-query model (95% paired drive bootstrap interval +0.0431 to +0.0509 m across 5,000 resamples after seed averaging). It lost on all 17 drives. Changing the loss and adding a decoder both distinguish the single-query control from the previous map baseline.

Map coverage checks the six ego reference points against the union of lane polygons, connector polygons and intersections in Pittsburgh 9.17.1937. All six recorded samples were covered for all development windows. About 2.25% of individual candidates had an uncovered point. In 0.69% of windows every candidate had at least one. This check does not evaluate the vehicle footprint, lane direction, collisions, signals or movement between timestamps.

## Ranking failure at starts

| Subset | Single ADE | Highest score ADE | minADE@4 | Highest score wins ADE |
|---|---:|---:|---:|---:|
| All | 0.5435 | 0.5904 | 0.3016 | 38.96% |
| Start | 1.2264 | 1.4878 | 0.4015 | 9.75% |
| Hold | 0.0831 | 0.0688 | 0.0516 | 69.25% |
| Deceleration | 0.5437 | 0.6022 | 0.2796 | 32.78% |
| Intersection | 0.6580 | 0.7145 | 0.3949 | 35.22% |

![An observed start and the four ranked forecasts](../figures/multimodal.png)

For seed 17, 863 of 1,610 start windows had a top trajectory staying within 0.5 m. The figure illustrates a failure selected after evaluation. Among 645 such cases with recorded forward travel above 2 m and an alternative endpoint within 1 m of truth, the example has median recorded forward displacement. At 3 s the ego traveled 3.49 m forward. Rank 1 (63.8%) predicts -0.10 m, while rank 3 (9.3%) predicts 2.94 m. The percentages estimate the decoder's relative scores for winning ADE. They are neither calibrated maneuver probabilities nor fixed labels for turns.

## Training and reproduction

Follow [the map protocol](hdmap.md) first. Keep the geometry encoder and original regression head frozen. Each learned query adds projected ego context and attends to the frozen five-token memory through a 24-dimensional, four-head Transformer decoder layer. Its outputs are 12 scaled corrections around the original six-point forecast and one logit. Use the previous topology filter only during development inference, as in the map experiment. No route or future positions are passed to the decoder. The original forecast uses recorded timestamp intervals.

Train on 309,491 Pittsburgh windows with batch size 512, Adam at 0.001, three passes and seeds 17, 37 and 73. Minimize winning ADE in metres plus 0.2 times cross-entropy on its query index. Only the winning path directly receives regression gradients. With one query the classification term vanishes. Use softmax over logits for ranking. Each run is scored separately before averaging. Use the same environment as the map experiment.

~~~bash
python -m experiments.train_multimodal --k 4
python -m experiments.train_multimodal --k 1
python -m experiments.evaluate_multimodal /path/to/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg
python -m experiments.plot_multimodal
python -m unittest discover -s tests -p test_multimodal.py
~~~

Outputs go to artifacts/joint. Keep weights, tokens and per-window forecasts private. [Metrics](../results/multi_scores.csv) / [Paired differences](../results/multi_paired.csv) / [Score reliability bins](../results/multi_calibration.csv) / [Query usage by seed](../results/multi_usage.csv).

A next experiment could train a separate scorer on out-of-fold training predictions using recent lead movement. Monitor start error and false starts on hold windows together. Freeze the scorer before evaluating on new drives.
