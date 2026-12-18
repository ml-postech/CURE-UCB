# Offline benchmark inputs

The IMDB and XSum archives are private and distributed separately. If you have
access, place the corresponding file at `inputs/imdb.npz` or `inputs/xsum.npz`.
Both paths are ignored by Git. LTF and concave benchmarks need no extra files.

The two NumPy archives contain only the environment signals consumed by the
bandit simulator. No review text, news articles, prompts, model weights, policy
actions or regret traces are included. Load with `numpy.load(..., allow_pickle=False)`.

## IMDB

`imdb.npz` stores one shared expected-accuracy array, `means` (7 × 50,000),
and 50 paired binary observation streams per horizon protocol. Each observation
indicates whether the corresponding classifier predicted the next label correctly
before its online update. The arm order is logistic regression (0.003), neural
networks with hidden sizes (1), (5), (2, 2, 2) and (1, 1, 2), naive Bayes, and
online gradient descent (0.003).

`first_1` through `first_50` are used at horizon 5,000. `later_1` through
`later_50` contain the 50,000-step replay used at other horizons. Each stream
is packed with `np.packbits(..., axis=1)` and decoded with `np.unpackbits`.
The two streams preserve the shuffling behavior of the original experiment.
Each policy observes only the next bit of its chosen arm. Mean accuracy is
reserved for regret evaluation.

## XSum

`xsum.npz` stores `means` (5 × 1,000), the reward functions evaluated at
pull counts 0 through 999 using the main experiment's interpolated curves.
The first four rows correspond to Qwen3.5 models with 2B, 4B, 9B and 27B
parameters fine-tuned on XSum. The last row is Qwen3.8-Max with in-context
examples. These rewards already incorporate preprocessing and training costs.
The simulator adds the observation noise at runtime.

See Section 6 and Appendix A of the [paper](https://shinebobo.github.io/CURE-UCB/static/pdfs/cure-ucb.pdf)
for the model-selection setup. The synthetic reward functions live separately
in [cure_ucb/instances](../cure_ucb/instances).
