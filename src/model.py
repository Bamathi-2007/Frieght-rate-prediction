"""Fixed LightGBM settings shared by the final model and temporal evaluation."""

LGBM_PARAMS = dict(
    n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
)
LEVEL_SHRINK = 0.75      # shrinkage retained for the separately evaluated historical offset
N_SEEDS = 3
