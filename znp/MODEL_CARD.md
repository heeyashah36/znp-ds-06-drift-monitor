# Model card: fraud baseline v1
**Type:** logistic regression (median imputation, scaling, log amount). Review threshold 0.0934 (top 3% of reference scores).
**Data:** custom SYNTHETIC transactions, generator seed 42, data version 96e24f0acebc. 15000 train, 5000 reference. 50,000 rows in total with 30,000 monitoring rows. Amounts are unitless mock values. PaySim was not used.
**Features:** amount, channel, hour, account_age_days.
**Reference performance:** precision 0.180, recall 0.509, auc 0.924. Score percentiles {'p50': 0.0022554328316637877, 'p90': 0.031790425976353724, 'p99': 0.17803413994674783}.
**Intended use:** demonstrating drift monitoring and analyst review.
**Not for:** real transaction decisions.
**Limits:** simple invented fraud patterns; shifts are large and clean; performance on small windows is noisy; no fairness analysis; late-label windows have no performance figures until 95% coverage.
