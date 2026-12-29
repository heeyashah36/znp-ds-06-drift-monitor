# Alerts report (synthetic data)

Model v1, data 96e24f0acebc. Thresholds: `{'psi_warn': 0.1, 'psi_crit': 0.25, 'miss_warn': 0.02, 'miss_crit': 0.1, 'volume': 0.3, 'recall_drop': 0.15, 'precision_drop': 0.15, 'label_coverage': 0.95, 'z_min': 2.58}`

Performance alerts need an absolute drop AND a two-proportion z of at least z_min. z_min was added after a first run (seeds 100-119) gave 14 false alerts in 140 non-fault windows (10.0%) with 100/100 detected. The repeat figures below use different seeds.

## Seed 42 fixtures

| Window | Scenario | Labels on arrival+7d | Recall | Alerts (severity, rule, feature) |
|---|---|---|---|---|
| w01 | stable | 100% | 0.50 | none |
| w02 | stable | 100% | 0.61 | none |
| w03 | seasonal_volume | 100% | 0.34 | info volume_change row_count |
| w04 | stable | 100% | 0.37 | none |
| w05 | feature_shift | 100% | 0.67 | critical feature_drift amount; critical feature_drift channel; critical score_drift score |
| w06 | feature_shift | 100% | 0.66 | critical feature_drift amount; critical feature_drift channel; critical score_drift score |
| w07 | stable | 100% | 0.47 | none |
| w08 | missing | 100% | 0.22 | critical missing_feature amount |
| w09 | missing | 100% | 0.58 | critical missing_feature amount |
| w10 | stable | 100% | 0.30 | none |
| w11 | label_degradation | 100% | 0.00 | critical performance_drop recall; critical performance_drop precision |
| w12 | late_labels | 59% | unavailable | info volume_change row_count |

Window-level result, seed 42: {'tp': 5, 'fp': 0, 'fn': 0, 'tn': 7, 'delay_days': {'w05': 0, 'w06': 0, 'w08': 0, 'w09': 0, 'w11': 7}}

20 other seeds: {'tp': 100, 'fp': 0, 'fn': 0, 'tn': 140}
False alert rate 0.0%, detection rate 100.0%.

Delay is in days after the window arrives: input rules fire at 0, performance rules wait for labels (7).