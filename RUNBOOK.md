# Retraining and rollback runbook
No automatic retraining or deployment. Every action needs a named analyst and a second, named approver.

## Triage
1. Open the dashboard. Acknowledge the alert with `POST /api/reviews`.
2. `missing_feature`: check the upstream pipeline first. Fix data; do not retrain on broken inputs.
3. `feature_drift` / `score_drift`: confirm whether it is a real business change (campaign, new channel) or a bug.
4. `performance_drop`: check label quality and fraud-team notes.
5. `volume_change` alone: record it; no retraining.
6. Labels unavailable: wait. Never fill missing labels with 0. Re-evaluate when coverage reaches 95%.

## Retrain (state `retrain_requested`, then `retrain_approved` by a second person)
1. Use only rows with arrived labels; split by time, keeping the newest windows as holdout.
2. Train with `monitor.train(train_df, reference_df, "v2")` and save as `artifacts/v2.joblib`. Never overwrite v1.
3. Compare v1 and v2 on the same holdout: precision, recall, AUC, alert-queue size.
4. Promote only if recall improves and precision does not fall by more than 0.05. Write `v2` to `artifacts/active.txt`.

## Rollback (state `rollback_approved`)
1. Trigger: the new version breaches a critical performance rule, or fails to score.
2. Write the previous version to `artifacts/active.txt`, restore its baseline JSON, re-run monitoring, record the reason.

## Scope note
This prototype's dashboard reads v1 only. Loading `active.txt` and checking that approvers differ are manual steps here.
