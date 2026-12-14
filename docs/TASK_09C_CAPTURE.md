# Task 09C — NSE observation capture

One supported `ipo research observations collect --provider nse --live --json`
cycle completed on 2026-12-14. The first sandbox attempt stopped at the private
lock-file write before provider access; the authorized escalated invocation
completed. No continuous scheduler was started.

The initially absent private store now contains 27 observations across four
provider issues and one coverage cycle. All rows have `live_http` acquisition
and `nse_single_exchange` scope. The provider returned 13 issues; 77 category
readings were rejected for missing values. There were zero stale readings,
missing timestamps, provider failures, or collection errors. The single provider
fetch involved 16 HTTP requests.

Source timestamps span 2026-12-14 10:33:11–10:34:40 UTC; local availability is
2026-12-14 10:36:37.932386 UTC. These are separate clocks. Store checksum
verification passed for all 27 records using the read-only verification API.
Private issuer identities and subscription values are not reproduced here.

The 09A materialization loader previously left persisted live rows with unknown
historical evidence classification, while the coverage loader inferred verified
status from provider alone, including injected observations. Shared coercion now
classifies explicitly recorded `live_http` rows only with matching provider and
semantic scope. Local imports retain `local_operator_import`; injected and
unknown acquisition do not gain verified status. Read-only inspection confirms
both loaders consume the same 27 persisted rows as verified NSE timestamped
evidence. Coverage still requires identity reconciliation and pre-cutoff
availability; capture counts do not establish variant eligibility or readiness.
The offline dataset coverage command consumed 27 observations, reported zero
eligible IPOs for C_NSE_NATIVE and F_SUBSCRIPTION_TRAJECTORY, and confirmed
`network_calls=0`, `mutated=false`.

Inventory now separates genuine timestamped observations from verified pre-cutoff
evidence. Read-only inspection reports 27 genuine timestamped live rows and zero
confirmed pre-cutoff rows, explicitly marked
`unavailable_without_issue_prediction_cutoffs`. Source time preceding fetch time
alone does not establish prediction-cutoff eligibility. Injected and unknown
acquisitions are excluded from the genuine count; nonlegacy primary snapshot
counts are separately named and do not imply pre-cutoff verification.

No primary experiment, forecasts, GMP collection, other provider fetch, training,
or promotion was performed.

Validation: 45 focused reconstruction, subscription, coverage/readiness, and
materialization CLI tests passed, including acquisition-mode and scope regression
checks and an inventory regression covering injected and unknown acquisitions.
