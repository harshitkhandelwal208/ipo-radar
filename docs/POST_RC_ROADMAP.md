# IPO Radar after 0.2.0 RC1

The next milestone is a stable local analytics release. Forecasting follows a separate evidence review. This plan starts from commit `6abb1ea` and describes proposed work.

## 10A — Repair packaging and CI first

- Reproduce the [Windows demo failure](https://github.com/darshan-200710/ipo-radar/actions/runs/49335963445) in the wheel environment. Trace how the demo imports Unix memory profiling. Isolate optional benchmark imports and report unavailable metrics honestly. Audit the scheduler's POSIX locking dependency separately. Never silently disable locking.
- Check the final results of [Offline CI](https://github.com/darshan-200710/ipo-radar/actions/runs/49335970929) and the local Python run. Fix failures, then require Linux and Windows wheel installation, offline demo, Python tests and GUI checks on the same candidate commit.
- Rebuild from the exact candidate revision. Verify archive contents, hashes, package version and installed help. Publish fixes under a new RC tag so RC1 stays reproducible.

## 10B — Restore collection in parallel

- Inspect the user service journal, stop flag, runtime locks and last successful cycle. Establish why collection stopped before restarting. If appropriate, replace the transient launch with a user service that resumes at login. Document pause, restart and uninstall.
- Check the next two scheduled trading-window cycles. Record last successful fetch, distinct source timestamps per issue, duplicates, revisions, missing categories and gaps. Verify a restart and isolated backup restore. Count independent IPOs separately from readings.
- Recheck both providers under the original protocol. Only start primary shadow logging when provider verification, experiment validation and strict readiness pass. Coordinate the shared poll lock. Keep independent observation records outside the prospective cohort.
- Verify the operational soak after at least seven real days with a qualifying bidding session and the existing reliability criteria. Record interruptions without backfilling.

## 10C — Prepare the stable analytics release

- Reconcile README, release notes, package metadata, model card and current status. Show exactly what the wheel, reviewed source ZIP and repository checkout include. Ensure a clean installation exposes no unqualified forecast.
- Review tracked historical uploads, logs, weights, fixtures and Git-generated source archives. Record distribution decisions by source. A curated attachment does not remove older files from public history.
- Run the [five-person walkthrough](LOCAL_WORKFLOWS.md) with synthetic data. Record task completion and confusion about stale readings, missing categories and historical comparisons. Target four of five unaided completions per task. Fix observed problems and repeat affected tasks.
- Release 0.2.0 analytics when 10A and 10C checks pass. Include checksums, migration notes and supported platforms. Keep forecasts disabled while evidence accumulates.

## 11 — Improve usable historical coverage

- Pilot the [SME queue](TASK_09D.md) on 25 issues spanning years and exchanges. Track verified dates, price bands, lot versus minimum application, source identity and publication evidence. Measure newly eligible unique IPOs per hour before scaling.
- Use [09E](TASK_09E.md) page evidence to support additional financial statement layouts. Validate against independently checked pages and unseen documents. Preserve units, accounting basis, period and actual availability. Quarantine ambiguous extractions.
- Rebuild a separate 09A candidate with corrected canonical IDs. Compare counts, exclusion reasons and selection bias against the 1,147-event baseline. Verify feature availability and split isolation. Prioritize missing fields that actually change eligibility.

## 12 — Benchmark and qualify a new candidate

- Proceed when new evidence yields a usable chronological cohort or a justified correction changes the evaluation. Repeat 09B on matched IPOs against rolling and historical medians and prevalence. Report segment results, loss recall, calibration, abstention and paired uncertainty. Keep a future evaluation period untouched.
- Freeze any selected candidate and comparison before prospective collection. Use the [existing milestone 3 criteria](IMPLEMENTATION_PLAN.md) at a predeclared review. Require at least 50 eligible IPOs per segment and stage, 90% prediction coverage, 5% relative MAE improvement and a paired 95% interval entirely below zero for candidate minus baseline error. Review probability and interval outputs independently.
- Use local CPU by default. The private fit took about five seconds. Benchmark the local RTX 4050 only for a measured bottleneck. Consider Kaggle only when permitted data and a timed workload justify remote compute.
