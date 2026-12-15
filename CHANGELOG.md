# Changelog

## Unreleased

- Licences: MIT for the software, CC BY-NC-SA 4.0 for the data and trained model, and
  third-party material keeps its own terms. Scope in NOTICE.md.
- Web interface (`gui/`): a local React dashboard over the existing `ipo` commands, with
  monitor, history and system views. The monitor opens from the saved snapshot and only
  refreshes live when asked. The history table shows a swipe hint on narrow screens.
- Retired GMP end to end: removed live GMP fetchers (`investorgain`, `ipowatch`, `ipopremium`,
  `ipocentral`), GMP alerts, schema/CLI/GUI GMP fields, `pre_listing` stage, and GMP model
  features/linear blending. Versioned live caches and GUI snapshot cache (`version 2`) invalidate
  unversioned legacy caches, and model bundle contract `v2` refuses legacy GMP bundles before
  inference while keeping `models/` and archived reports preserved for audit.
- Audited training labels (`data/label_audit.py`, `docs/LABEL_AUDIT.md`): specified `NSE > BSE > MCX-SX`
  exchange selection and source priority before cross-source price comparisons, retained verified flat
  opening returns (`0.0%`), separated placeholders/missing prices/invalid denominators/duplicates/disputed
  conflicts into quarantine (`label_quarantine.parquet`), and added aggregate year/segment/reason counts
  plus sensitivity reporting.

## 0.1.0 - 2026-10-18

- Initial public release.
- Data build fixes: exact-zero listing gains are blanked as placeholders, and exact-zero GMP and subscription multiples (final and day-wise) are blanked too. A missing value stays missing and is never read as zero.
- Model: five-seed release fit (seeds 7 to 11).
- The hyperparameter search (40 trials on 2022-2024) ran, but its settings were not adopted: the confirmation check on 2022-2024 showed the defaults no worse.
- Shrinkage weights are 1.0 at every stage (no blending toward the median).
- Dashboard: the segment's training median is shown, marked "model not used", at any stage where the model is worse than the historical median on the latest blocks.
