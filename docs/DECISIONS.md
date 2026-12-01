# Decisions

| Date | Decision | Reason |
|---|---|---|
| 2026-11-19 | Implement one phase at a time, beginning with Phase 0. | The specification requires human confirmation before advancing phases. |
| 2026-11-19 | Pin dependencies to versions available at scaffold time and use Python 3.11 for Actions. | The specification requires pinned dependencies; local verification is intended to remain compatible with Python 3.11. |
| 2026-11-19 | Leave `config/sources.yaml` empty until Phase 1. | The spec prohibits guessing feed URLs and defers verified source discovery to Phase 1. |
| 2026-11-19 | Use 25 verified RSS feeds and keep all `tos_checked` values false. | The Phase 1 source gate requires official-feed verification while reserving legal/terms approval for the owner. |
| 2026-11-19 | Use `langdetect` with `SEED = 1337` for fixed-seed language detection. | It provides deterministic fixed-seed detection and marks malformed or short text as `und`. |
| 2026-11-19 | Initially schedule the pipeline every 8 hours rather than every 30 minutes. | This reflected the owner's lower-frequency operational preference. |
| 2026-11-20 | Schedule the pipeline hourly at minute 30. | The owner requested hourly runs to reduce uncertainty around observing the schedule; minute 30 also avoids top-of-hour congestion. |
| 2026-11-20 | Limit embedding and clustering to the configured rolling window and keep generated embeddings/intermediate files in runner temporary storage. | Prevents unbounded work and ensures generated vectors/caches are never committed to the data branch. |
| 2026-11-20 | Initially require at least 800 English headlines spanning four ISO weeks for the gold snapshot, sampled round-robin across day/source buckets. | Original history requirement; superseded by the 2026-11-25 decision below. |
| 2026-11-20 | Use `sha1(a_id + "|" + b_id)` for pair IDs after lexical ID ordering; export one random negative per positive with a minimum target of 50. | Makes pair IDs deterministic and ensures a reproducible negative sample while retaining all labeled blocking candidates. |
| 2026-11-20 | Keep story annotations as one JSONL record per story with `headline_ids`, `ambiguous`, and `roundup`; treat roundup and ambiguous stories as excluded from pair labels. | Preserves human decisions and supports pair-mode agreement without adding fields to the specified pair-label contract. |
| 2026-11-20 | In story bootstraps, assign a cross-story negative to both endpoint clusters and weight it by the product of their bootstrap multiplicities. | Preserves dyadic dependence rather than pretending each negative pair is an independent sample. |
| 2026-11-20 | Represent undefined Cohen's kappa as `null` and exclude undefined bootstrap replicates from its interval. | Avoids reporting a fabricated score when observed agreement has no marginal variation. |
| 2026-11-25 | Require at least two ISO weeks, rather than four, for the Phase 3 gold snapshot while retaining the 800-headline minimum. | The owner needs to begin labeling sooner; two weeks is the minimum history for a usable initial sample. |
| 2026-11-30 | Create Phase 4 group splits at 60/20/20 by story using seed 1337, plus a temporal holdout on the latest ISO week. Exclude stories spanning the temporal boundary and all pairs crossing split boundaries. | Prevents story leakage while preserving a fixed validation/test protocol and a separate time-based generalization check. |
