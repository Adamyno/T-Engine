# Glimmer: suffix edit loses an eligible live prefix with one slot and host archive

Reproduced on a single RTX 2080 Ti (22 GiB), SM75, Windows native build of T-Engine 53e6309, official Muse Glimmer 1.5 30B INT4 and matching assistant. Synthetic text only, serial requests. No change to model weights.

A cold 54,686-token request followed by an edit of the last user turn produces 54,690 input tokens, with 54,683 shared prefix tokens. The one-slot archive-enabled path stows the only eligible live slot before selecting a retained sliding-window checkpoint. That falls back to the 146-token system checkpoint even when the live ring still held the edited prefix.

| Configuration | Reused tokens | New prefill rows | Edited request wall time |
|---|---:|---:|---:|
| GLIMMER_SLOTS=1, default archive | 146 | 54,544 | 47.749 s |
| GLIMMER_SLOTS=2, default archive | 54,683 | 7 | 0.960 s |
| GLIMMER_SLOTS=1, host archive disabled | 54,683 | 7 | 0.979 s |

All edited replies passed independent retrieval checks; each generated 77 tokens and accepted 61/285 DFlash proposals. These are single diagnostic runs, not a general latency ranking.

For single-user serving, GLIMMER_SLOTS=2 with normal archiving is the verified configuration workaround. One slot without host archiving trades away reuse when switching conversations, so it is less useful for that pattern.

The native fix is still a proposal, not implemented here: preserve the eligible live match when stowing the sole source slot, or retain the exact sliding-window checkpoint before releasing it. See Sessions::begin and Sessions::stow in src/models/glimmer/capi_srv.cpp. Must preserve branch semantics and the fallback when capacity is insufficient.

No changes to the engine are made in this PR.
