# Feature files

`tab_*` are Islam's files. `emb_dinov2s_*` come from Raid. `emb_omake_*`, `emb_dinov3b_*` and `aug_omake_rare` were extracted for the ensembles.
These files must not go into Git (shared drive only).

| File | Shape | Bytes | SHA-256 (first 16) |
|---|---|---|---|
| aug_omake_rare.npz | extra views | 5,611,336 | 8669d2914e8fa726 |
| emb_dinov2s_clin.npz | 5240 x 384 float32 | 8,117,919 | a8760c334964752c |
| emb_dinov2s_derm.npz | 5240 x 384 float32 | 8,117,919 | 19a91b20b89b6461 |
| emb_dinov3b_both.npz | 5240 x 1536 float32 | 32,405,222 | 42470dd2d6bfd925 |
| emb_dinov3b_clin.npz | 5240 x 768 float32 | 16,307,942 | 401dcf4ceb24ed1d |
| emb_dinov3b_derm.npz | 5240 x 768 float32 | 16,307,942 | 686c6c5b70aaf793 |
| emb_omake_both.npz | 5240 x 1024 float32 | 21,673,762 | b8ce71aa2e0ef0af |
| emb_omake_clin.npz | 5240 x 512 float32 | 10,942,242 | 2f03385080e457ad |
| emb_omake_derm.npz | 5240 x 512 float32 | 10,942,242 | 20f1050f460c5e39 |
| tab_all.npz | 5240 x 31 float32 | 860,186 | 184d9327d07a89ff |
| tab_demo.npz | 5240 x 15 float32 | 525,006 | 5056b58499dee4e3 |
| tab_monet.npz | 5240 x 16 float32 | 545,922 | 2dab7893f613cd7f |
