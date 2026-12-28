# Dataset Preparation

No raw datasets are redistributed in this repository. Download benchmark datasets from their
official sources and place them under `data/<dataset_name>/`.

## Benchmark Sources

| Dataset | Source | Pre-filtering | Notes |
| :--- | :--- | :--- | :--- |
| **MovieLens-1M** | GroupLens: https://grouplens.org/datasets/movielens/1m/ (`ml-1m.zip`, `ratings.dat`) | 10-core recursive filter, 80:20 random split | Parity multi-relation view (4 relations) |
| **Yelp2018** | LightGCN benchmark release: https://github.com/kuandeng/LightGCN (`Data/yelp2018`) | 10-core recursive filter, 80:20 split | Parity multi-relation view (4 relations) |
| **Amazon-Book** | KGAT benchmark release: https://github.com/xiangwang1223/knowledge_graph_attention_network (`Data/amazon-book`) | Pre-filtered to preserve entity alignments | Full Freebase CKG (`kg_final.txt`, 39 total relations incl. CF relation 0) |

## Expected Format for `hcgcn.data.load_edge_list_dataset`

Each dataset directory must contain two whitespace- or tab-separated files:

- `train.txt`: edge list with one interaction per line (`<user_id> <item_id>`) **or** adjacency list
  format (`<user_id> <item_1> <item_2> ...`).
- `test.txt`: same format as `train.txt`.
- Optional `kg_final.txt` (for Amazon-Book or custom CKGs): space-separated knowledge graph triples
  (`<head_entity_id> <relation_id> <tail_entity_id>`).

Both user IDs and item IDs should be zero-indexed contiguous integers. When `k_core > 0` is enabled
in the config, `hcgcn.data.apply_recursive_kcore_filter` filters and remaps IDs automatically. For
pre-aligned CKG datasets such as Amazon-Book, set `k_core: 0` so item–entity alignments remain
intact.

## Parity Multi-Relation View Note

For datasets without external Freebase alignments (**Yelp2018** and **MovieLens-1M**), paper
Section 4.5.1 describes degree-based structural relation templates (`1..3`). Consistent with the
original experiment notebook, `hcgcn.data.BipartiteDataset.build_ckg_dict` assigns relation ID `0`
to user→item edges and seeded random relation IDs in `{1, 2, 3}` to item→user edges.
