# Team research archive

The research cycle ended on 31 December 2026. See the [last complete measurement](../../../RESULTS.md#final-confirmation) and the [last evaluated source revision](https://github.com/Smallfu666/compress-loop/tree/c9f3d1e89ac438aeb2e88f07dc6d5d05a3d63232). The branch inventory below is the earlier team snapshot.

[refs.tsv](refs.tsv) records the full Git object IDs of all 156 branches and 3 tags just before the branch cleanup on 19 December 2026. At the time, `main` pointed to [3f39d4c](https://github.com/Smallfu666/compress-loop/commit/3f39d4c0beeeeb2d3f33f803ea28085b23c07923).

The [experiment code](https://github.com/Smallfu666/compress-loop/tree/9f595ae936a1508a9a2bcfca744211c8540783e4) and [matched results](../latent_residual/README.md) from the round completed on 20 December are on `main`. Research continued after that round. The 19 December archive tag still points to the same commit. Reproducing the 20 December results requires fixed P82 files stored outside Git.

| Topic | Reference |
|---|---|
| Official contest results and cross-validation | [RESULTS.md](../../../RESULTS.md) |
| Final method, quantization and failed experiments | [final-method.md](../final-method.md) |
| Research and compression comparisons | [#224](https://github.com/Smallfu666/compress-loop/issues/224) |
| Evaluation sets and scoring differences | [#232](https://github.com/Smallfu666/compress-loop/issues/232) |
| Review and integration scope for the previous two rounds | [#236](https://github.com/Smallfu666/compress-loop/pull/236) |
| Post-contest two-layer prediction | [#237](https://github.com/Smallfu666/compress-loop/issues/237) |
| Shared KV, layer-by-layer feedback and four-head groups | [#239](../context_ar2/README.md) · [#241](../closed_loop/README.md) · [#245](../palu_grouped/README.md) |
| Context residuals and independent decoding | [#257](https://github.com/Smallfu666/compress-loop/issues/257) · [Experiment notes](../latent_residual/README.md) |

The original branches reached 728 commits. The old `main` already included 692 of them. The tips of `search/ds-lead` and `search/ds-r1b` accounted for the remaining 36. The archive merge joined those two histories while preserving the working tree reviewed in #236. Earlier candidates, duplicate submission directories and research tools remain available at their respective revisions. The Git archive excludes external experiment weights, deleted local caches, cluster data and uncommitted files.

## Inspect and restore branches

Run this read-only example from the root of a full clone. Substitute any branch name from the table.

```sh
name=search/ds-r1b
oid=$(awk -F '\t' -v ref="refs/heads/$name" '$1 == ref {print $2}' kvhack/notes/team-archive/refs.tsv)
test -n "$oid" && git show --stat "$oid"
```

To resume work locally, create a branch with `git switch -c "restore/$name" "$oid"`. The three original tags remain intact. To check whether every old branch is recoverable from the fixed archive tag `archive/team-2026-12-19`, run the following command.

```sh
awk -F '\t' '$1 ~ /^refs\/heads\// {print $2}' kvhack/notes/team-archive/refs.tsv |
while read -r oid; do
    git merge-base --is-ancestor "$oid" archive/team-2026-12-19 || exit 1
done
```
