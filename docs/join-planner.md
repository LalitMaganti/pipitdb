# Join planner

The join planner chooses how a region of inner joins, and the filters above
them, is joined, wherever the query wrote each condition. It is a small
memo, after Graefe's Cascades and Columbia, in `join_planner.rs`.

## Memo

1. **Region.** Each maximal tree of inner joins and the filters above it.
   Its leaves, scans or subtrees the planner can't look into, are the
   *relations*. A mark join of `x IN (query)` joins as an inner join when
   only a bare conjunct of the filter above reads its mark and it joins on
   a column unique in its query. A left join does when a conjunct above is
   null whenever a column of its second side is.
2. **Soup.** Every conjunct of the region goes in one list, with the
   relations it reads. A conjunct every branch of an `OR` has is factored
   out. For each relation an `OR` reads, the `OR` of what each branch says
   of it alone becomes a filter on it, as DuckDB derives them.
3. **Groups.** A group for each subset of the relations. The memo costs
   every split of a group in two, cross joins included.
4. **Rows.** Equalities put columns in *equivalence sets*; each set divides
   a join's rows by its *domain*, the fewest values its columns can take.
   Sets joining a relation to one other divide by no more than either's
   rows, as a composite key does. Any other conjunct keeps half the rows.
5. **Cost.** The rows of all joins, plus 10 for each row a hash table
   builds. Cross joins are taken only if conjuncts can't join a group,
   since the cost leaves out the scans a join's bound lets skip.
6. **Extract.** The cheapest split of each group rebuilds the region. Each
   join takes the conjuncts that read only its sides, one equality per
   equivalence set; the rest go in filters, which placing moves down.

## Key summaries

An inner join's build side publishes a summary of each integer key for the
scan below its probe side, single and composite keys alike: the keys' least
and greatest, and, while they fit a filter of 128 KiB (about a core's L2),
a one-hash Bloom filter of 16 bits a key (about 1/16 false hits). The filter
is built only if it would drop at least half the values in that range, and
a scan stops testing it once a batch shows it keeps more than half: past
that, a test costs more than it saves.

A region of more than 14 relations, or 2^23 splits, is planned greedily
(GOO, Fegaras 1998). One of more than 31 relations keeps its written plan.
