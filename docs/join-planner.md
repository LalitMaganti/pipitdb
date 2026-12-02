# Join planner

The join planner chooses how a region of inner joins, and the filters above
them, is joined, wherever the query wrote each condition. It is a small
memo, after Graefe's Cascades and Columbia, in `join_planner.rs`. It rests
on five principles.

1. **A region is everything that can be reordered soundly.** A region is a
   maximal tree of inner joins and the filters above them; its leaves,
   scans or subtrees the planner can't look into, are the *relations*. Two
   joins join it only when that keeps the rows the same:
   - a left join, when a conjunct above is null whenever a column of its
     second side is, so the NULL rows it adds are dropped anyway;
   - a mark join of `x IN (query)`, when only a bare conjunct of the filter
     above reads its mark, nothing above reads it, and it joins on a column
     unique in its query, so it adds no duplicates.
2. **Every condition goes in one soup.** Each conjunct of the region is
   listed once with the relations it reads, whichever join or filter wrote
   it. A conjunct every branch of an `OR` has is factored out, and for each
   relation an `OR` reads, the `OR` of what each branch says of it alone is
   added as a filter on it, as DuckDB derives them.
3. **Rows come from equivalence sets.** Equalities put columns in
   equivalence sets. A join divides its rows by each set's *domain*, the
   fewest values its columns can take by their bounds and rows. A join of
   one relation to one other can't divide by more than either's rows, as a
   composite key can't be more distinct than the rows that hold it. Any
   other conjunct keeps half the rows, the conventional guess where there
   is no estimate.
4. **Cost is rows touched.** A plan costs the rows of all its joins, plus
   10 for each row a hash table builds, as measured by
   `crates/pipitdb-bench/build_cost.py`. A cross join is taken only if no
   conjunct can join a group, since the cost leaves out the scans a join's
   bound lets skip.
5. **Search exhaustively while it's cheap.** The memo has a group for each
   subset of the relations and costs every split of each in two. Splits
   grow as 3^n, so past 5 million, about 50 ms of planning, the region is
   planned greedily instead (GOO, Fegaras 1998). One of more than 31
   relations, a bit each, keeps its written plan.

The cheapest split of each group rebuilds the region. Each join takes the
conjuncts that read both its sides and nothing else, one equality per
equivalence set. The planner places nothing else: the rest go in one filter
above the region, and `place_filters`, which places every filter in the
plan, sinks them to their relations.

## Expressions

A projection after a join sees batches that keep few of their rows. It
gathers the kept rows first when that's less work: gathering copies each
column read at every kept row and each result back at every row, while not
gathering runs every step at each dropped row.

A predicate on a dictionary column tests each entry once, not each row.
`substring(x, 1, n) IN (...)` is rewritten as `LIKE` prefix tests so that
it is such a predicate.

## Key summaries

An inner join's build side publishes a summary of each integer key for the
scan below its probe side, single and composite keys alike: the keys' least
and greatest, and, while they fit a filter of 128 KiB (about a core's L2),
a one-hash Bloom filter of 16 bits a key (about 1/16 false hits). The filter
is built only if it would drop at least half the values in that range, and
a scan stops testing it once a batch shows it keeps more than half: past
that, a test costs more than it saves.
