# Join planner

The join planner chooses how a region of inner joins, and the filters above
them, is joined, wherever the query wrote each condition. It is a small
memo, after Graefe's Cascades and Columbia, in `join_planner.rs`. It rests
on five principles.

1. **A region is everything that can be reordered soundly.** A region is a
   maximal tree of inner joins and the filters above them; its leaves,
   scans or subtrees the planner can't look into, are the *relations*. A
   join may be planned as inner when the rows it adds, or marks, can't
   reach the output:
   - a left join, when a conjunct above is null whenever a column of its
     second side is;
   - a mark join of `x IN (query)` on a column unique in its query, when
     only bare conjuncts of the filter above read its mark.
2. **Every condition goes in one soup.** Each conjunct of the region is
   listed once with the relations it reads, whichever join or filter wrote
   it. A conjunct every branch of an `OR` has is factored out, and for each
   relation an `OR` reads, the `OR` of what each branch says of it alone is
   added as a filter on it, as DuckDB derives them. A conjunct of one
   relation is copied to each relation whose columns an equality of the
   soup makes equal to the ones it reads, as Postgres's equivalence classes
   copy `c = constant`. Equalities hold only where their sides are equal and
   not null, so the copy keeps every row they do if it reads its columns
   only by comparisons, `IN`, `AND` and `OR`, which give equal values equal
   answers; the soup holds only inner joins' conjuncts, so a left join's
   nulls never reach one. The copy is placed, not only counted: it drops
   rows before they're joined or built.
3. **One answer to "how many distinct values?"** `Estimate::distinct`
   gives a column's distinct values: all its relation's most rows if it's
   a key, else as many as its bounds hold, else twice the log of the most
   rows, Perfetto's guess. Filters scale rows, not values, so it is never
   more than the rows expected after them. Every estimate reads it, so
   filters and joins can't disagree:
   - `c = constant` keeps 1/distinct(c) of the rows, and `c IN` k values
     k/distinct(c); a range on a column with bounds keeps the share of
     them it covers; any other conjunct keeps half, the conventional guess.
   - A join keeps 1/max(distinct(a), distinct(b)) of the product of its
     sides' rows for each equivalence set it joins on `a = b`.
   - An aggregate makes as many rows as the product of its keys' distinct
     values, but no more than its input's.

   - An `OR` keeps the sum of its branches' rows, up to all of them.

   Each conjunct counts once, where it's placed: a conjunct of one relation
   in that relation's rows, written, derived or copied. An `OR` that derived
   filters keeps every row at its join, since they already count it. Known
   shares, from keys and bounds, are independent, as System R assumes: they
   multiply. Guessed ones don't compound: on one relation only the most
   selective guess applies. A guess says nothing of how a table's columns
   correlate, and multiplying guesses underestimates, which is what hurts
   plans most (Leis et al., 2015).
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
above the region, and `optimize` reruns `place_filters` to sink them to
their relations and `prune_columns` to drop what the new order no longer
reads. That rerun is part of planning, not a cleanup.
