# Join planner

The join planner chooses how a region of inner joins, and the filters above
them, is joined, wherever the query wrote each condition. It is a small
memo, after Graefe's Cascades and Columbia, in `join_planner.rs`.

## Memo

1. **Region.** The optimizer finds each maximal tree of inner joins, with
   or without conditions, and the filters above any of them. Its leaves,
   scans or subtrees the planner can't look into, are the *relations*.
   Filters on one relation have already been placed below it.
   A mark join, as `x IN (query)` makes, is of the region when its mark is
   only a bare conjunct of the filter right above it, where null and false
   both drop a row, and it joins on one equality with a column unique in
   its query. Each row then pairs with one row at most, so it's an inner
   join: its query is one relation, and the mark's conjunct is dropped.
   A left join is an inner join of the region when a filter or inner join
   above it has a conjunct that is null whenever a column of its second
   side is: a comparison of columns, constants and arithmetic. Its rows
   with no match would be dropped anyway.
2. **Soup.** Every conjunct of the region's joins and filters goes into
   one list, each with the relations it reads. A conjunct that every
   branch of an `OR` has, the same in structure, is factored out as a
   conjunct of its own and taken out of each branch; a branch left empty
   drops the `OR`. For each relation an `OR` of two or more reads, the
   `OR` of what each branch says of that relation alone is implied, and
   becomes a filter on it, as DuckDB derives them.
3. **Groups.** The memo holds a group for each subset of the relations: all
   the ways of joining them. Commuting and associating joins, cross joins
   included, reaches every split of a group in two, so the memo costs each
   split directly rather than applying the rules one at a time.
4. **Rows.** A group's rows count every conjunct applied within it.
   Equalities put columns in *equivalence sets*; each set divides by the
   larger of its two sides' distinct values, once per join, as Leis et al.
   and DuckDB estimate. A relation's distinct values are no more than its
   rows or bounds; a group's are the fewer of its sides', narrowed by the
   share of each relation's values another set keeps, so filtering `d1`
   narrows the dates of a `d2` joined to it by week. Two or
   more sets joining a relation to one other divide by no more than the
   rows either can have, as a composite key does. Any other conjunct keeps
   half the rows.
5. **Cost.** A plan costs the rows of all its joins, plus 10 for each row
   of each join's smaller side, the hash table it builds, plus each row
   its larger side probes. A join by one equality probes only the share
   of the probe column's bounds that the build column's bounds span.
   A group takes a cross join only if conjuncts can't join its relations:
   the cost leaves out the probe side's scan, which a join's bound lets
   skip row groups, so a cross join of small relations looks cheaper than
   it runs.
6. **Extract.** The cheapest split of each group rebuilds the region. Each
   join takes the conjuncts that read both its sides and no other relation,
   but only one equality of each equivalence set.
   Conjuncts of one relation go in a filter above, which placing filters
   then moves down.

## Bounds

A region of more than 14 relations, or one whose search would cost more
than 2^23 splits, is planned greedily instead (GOO, Fegaras 1998): with
the same estimates, it joins the two groups whose join makes the fewest
rows, preferring groups a conjunct joins, until one is left. A region of
more than 31 relations, or whose conjuncts read a column of no relation,
keeps the plan as written.
