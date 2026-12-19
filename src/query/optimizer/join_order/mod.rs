use super::{equality::Equalities, selectivity};
use crate::{
    DataType, IntegerType,
    catalog::Catalog,
    query::{
        expr::{BinaryOp, Expr},
        logical::{ColumnId, JoinKey, LogicalPlan},
    },
    storage::Column,
};
use std::collections::{BTreeMap, BTreeSet};

/// A filtered scan. Estimates guide ordering only. The physical planner
/// independently proves uniqueness and sizes buffers from exact capacities.
struct Input<'a> {
    plan: &'a LogicalPlan,
    columns: BTreeMap<ColumnId, &'a Column>,
    rows: f64,
}

impl Input<'_> {
    fn unique_keys(&self) -> impl Iterator<Item = ColumnId> + '_ {
        self.columns
            .iter()
            .filter_map(|(&id, c)| c.unique.then_some(id))
    }
}

#[derive(Default)]
struct Graph<'a> {
    inputs: Vec<Input<'a>>,
    keys: Vec<&'a JoinKey>,
    residuals: Vec<&'a Expr>,
    classes: Equalities,
}

impl<'a> Graph<'a> {
    // Only flatten normalized inner joins of filtered base tables. A projection,
    // limit or aggregate inside either operand is a boundary.
    fn collect(&mut self, mut node: &'a LogicalPlan, catalog: &'a Catalog) -> Option<()> {
        if let LogicalPlan::InnerJoin {
            left,
            right,
            keys,
            predicates,
            ..
        } = node
        {
            self.collect(left, catalog)?;
            self.collect(right, catalog)?;
            for key in keys {
                let Expr::Binary { left, right, .. } = &key.predicate else {
                    return None;
                };
                if left.data_type() != right.data_type()
                    || !matches!(
                        left.data_type(),
                        DataType::Integer {
                            kind: IntegerType::I32 | IntegerType::U32,
                            scale: 0
                        }
                    )
                {
                    return None;
                }
                self.classes.connect(key.left, key.right);
                self.keys.push(key);
            }
            self.residuals.extend(predicates);
            return Some(());
        }
        let plan = node;
        let mut filters = vec![];
        while let LogicalPlan::Filter { input, predicate } = node {
            filters.push(predicate);
            node = input;
        }
        let LogicalPlan::Scan { table, columns, .. } = node else {
            return None;
        };
        let table = catalog.table_by_id(*table)?;
        let columns = columns
            .iter()
            .map(|c| Some((c.output.id, table.columns().get(c.source_index)?)))
            .collect::<Option<_>>()?;
        let rows = selectivity::estimate(table.row_count(), &columns, &filters)?;
        self.inputs.push(Input {
            plan,
            columns,
            rows,
        });
        Some(())
    }

    fn start(&self, i: usize) -> Prefix {
        let input = &self.inputs[i];
        Prefix {
            order: vec![i],
            edges: vec![],
            unique: input.unique_keys().collect(),
            rows: input.rows,
            cost: 0.,
        }
    }

    fn extend(&self, prefix: &Prefix, i: usize) -> Option<Prefix> {
        let next = &self.inputs[i];
        let mut best: Option<Edge> = None;
        for &j in &prefix.order {
            for (&a, left) in &self.inputs[j].columns {
                for (&b, right) in &next.columns {
                    if !self.classes.equivalent(a, b) {
                        continue;
                    }
                    let unique_left = prefix.unique.contains(&a);
                    // A unique key's original cardinality is its domain size.
                    // Assume uniform matches within the surviving fraction.
                    let domain = match (unique_left, right.unique) {
                        (true, true) => left.row_count().max(right.row_count()),
                        (true, false) => left.row_count(),
                        (false, true) => right.row_count(),
                        (false, false) => continue,
                    };
                    let rows = prefix.rows * next.rows / domain.max(1) as f64;
                    if best.as_ref().is_none_or(|old| rows < old.rows) {
                        best = Some(Edge {
                            left: a,
                            right: b,
                            rows,
                        });
                    }
                }
            }
        }
        let Edge { left, right, rows } = best?;
        let mut joined = prefix.clone();
        joined.order.push(i);
        joined.edges.push((left, right));
        // A row can repeat only if its partner's key is non-unique.
        if !next.columns[&right].unique {
            joined.unique.clear();
        }
        if prefix.unique.contains(&left) {
            joined.unique.extend(next.unique_keys());
        }
        // Charge for reading both inputs and writing the estimated payload.
        let width: usize = joined
            .order
            .iter()
            .map(|&i| self.inputs[i].columns.len())
            .sum();
        joined.cost += prefix.rows + next.rows + rows * width as f64;
        joined.rows = rows;
        Some(joined)
    }

    fn candidates<'g>(&'g self, prefix: &'g Prefix) -> impl Iterator<Item = Prefix> + 'g {
        (0..self.inputs.len())
            .filter(|i| !prefix.order.contains(i))
            .filter_map(|i| self.extend(prefix, i))
    }

    fn choose(&self) -> Option<Prefix> {
        let n = self.inputs.len();
        if n < 3 {
            return None;
        }
        let first = (0..n).min_by(|&a, &b| self.inputs[a].rows.total_cmp(&self.inputs[b].rows))?;
        let mut prefix = self.start(first);
        while prefix.order.len() < n {
            // Look ahead one edge so a small dimension that forces a large
            // fact scan next doesn't crowd out a more selective path.
            let mut best = None;
            for step in self.candidates(&prefix) {
                let score = if step.order.len() == n {
                    step.cost
                } else {
                    let Some(cost) = self
                        .candidates(&step)
                        .map(|p| p.cost)
                        .min_by(f64::total_cmp)
                    else {
                        continue;
                    };
                    cost
                };
                if best.as_ref().is_none_or(|(old, _)| score < *old) {
                    best = Some((score, step));
                }
            }
            prefix = best?.1;
        }
        if prefix.order.iter().copied().eq(0..n) {
            return None;
        }
        let written = (1..n).try_fold(self.start(0), |p, i| self.extend(&p, i));
        if written.is_some_and(|p| p.cost <= prefix.cost) {
            return None;
        }
        Some(prefix)
    }

    fn rebuild(&self, prefix: Prefix, outputs: &[ColumnId]) -> LogicalPlan {
        let mut enforced = Equalities::default();
        let mut order = prefix.order.into_iter();
        let first = &self.inputs[order.next().unwrap()];
        let mut tree = first.plan.clone();
        let mut columns = first.columns.keys().copied().collect::<Vec<_>>();

        for ((a, b), i) in prefix.edges.into_iter().zip(order) {
            let next = &self.inputs[i];
            let data_type = next.columns[&b].field().data_type;
            let column = |id| Expr::Column { id, data_type };
            enforced.connect(a, b);
            let predicate = Expr::binary(column(a), BinaryOp::Equal, column(b), DataType::Boolean);
            columns.extend(next.columns.keys().copied());
            tree = LogicalPlan::InnerJoin {
                left: Box::new(tree),
                right: Box::new(next.plan.clone()),
                keys: vec![JoinKey {
                    left: a,
                    right: b,
                    predicate,
                }],
                predicates: vec![],
                columns: columns.clone(),
            };
        }
        let LogicalPlan::InnerJoin {
            predicates,
            columns,
            ..
        } = &mut tree
        else {
            unreachable!()
        };
        // Preserve a spanning set for each original class, plus every
        // non-key condition. Normalization routes them to the earliest join.
        for key in &self.keys {
            if enforced.connect(key.left, key.right) {
                predicates.push(key.predicate.clone());
            }
        }
        predicates.extend(self.residuals.iter().copied().cloned());
        *columns = outputs.to_vec();
        super::optimizer(tree)
    }
}

struct Edge {
    left: ColumnId,
    right: ColumnId,
    rows: f64,
}

#[derive(Clone)]
struct Prefix {
    order: Vec<usize>,
    edges: Vec<(ColumnId, ColumnId)>,
    unique: BTreeSet<ColumnId>,
    rows: f64,
    cost: f64,
}

fn join_root(plan: &mut LogicalPlan) -> Option<&mut LogicalPlan> {
    let mut node = plan;
    loop {
        match node {
            LogicalPlan::InnerJoin { .. } => return Some(node),
            LogicalPlan::Scan { .. } => return None,
            LogicalPlan::Filter { input, .. }
            | LogicalPlan::OrderBy { input, .. }
            | LogicalPlan::Limit { input, .. }
            | LogicalPlan::Projection { input, .. }
            | LogicalPlan::Aggregate { input, .. } => node = input,
        }
    }
}

/// Propose an alternative for a normalized plan. The physical planner still
/// checks real lookup domains, storage limits and the final join strategy.
pub fn reorder_joins(plan: &LogicalPlan, catalog: &Catalog) -> Option<LogicalPlan> {
    let mut alternative = plan.clone();
    let root = join_root(&mut alternative)?;
    let LogicalPlan::InnerJoin { columns, .. } = &*root else {
        unreachable!()
    };
    let mut graph = Graph::default();
    graph.collect(root, catalog)?;
    let order = graph.choose()?;
    *root = graph.rebuild(order, columns);
    Some(alternative)
}

#[cfg(test)]
mod tests;
