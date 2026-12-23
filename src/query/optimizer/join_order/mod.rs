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
            distinct_right: false,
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
        let mut pairs = BTreeMap::new();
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
                        (false, false) => {
                            pairs.entry(b).or_insert(a);
                            continue;
                        }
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
        // When neither column is unique a two-column hash lookup can
        // still connect the inputs. The GPU checks the full build key.
        let mut edges = Vec::new();
        let Edge { left, right, rows } = if let Some(edge) = best {
            edge
        } else {
            let mut keys = pairs.into_iter();
            let (right, left) = keys.next()?;
            let (b, a) = keys.find(|(b, _)| !self.classes.equivalent(*b, right))?;
            edges.push((a, b));
            Edge {
                left,
                right,
                rows: prefix.rows.max(next.rows),
            }
        };
        let mut joined = prefix.clone();
        joined.order.push(i);
        edges.push((left, right));
        joined.edges.push(edges);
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

        for (edge, i) in prefix.edges.into_iter().zip(order) {
            let next = &self.inputs[i];
            let keys = edge
                .into_iter()
                .map(|(a, b)| {
                    let data_type = next.columns[&b].field().data_type;
                    let column = |id| Expr::Column { id, data_type };
                    enforced.connect(a, b);
                    let predicate =
                        Expr::binary(column(a), BinaryOp::Equal, column(b), DataType::Boolean);
                    JoinKey {
                        left: a,
                        right: b,
                        predicate,
                    }
                })
                .collect();
            columns.extend(next.columns.keys().copied());
            tree = LogicalPlan::InnerJoin {
                distinct_right: false,
                left: Box::new(tree),
                right: Box::new(next.plan.clone()),
                keys,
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
    edges: Vec<Vec<(ColumnId, ColumnId)>>,
    unique: BTreeSet<ColumnId>,
    rows: f64,
    cost: f64,
}

fn join_root(plan: &mut LogicalPlan) -> Option<&mut LogicalPlan> {
    let mut node = plan;
    loop {
        match node {
            LogicalPlan::InnerJoin { .. } => return Some(node),
            LogicalPlan::WithInputs { body, .. } => node = body,
            LogicalPlan::Cte { .. } | LogicalPlan::Scan { .. } => return None,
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
    reorder_tree(&mut alternative, catalog)?;
    Some(alternative)
}

fn reorder_tree(plan: &mut LogicalPlan, catalog: &Catalog) -> Option<()> {
    let root = join_root(plan)?;
    // A grouped lookup is a boundary. Order the joins on either side
    // independently without moving predicates through the aggregate.
    if let LogicalPlan::InnerJoin { left, right, .. } = root
        && matches!(right.as_ref(), LogicalPlan::Aggregate { .. })
    {
        let outer = reorder_tree(left, catalog);
        let inner = reorder_tree(right, catalog);
        return outer.or(inner);
    }
    let LogicalPlan::InnerJoin { columns, .. } = &*root else {
        unreachable!()
    };
    let mut graph = Graph::default();
    graph.collect(root, catalog)?;
    let order = graph.choose()?;
    *root = graph.rebuild(order, columns);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ScalarValue,
        execution::prepare,
        gpu::GpuContext,
        query::{
            binder::Binder,
            optimizer::optimizer,
            physical::{
                JoinStrategy::{Direct, Ordered},
                Output, PhysicalPlanner,
            },
        },
        storage::{Field, Table},
    };
    use anyhow::Result;
    use sqlparser::{dialect::GenericDialect, parser::Parser};

    fn bind(catalog: &Catalog, sql: &str) -> Result<LogicalPlan> {
        let stmt = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        Ok(optimizer(Binder::new(catalog).try_bind(&stmt)?))
    }

    fn int(gpu: &GpuContext, name: &str, values: &[i32]) -> Result<Column> {
        Column::upload_fixed(
            gpu,
            Field {
                name: name.into(),
                data_type: DataType::integer(IntegerType::I32, 0),
            },
            values,
        )
    }

    #[test]
    fn equivalence_merges_disjoint_chains_and_detects_cycles() {
        let [a, b, c, d, e] = [1, 2, 3, 4, 5].map(ColumnId::test);
        let mut classes = Equalities::default();
        assert!(classes.connect(d, c));
        assert!(classes.connect(b, a));
        assert!(!classes.equivalent(a, d));
        assert!(classes.connect(d, b));
        assert!(classes.equivalent(a, c));
        assert!(!classes.connect(c, a));
        assert!(!classes.equivalent(a, e));
    }

    #[test]
    fn paired_alternatives_filter_each_alias_and_retain_the_pair_check() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        catalog.register(
            "dim",
            Table::new([
                int(&gpu, "id", &[1, 2, 3, 4])?,
                Column::upload_dictionary(&gpu, "label", &["a", "b", "c", "d"])?,
            ])?,
        )?;
        catalog.register(
            "facts",
            Table::new([
                int(&gpu, "x", &[1, 2, 1, 1, 3])?,
                int(&gpu, "y", &[1, 1, 2, 2, 4])?,
            ])?,
        )?;
        let mut plan = bind(
            &catalog,
            "select x, y from facts, dim a, dim b
            where x=a.id and y=b.id and
            ((a.label='a' and b.label='b') or (a.label='b' and b.label='a'))",
        )?;
        // Force a different tree even when both orders cost the same.
        let root = join_root(&mut plan).unwrap();
        let mut original = Graph::default();
        original.collect(root, &catalog).unwrap();
        let step = original.extend(&original.start(1), 0).unwrap();
        let order = original.extend(&step, 2).unwrap();
        let LogicalPlan::InnerJoin { columns, .. } = &*root else {
            unreachable!()
        };
        let mut reordered = original.rebuild(order, columns);
        for plan in [&mut plan, &mut reordered] {
            let mut graph = Graph::default();
            graph.collect(join_root(plan).unwrap(), &catalog).unwrap();
            assert_eq!(
                graph.inputs.iter().filter(|input| input.rows == 2.).count(),
                2
            );
            assert_eq!(graph.residuals.len(), 1);
        }
        Ok(())
    }

    #[test]
    fn region_filter_reaches_customer_through_supplier_equality() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let col = |name, values: &[i32]| int(&gpu, name, values);
        catalog.register(
            "region",
            Table::new([
                col("r_regionkey", &[1, 2])?,
                Column::upload_dictionary(&gpu, "r_name", &["ASIA", "EUROPE"])?,
            ])?,
        )?;
        catalog.register(
            "nation",
            Table::new([
                col("n_nationkey", &[1, 2, 3, 4])?,
                col("n_regionkey", &[1, 1, 2, 2])?,
                Column::upload_dictionary(&gpu, "n_name", &["a", "b", "c", "d"])?,
            ])?,
        )?;
        catalog.register(
            "customer",
            Table::new([
                col("c_custkey", &(1..=16).collect::<Vec<_>>())?,
                col("c_nationkey", &[1, 2, 3, 4].repeat(4))?,
            ])?,
        )?;
        catalog.register(
            "orders",
            Table::new([
                col("o_orderkey", &(1..=64).collect::<Vec<_>>())?,
                col("o_custkey", &(1..=16).cycle().take(64).collect::<Vec<_>>())?,
                Column::upload_fixed(
                    &gpu,
                    Field {
                        name: "o_orderdate".into(),
                        data_type: DataType::Date,
                    },
                    &[8000i32, 9000, 9500, 10000].repeat(16),
                )?,
            ])?,
        )?;
        catalog.register(
            "lineitem",
            Table::new([
                col(
                    "l_orderkey",
                    &(1..=64).flat_map(|id| [id; 4]).collect::<Vec<_>>(),
                )?,
                col("l_suppkey", &[1, 2, 3, 4].repeat(64))?,
                col("l_extendedprice", &[10; 256])?,
                col("l_discount", &[0; 256])?,
            ])?,
        )?;
        catalog.register(
            "supplier",
            Table::new([
                col("s_suppkey", &(1..=8).collect::<Vec<_>>())?,
                col("s_nationkey", &[1, 2, 3, 4].repeat(2))?,
            ])?,
        )?;

        let logical = bind(
            &catalog,
            include_str!("../../../../benches/queries/tpch/q5.sql"),
        )?;
        let mut reordered = reorder_joins(&logical, &catalog).expect("lower cost order");
        let mut graph = Graph::default();
        graph
            .collect(join_root(&mut reordered).unwrap(), &catalog)
            .unwrap();
        let names = graph
            .inputs
            .iter()
            .map(|input| {
                let mut node = input.plan;
                while let LogicalPlan::Filter { input, .. } = node {
                    node = input;
                }
                let LogicalPlan::Scan { qualifier, .. } = node else {
                    unreachable!()
                };
                qualifier.as_str()
            })
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            [
                "region", "nation", "customer", "orders", "lineitem", "supplier"
            ]
        );
        assert_eq!(graph.keys.len(), 6);
        assert_eq!(graph.inputs[0].rows, 1.);
        assert!((graph.inputs[3].rows - 64. * 365. / 2001.).abs() < 1e-9);
        assert!(reorder_joins(&reordered, &catalog).is_none());

        let mut limits = gpu.limits();
        limits.max_storage_bindings = 16;
        let plan = PhysicalPlanner::new(&catalog)
            .with_limits(limits)
            .plan(&reordered)?;
        plan.validate()?;
        let strategies = plan
            .pipelines
            .iter()
            .filter_map(|p| match &p.output {
                Output::Join(join) | Output::DirectJoinAggregate { join, .. } => {
                    Some(join.strategy)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        // Only lineitem has an ordered probe and a selective build.
        assert_eq!(strategies, [Direct, Direct, Direct, Ordered, Direct]);
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn sparse_inferred_lookup_falls_back_to_the_written_order() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let sparse = [i32::MIN, 0, i32::MAX];
        catalog.register(
            "a",
            Table::new([int(&gpu, "fk", &[1; 64])?, int(&gpu, "cid", &[1; 64])?])?,
        )?;
        catalog.register(
            "b",
            Table::new([
                int(&gpu, "id", &[1, 2, 3, 4, 5, 6])?,
                int(&gpu, "k", &sparse.repeat(2))?,
            ])?,
        )?;
        catalog.register(
            "c",
            Table::new([int(&gpu, "id", &[1, 2, 3])?, int(&gpu, "k", &sparse)?])?,
        )?;
        let sql = "select count(*) from a,b,c where a.fk=b.id and a.cid=c.id and b.k=c.k";
        let logical = bind(&catalog, sql)?;
        let alternative = reorder_joins(&logical, &catalog).unwrap();
        let error = PhysicalPlanner::new(&catalog)
            .plan(&alternative)
            .unwrap_err();
        assert!(format!("{error:#}").contains("sparse"));
        assert_eq!(
            prepare(&gpu, &catalog, sql)?.execute()?.to_rows(),
            [[ScalarValue::from(64u64)]]
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn reordered_aliases_keep_cross_input_predicates_and_output_order() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        catalog.register("dim", Table::new([int(&gpu, "id", &[1, 2, 3, 4])?])?)?;
        catalog.register(
            "facts",
            Table::new([
                int(&gpu, "x", &[1, 2, 3, 4, 1, 1, 1, 5])?,
                int(&gpu, "y", &[2, 1, 2, 1, 1, 2, 3, 2])?,
            ])?,
        )?;
        let sql = "select b.id, a.id from facts f
               join dim a on a.id=f.x
               join dim b on b.id=f.y and a.id<b.id where 2>=b.id";
        let logical = bind(&catalog, sql)?;
        let alternative = reorder_joins(&logical, &catalog).unwrap();
        let physical = PhysicalPlanner::new(&catalog).plan(&alternative)?;
        let compiled = crate::compiler::compile(&physical, gpu.limits())?;
        let rows = crate::execution::PreparedQuery::new(&gpu, compiled)?
            .execute()?
            .to_rows();
        let expected = vec![vec![ScalarValue::from(2i32), ScalarValue::from(1i32)]; 2];
        assert_eq!(rows, expected);

        // An unsupported filter estimate leaves the existing plan in place.
        let unknown = bind(&catalog, &sql.replace("2>=b.id", "b.id<>3"))?;
        assert!(reorder_joins(&unknown, &catalog).is_none());
        Ok(())
    }
}
