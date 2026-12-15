use super::{lineitem, queries::tpch as sql};
use anyhow::{Context, Result};
use nazare::storage::jsonl;
use nazare::{
    ColumnFormat, DataType, Database, JsonField, Table,
    gpu::{GpuConfig, GpuContext},
    units::{GIB, MIB},
};
use std::fs;
use std::{path::Path, time::Instant};

pub async fn context(folder: &Path, features: wgpu::Features) -> Result<GpuContext> {
    // The GPU dictionary also stores offsets and padded label lengths.
    // Large inputs such as SF30 exceed the usual 1.5 GiB storage binding.
    let binding = match fs::metadata(folder.join("o_comment.txt")) {
        Ok(file) if file.len() > GIB => 3 * GIB,
        Ok(_) => 1536 * MIB,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 512 * MIB,
        Err(e) => return Err(e.into()),
    };

    GpuContext::try_new_with_config(GpuConfig {
        required_limits: wgpu::Limits {
            max_storage_buffers_per_shader_stage: 16,
            max_storage_buffer_binding_size: binding,
            max_buffer_size: binding,
            ..Default::default()
        },
        required_features: features,
        memory_budget: Some(22 * GIB),
        ..Default::default()
    })
    .await
}

pub async fn load(
    gpu: &GpuContext,
    db: &mut Database<'_>,
    folder: &Path,
) -> Result<Vec<(u32, &'static str)>> {
    let outer = folder.join("o_comment.txt").exists();
    let start = Instant::now();

    let dict = |field: &str, width: Option<u8>| -> Result<JsonField> {
        let labels = fs::read_to_string(folder.join(format!("{field}.txt")))?
            .lines()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let ty = ColumnFormat::SharedDictionary(labels.into());

        Ok(if let Some(width) = width {
            ty.packed(width)
        } else {
            ty.into()
        })
    };

    let grouped = folder.join("s_name.txt").exists();
    let extended = folder.join("partsupp000.jsonl").exists();

    let mut additional = Vec::new();
    let mut nation_extra = Vec::new();
    let mut part_extra = Vec::new();
    let mut line_extra = Vec::new();
    let mut supplier_extra = Vec::new();

    let distinct = folder.join("s_comment.txt").exists();
    if distinct {
        supplier_extra.push(("s_comment", dict("s_comment", None)?));
    }

    let correlated = folder.join("p_mfgr.txt").exists();
    if correlated {
        part_extra.push(("p_mfgr", dict("p_mfgr", Some(4))?));
        supplier_extra.push(("s_acctbal", ColumnFormat::SignedScaled(2).into()));
    }

    let mut order_extra = Vec::new();
    let all = folder.join("o_orderstatus.txt").exists();
    if all {
        order_extra.push(("o_orderstatus", dict("o_orderstatus", Some(2))?));
    }

    if outer {
        order_extra.push(("o_comment", dict("o_comment", None)?));
    }

    if grouped {
        for name in ["s_name", "s_address", "s_phone"] {
            supplier_extra.push((name, dict(name, None)?));
        }

        order_extra.push(("o_totalprice", ColumnFormat::Scaled(2).into()));
    }

    if extended {
        let key = || JsonField::from(ColumnFormat::Native(DataType::U32));

        additional.push((
            "supplier",
            Table::from_jsonl_required(
                gpu,
                jsonl::reader(folder, "supplier")?,
                [("s_suppkey", key()), ("s_nationkey", key())]
                    .into_iter()
                    .chain(supplier_extra),
            )
            .await
            .context("ingesting supplier")?,
        ));

        additional.push((
            "partsupp",
            Table::from_jsonl_required(
                gpu,
                jsonl::reader(folder, "partsupp")?,
                [
                    ("ps_suppkey", key()),
                    ("ps_partkey", key()),
                    ("ps_supplycost", ColumnFormat::SignedScaled(2).into()),
                ]
                .into_iter()
                .chain(correlated.then(|| ("ps_availqty", key()))),
            )
            .await
            .context("ingesting partsupp")?,
        ));

        additional.push((
            "region",
            Table::from_jsonl_required(
                gpu,
                jsonl::reader(folder, "region")?,
                [("r_regionkey", key()), ("r_name", dict("r_name", Some(4))?)],
            )
            .await
            .context("ingesting region")?,
        ));

        nation_extra.push(("n_regionkey", key()));
        part_extra.push(("p_name", dict("p_name", None)?));
        line_extra.push(("l_suppkey", key()));
    }

    let conditional = folder.join("p_brand.txt").exists();
    if conditional {
        part_extra.extend([
            ("p_brand", dict("p_brand", Some(8))?),
            ("p_container", dict("p_container", Some(8))?),
            ("p_size", ColumnFormat::Native(DataType::U32).packed(8)),
        ]);

        line_extra.push(("l_shipinstruct", dict("l_shipinstruct", Some(4))?));
    }

    let nation = Table::from_jsonl_required(
        gpu,
        jsonl::reader(folder, "nation")?,
        [
            ("n_nationkey", ColumnFormat::Native(DataType::U32).into()),
            ("n_name", dict("n_name", Some(8))?),
        ]
        .into_iter()
        .chain(nation_extra),
    )
    .await
    .context("ingesting nation")?;

    let customer = Table::from_jsonl_required(
        gpu,
        jsonl::reader(folder, "customer")?,
        [
            (
                "c_custkey",
                JsonField::from(ColumnFormat::Native(DataType::U32)),
            ),
            ("c_mktsegment", dict("segments", Some(8))?),
            ("c_nationkey", ColumnFormat::Native(DataType::U32).into()),
            ("c_name", dict("c_name", None)?),
            ("c_address", dict("c_address", None)?),
            ("c_phone", dict("c_phone", None)?),
            ("c_comment", dict("c_comment", None)?),
            ("c_acctbal", ColumnFormat::SignedScaled(2).into()),
        ],
    )
    .await
    .context("ingesting customer")?;

    let orders = Table::from_jsonl_required(
        gpu,
        jsonl::reader(folder, "orders")?,
        [
            (
                "o_orderkey",
                JsonField::from(ColumnFormat::Native(DataType::U32)),
            ),
            ("o_orderpriority", dict("o_orderpriority", Some(4))?),
            ("o_custkey", ColumnFormat::Native(DataType::U32).into()),
            (
                "o_orderdate",
                ColumnFormat::Native(DataType::Date).packed(16),
            ),
            (
                "o_shippriority",
                ColumnFormat::Native(DataType::U32).packed(8),
            ),
        ]
        .into_iter()
        .chain(order_extra),
    )
    .await
    .context("ingesting orders")?;

    let part = Table::from_jsonl_required(
        gpu,
        jsonl::reader(folder, "part")?,
        [
            (
                "p_partkey",
                JsonField::from(ColumnFormat::Native(DataType::U32)),
            ),
            ("p_type", dict("types", Some(8))?),
        ]
        .into_iter()
        .chain(part_extra),
    )
    .await
    .context("ingesting part")?;

    let fields = ["l_orderkey", "l_partkey"]
        .map(|name| (name, JsonField::from(ColumnFormat::Native(DataType::U32))));

    let fact = Table::from_jsonl_required(
        gpu,
        jsonl::reader(folder, "lineitem")?,
        fields
            .into_iter()
            .chain(line_extra)
            .chain(lineitem::columns(true))
            .chain([
                ("l_shipmode", dict("l_shipmode", Some(4))?),
                (
                    "l_commitdate",
                    ColumnFormat::Native(DataType::Date).packed(16),
                ),
                (
                    "l_receiptdate",
                    ColumnFormat::Native(DataType::Date).packed(16),
                ),
            ])
            .collect::<Vec<_>>(),
    )
    .await
    .context("ingesting lineitem")?;

    println!(
        "load {} {}",
        start.elapsed().as_secs_f64(),
        gpu.allocated_bytes()
    );

    for (name, table) in [
        ("nation", nation),
        ("customer", customer),
        ("orders", orders),
        ("part", part),
        ("lineitem", fact),
    ]
    .into_iter()
    .chain(additional)
    {
        println!(
            "table {name} {} {}",
            table.row_count(),
            table.batches().len()
        );

        db.register_table(name, table)?;
    }

    Ok(sql::BASE
        .into_iter()
        .chain(sql::EXTENDED.into_iter().filter(|_| extended))
        .chain(sql::CONDITIONAL.into_iter().filter(|_| conditional))
        .chain(sql::GROUPED.into_iter().filter(|_| grouped))
        .chain(sql::OUTER.into_iter().filter(|_| outer))
        .chain(sql::CORRELATED.into_iter().filter(|_| correlated))
        .chain(sql::REMAINING.into_iter().filter(|_| all))
        .chain(sql::DISTINCT.into_iter().filter(|_| distinct))
        .collect())
}
