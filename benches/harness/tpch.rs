use anyhow::Result;
use nazare::{
    DataType, IntegerType,
    catalog::Catalog,
    gpu::GpuContext,
    storage::{Column, Field, Table},
};
use tpchgen::{dates::TPCHDate, decimal::TPCHDecimal, generators::*};

pub fn load<'a>(
    gpu: &GpuContext,
    scale: f64,
    queries: impl Iterator<Item = &'a str>,
) -> Result<Catalog> {
    // The checked-in TPC-H statements explicitly name their input columns.
    // Skip unrelated vectors before generation, especially at large scales.
    let fields: std::collections::HashSet<_> = queries
        .flat_map(|sql| sql.split(|c: char| !c.is_ascii_alphanumeric() && c != '_'))
        .collect();
    let mut catalog = Catalog::default();

    // Split each generated row into columns in one pass, one table at a time.
    macro_rules! table {
        ($name:literal, $generator:ident, $($field:ident $(.$convert:ident())? => $upload:ident),+ $(,)?) => {{
            $(let mut $field = fields.contains(stringify!($field)).then(Vec::new);)+
            if [$($field.is_some()),+].contains(&true) {
                for row in $generator::new(scale, 1, 1).iter() {
                    $(if let Some(values) = &mut $field {
                        values.push(row.$field $(.$convert())?);
                    })+
                }
                let mut columns = Vec::new();
                $(if let Some(values) = $field {
                    columns.push($upload(gpu, stringify!($field), values)?);
                })+
                catalog.register($name, Table::new(columns)?)?;
            }
        }};
    }

    table!("region", RegionGenerator,
        r_regionkey => integer,
        r_name => dictionary,
    );
    table!("nation", NationGenerator,
        n_nationkey => integer,
        n_name => dictionary,
        n_regionkey => integer,
    );
    table!("supplier", SupplierGenerator,
        s_suppkey => integer,
        s_name.to_string() => text,
        s_address.to_string() => text,
        s_nationkey => integer,
        s_phone.to_string() => text,
        s_acctbal => decimal,
        s_comment => text,
    );
    table!("customer", CustomerGenerator,
        c_custkey => integer,
        c_name.to_string() => text,
        c_address.to_string() => text,
        c_nationkey => integer,
        c_phone.to_string() => text,
        c_acctbal => decimal,
        c_mktsegment => dictionary,
        c_comment => text,
    );
    table!("part", PartGenerator,
        p_partkey => integer,
        p_name.to_string() => text,
        p_mfgr.to_string() => dictionary,
        p_brand.to_string() => dictionary,
        p_type => dictionary,
        p_size => integer,
        p_container => dictionary,
    );
    table!("partsupp", PartSuppGenerator,
        ps_partkey => integer,
        ps_suppkey => integer,
        ps_availqty => integer,
        ps_supplycost => decimal,
    );
    table!("orders", OrderGenerator,
        o_orderkey => integer,
        o_custkey => integer,
        o_orderstatus.as_str() => dictionary,
        o_totalprice => decimal,
        o_orderdate => date,
        o_orderpriority => dictionary,
        o_shippriority => integer,
        o_comment => text,
    );
    table!("lineitem", LineItemGenerator,
        l_orderkey => integer,
        l_partkey => integer,
        l_suppkey => integer,
        l_quantity => quantity,
        l_extendedprice => decimal,
        l_discount => decimal,
        l_tax => decimal,
        l_returnflag => dictionary,
        l_linestatus => dictionary,
        l_shipdate => date,
        l_commitdate => date,
        l_receiptdate => date,
        l_shipinstruct => dictionary,
        l_shipmode => dictionary,
    );

    Ok(catalog)
}

fn integer(gpu: &GpuContext, name: &str, values: Vec<impl Into<i64>>) -> Result<Column> {
    number(gpu, name, 0, values.into_iter().map(Into::into))
}

fn decimal(gpu: &GpuContext, name: &str, values: Vec<TPCHDecimal>) -> Result<Column> {
    number(
        gpu,
        name,
        2,
        values.into_iter().map(TPCHDecimal::into_inner),
    )
}

// tpchgen generates whole quantities for the TPC-H decimal column.
fn quantity(gpu: &GpuContext, name: &str, values: Vec<i64>) -> Result<Column> {
    number(gpu, name, 2, values.into_iter().map(|qty| qty * 100))
}

fn number(
    gpu: &GpuContext,
    name: &str,
    scale: u8,
    units: impl Iterator<Item = i64>,
) -> Result<Column> {
    let field = Field {
        name: name.into(),
        data_type: DataType::integer(IntegerType::I32, scale),
    };

    let values = units.map(i32::try_from).collect::<Result<Vec<_>, _>>()?;

    if values.iter().all(|&v| u16::try_from(v).is_ok()) {
        Column::upload_packed(gpu, field, bytemuck::cast_slice(&values))
    } else {
        Column::upload_fixed(gpu, field, &values)
    }
}

fn date(gpu: &GpuContext, name: &str, values: Vec<TPCHDate>) -> Result<Column> {
    let field = Field {
        name: name.into(),
        data_type: DataType::Date,
    };

    let days = values
        .iter()
        .map(|d| u32::try_from(d.to_unix_epoch()))
        .collect::<Result<Vec<_>, _>>()?;

    Column::upload_packed(gpu, field, &days)
}

fn dictionary(gpu: &GpuContext, name: &str, values: Vec<impl AsRef<str>>) -> Result<Column> {
    let labels: Vec<_> = values.iter().map(AsRef::as_ref).collect();
    Column::upload_dictionary(gpu, name, &labels)
}

fn text(gpu: &GpuContext, name: &str, values: Vec<impl AsRef<str>>) -> Result<Column> {
    let strings: Vec<_> = values.iter().map(AsRef::as_ref).collect();
    Column::upload_utf8(gpu, name, &strings)
}
