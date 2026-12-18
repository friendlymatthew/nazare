use anyhow::Result;
use nazare::{
    DataType, IntegerType,
    catalog::Catalog,
    execution::prepare,
    gpu::GpuContext,
    storage::{Column, Field, Table},
};
use sqllogictest::{ColumnType, DB, DBOutput, Runner};
use std::io;

struct Connection<'a> {
    gpu: &'a GpuContext,
    catalog: &'a Catalog,
}

// check the declared types even for queries that return no rows
#[derive(Clone, Debug, PartialEq, Eq)]
struct Type(char);

impl ColumnType for Type {
    fn from_char(c: char) -> Option<Self> {
        matches!(c, 'I' | 'N' | 'B' | 'T' | 'R' | 'D').then_some(Self(c))
    }

    fn to_char(&self) -> char {
        self.0
    }
}

impl DB for Connection<'_> {
    type Error = io::Error;
    type ColumnType = Type;

    fn run(&mut self, sql: &str) -> Result<DBOutput<Type>, Self::Error> {
        let result = prepare(self.gpu, self.catalog, sql)
            .and_then(|mut query| query.execute())
            .map_err(io::Error::other)?;
        let mut types = Vec::new();

        for field in &result.fields {
            types.push(match field.data_type {
                DataType::Integer { scale: 0, .. } => Type('I'),
                DataType::Integer { .. } => Type('N'),
                DataType::Float64 => Type('R'),
                DataType::Boolean => Type('B'),
                DataType::Date => Type('D'),
                DataType::Utf8 => Type('T'),
                ty => return Err(io::Error::other(format!("unsupported SLT type {ty:?}"))),
            });
        }

        Ok(DBOutput::Rows {
            types,
            rows: result
                .rows
                .iter()
                .map(|row| row.iter().map(ToString::to_string).collect())
                .collect(),
        })
    }
}

fn orders(gpu: &GpuContext) -> Result<Table> {
    let integer = |name: &str, scale| Field {
        name: name.into(),
        data_type: DataType::integer(IntegerType::I32, scale),
    };

    let quantities = [5, 15, 20, 10, 0, 25, 10, 1, 16, 9];
    let prices = [
        1001i32, 250, 399, 12345, 23456, 45678, 34567, 500, 2000, 1600,
    ];
    let discounts = [0, 4, 5, 5, 6, 7, 7, 8, 10, 50];

    // days since 1970-01-01, including both boundaries of 1994
    let ship_dates = [-1i32, 0, 8765, 8766, 8824, 8917, 9130, 9131, 9132, 11016];
    let ship_date = Field {
        name: "ship_date".into(),
        data_type: DataType::Date,
    };

    let ids: Vec<i32> = (1..=quantities.len() as i32).collect();

    Table::new([
        Column::upload_fixed(gpu, integer("id", 0), &ids)?,
        Column::upload_packed(gpu, integer("quantity", 0), &quantities)?,
        Column::upload_fixed(gpu, integer("extendedprice", 2), &prices)?,
        Column::upload_packed(gpu, integer("discount", 2), &discounts)?,
        Column::upload_fixed(gpu, ship_date, &ship_dates)?,
    ])
}

#[test]
#[ignore = "requires a GPU or software adapter"]
fn slt() -> Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let mut catalog = Catalog::default();
    catalog.register("orders", orders(&gpu)?)?;

    let mut runner = Runner::new(|| async {
        Ok(Connection {
            gpu: &gpu,
            catalog: &catalog,
        })
    });

    runner.with_column_validator(sqllogictest::strict_column_validator);

    // the older aggregate and distinct suites use a separate events fixture
    let mut files = std::fs::read_dir("tests/slt/orders")?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<io::Result<Vec<_>>>()?;

    files.retain(|path| path.extension().is_some_and(|ext| ext == "slt") && path.is_file());
    files.sort();

    anyhow::ensure!(!files.is_empty(), "no orders SLT cases found");

    for path in files {
        runner.run_file(path)?;
    }

    Ok(())
}
