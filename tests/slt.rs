use anyhow::Result;
use nazare::{DataType, Database, Table, gpu::GpuContext};
use sqllogictest::{DB, DBOutput, DefaultColumnType, Runner};
use std::io;

struct Connection<'a>(&'a Database<'a>);

impl DB for Connection<'_> {
    type Error = io::Error;
    type ColumnType = DefaultColumnType;

    fn run(&mut self, sql: &str) -> Result<DBOutput<Self::ColumnType>, Self::Error> {
        let result = pollster::block_on(self.0.sql(sql)).map_err(io::Error::other)?;
        // the query result exposes column names and values, but no declared types
        Ok(DBOutput::Rows {
            types: vec![DefaultColumnType::Any; result.columns.len()],
            rows: result
                .rows
                .iter()
                .map(|row| row.iter().map(ToString::to_string).collect())
                .collect(),
        })
    }
}

#[test]
fn slt() -> Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let mut db = Database::new(&gpu)?;

    let fields = [("g", DataType::U32), ("id", DataType::U32)];
    let mut events = Table::new(fields)?;
    // both (1, 5) and (2, null) repeat across batches
    for data in [
        r#"{"g":1,"id":5}
{"g":1,"id":null}
{"g":2,"id":null}"#,
        r#"{"g":1,"id":5}
{"g":2,"id":null}
{"g":1,"id":7}
{"g":900,"id":8}"#,
    ] {
        let batch = pollster::block_on(Table::from_jsonl(&gpu, data.as_bytes(), fields))?;
        events.push(batch.batches()[0].clone())?;
    }

    db.register_table("events", events)?;

    let mut runner = Runner::new(|| async { Ok(Connection(&db)) });
    runner.with_column_validator(sqllogictest::strict_column_validator);

    let mut files = std::fs::read_dir("tests/slt")?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<io::Result<Vec<_>>>()?;

    files.retain(|path| path.extension().is_some_and(|ext| ext == "slt") && path.is_file());
    files.sort();

    anyhow::ensure!(!files.is_empty(), "no .slt files found in tests/slt");

    for path in files {
        println!("running {}", path.display());
        runner.run_file(path)?;
    }

    Ok(())
}
