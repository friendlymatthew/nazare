// Compiled in each disposable checkout by result_compare.py.
use anyhow::{Result, ensure};
use nazare::{
    Database, ScalarValue, field,
    storage::{Column, Dictionary, Table},
};
use std::{hint::black_box, sync::Arc, sync::atomic::Ordering, time::Instant};

const LABELS: [&str; 4] = ["Amsterdam", "Tokyo", "São Paulo", "London"];

fn main() -> Result<()> {
    let samples: usize = std::env::args().nth(1).unwrap().parse()?;
    let mut db = Database::try_new()?;
    for n in [1_000_000usize, 5_000_000, 10_000_000] {
        let name = format!("data_{n}");
        let gpu = db.gpu();
        let ids: Vec<i32> = (0..n as i32).collect();
        let mut columns = vec![
            Column::upload_fixed(gpu, field!(id:i32), &ids)?,
            Column::upload_fixed(
                gpu,
                field!(x:i32),
                &ids.iter().map(|v| v * 3 - 17).collect::<Vec<_>>(),
            )?,
            Column::upload_fixed(
                gpu,
                field!(y:i32),
                &ids.iter().map(|v| -v).collect::<Vec<_>>(),
            )?,
        ];
        let mut cases = vec![("dense", "id, x, y", "")];
        if n == 1_000_000 {
            let codes: Vec<u32> = (0..n as u32).map(|i| i % 4).collect();
            columns.push(Column::upload_packed(gpu, field!(code:u32), &codes)?);
            columns.push(Column::upload_utf8(
                gpu,
                "label",
                &codes
                    .iter()
                    .map(|&c| LABELS[c as usize])
                    .collect::<Vec<_>>(),
            )?);
            let dict = Dictionary::new(LABELS.map(String::from).to_vec())?;
            columns.push(Column::upload_codes(gpu, "city", &codes, Arc::new(dict))?);
            cases.extend([
                ("single", "id", ""),
                ("packed", "id, code", ""),
                ("utf8", "id, label", ""),
                ("dictionary", "id, city", ""),
                ("aggregate", "SUM(x)", ""),
            ]);
        }
        if n == 5_000_000 {
            cases.push(("filtered", "id, x, y", " WHERE id >= 2500000"));
        }
        db.try_register(&name, Table::new(columns)?)?;
        db.gpu().wait_for_uploads()?;
        for (case, projection, predicate) in cases {
            let sql = format!("SELECT {projection} FROM {name}{predicate}");
            let mut q = db.prepare(&sql)?;
            let count = match case {
                "aggregate" => 1,
                "filtered" => n / 2,
                _ => n,
            };
            // Verify every warmup cell against generated input, outside the measurement.
            {
                let result = q.execute()?;
                verify(&result, case, n, count)?;
            }
            drop(black_box(q.execute()?));
            for sample in 0..samples {
                nazare::DECODE_NS.store(0, Ordering::Relaxed);
                let start = Instant::now();
                let out = black_box(q.execute()?);
                let elapsed = start.elapsed().as_nanos();
                let decode = nazare::DECODE_NS.load(Ordering::Relaxed);
                ensure!(decode != 0 && decode as u128 <= elapsed);
                let start = Instant::now();
                drop(out);
                let destroy = start.elapsed().as_nanos();
                println!("{case},{n},{count},{sample},{elapsed},{decode},{destroy}");
            }
        }
    }
    Ok(())
}

fn verify(
    result: &nazare::execution::QueryResult,
    case: &str,
    n: usize,
    count: usize,
) -> Result<()> {
    #[cfg(feature = "rows")]
    let rows = result.rows.iter();
    #[cfg(feature = "columns")]
    let rows = result.iter();
    ensure!(rows.len() == count);
    for (i, values) in rows.enumerate() {
        #[cfg(feature = "rows")]
        let mut row = values.iter().cloned();
        #[cfg(feature = "columns")]
        let mut row = values.iter().map(ScalarValue::from);
        if case == "aggregate" {
            let n = n as i64;
            ensure!(row.next() == Some(ScalarValue::from(3 * n * (n - 1) / 2 - 17 * n)));
        } else {
            let id = (i + n - count) as i32;
            ensure!(row.next() == Some(ScalarValue::from(id)));
            match case {
                "single" => {}
                "packed" => ensure!(row.next() == Some(ScalarValue::from(id as u32 % 4))),
                "utf8" | "dictionary" => {
                    ensure!(row.next() == Some(ScalarValue::from(LABELS[id as usize % 4])))
                }
                _ => {
                    ensure!(row.next() == Some(ScalarValue::from(id * 3 - 17)));
                    ensure!(row.next() == Some(ScalarValue::from(-id)));
                }
            }
        }
        ensure!(row.next().is_none());
    }
    Ok(())
}
