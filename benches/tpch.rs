use anyhow::{Result, ensure};
use nazare::Database;

pub mod harness;

use harness::tpch;

fn main() -> Result<()> {
    harness::run("tpch", |c, paired| {
        let folder = harness::folder("NAZARE_TPCH", "data/tpch/sf1/ordered")?;
        ensure!(
            folder.join("manifest.json").is_file(),
            "expected a TPC-H dataset from scripts/generate_tpch.py"
        );

        let gpu = pollster::block_on(tpch::context(&folder, wgpu::Features::SHADER_INT64))?;
        let mut db = Database::new(&gpu)?;

        let mut queries = pollster::block_on(tpch::load(&gpu, &mut db, &folder))?;
        queries.sort_by_key(|&(q, _)| q);

        ensure!(
            queries.iter().map(|x| x.0).eq(1..=22),
            "expected all 22 TPC-H queries"
        );

        harness::measure(c, "tpch", paired, &folder, &db, &queries)
    })
}
