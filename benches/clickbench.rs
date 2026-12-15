use anyhow::Result;
use nazare::Database;

pub mod harness;

use harness::clickbench;

fn main() -> Result<()> {
    harness::run("clickbench", |c, paired| {
        let folder = harness::folder("NAZARE_HITS", "data/clickbench")?;

        let gpu = pollster::block_on(clickbench::context(wgpu::Features::SHADER_INT64))?;
        let mut db = Database::new(&gpu)?;

        pollster::block_on(clickbench::load(&gpu, &mut db, &folder))?;

        let queries = harness::queries::clickbench::analytical().collect::<Vec<_>>();

        harness::measure(c, "clickbench", paired, &folder, &db, &queries)
    })
}
