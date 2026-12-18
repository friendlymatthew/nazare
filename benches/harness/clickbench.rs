use anyhow::Result;
use nazare::storage::jsonl;
use nazare::{
    ColumnFormat, DataType, Database, Table,
    gpu::{GpuConfig, GpuContext},
    units::GIB,
};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

pub async fn context(features: wgpu::Features) -> Result<GpuContext> {
    GpuContext::try_new_with_config(GpuConfig {
        required_limits: wgpu::Limits {
            max_storage_buffers_per_shader_stage: 16,
            max_storage_buffer_binding_size: 2 * GIB,
            max_buffer_size: 2 * GIB,
            ..Default::default()
        },
        required_features: features,
        memory_budget: Some(22 * GIB),
        ..Default::default()
    })
    .await
}

pub async fn load_hits(gpu: &GpuContext, paths: &[PathBuf]) -> Result<Table> {
    let u = ColumnFormat::Native(DataType::U32);
    let i = ColumnFormat::Native(DataType::I32);

    Table::from_jsonl_required(
        gpu,
        jsonl::open(paths)?,
        [
            ("CounterID", u.clone()),
            ("RegionID", u.clone()),
            ("OS", u.clone()),
            ("IsRefresh", u.clone()),
            ("IsMobile", u.clone()),
            ("JavaEnable", u.clone()),
            ("ResolutionWidth", i.clone()),
            ("ResolutionHeight", i.clone()),
        ],
    )
    .await
}

pub async fn load_cohort(gpu: &GpuContext, folder: &Path) -> Result<Table> {
    let u = ColumnFormat::Native(DataType::U32);
    let i = ColumnFormat::Native(DataType::I32);

    Table::from_jsonl_required(
        gpu,
        jsonl::reader(folder, "cohort")?,
        [("cid", u.clone()), ("home", u), ("cutoff", i)],
    )
    .await
}

pub async fn load(gpu: &GpuContext, db: &mut Database<'_>, folder: &Path) -> Result<()> {
    let start = Instant::now();
    let hits = load_hits(gpu, &jsonl::paths(folder, "hits")?).await?;

    println!(
        "table hits {} {}",
        hits.row_count(),
        start.elapsed().as_secs_f64()
    );

    db.register_table("hits", hits)?;

    let cohort = load_cohort(gpu, folder).await?;

    println!("table cohort {}", cohort.row_count());
    db.register_table("cohort", cohort)?;

    println!(
        "load {} {}",
        start.elapsed().as_secs_f64(),
        gpu.allocated_bytes()
    );

    Ok(())
}
