// a very simple example

use nazare::{
    catalog::Catalog,
    execution::prepare,
    field,
    gpu::GpuContext,
    storage::{Column, Table},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = pollster::block_on(GpuContext::try_new())?;

    let catalog = {
        let mut c = Catalog::default();

        let table = Table::new([
            Column::upload_fixed(&gpu, field!(id: i32), &[1, 2, 3])?,
            Column::upload_packed(&gpu, field!(age: u32), &[21, 22, 23])?,
            Column::upload_utf8(&gpu, "name", &["Alice", "Bob", "Charlie"])?,
        ])?;

        c.register("users", table)?;
        c
    };

    let mut q = prepare(&gpu, &catalog, "select name from users where id > 1")?;

    let out = q.execute()?;

    dbg!(&out);

    Ok(())
}
