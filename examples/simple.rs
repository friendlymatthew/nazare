use nazare::{Database, gpu::GpuContext, table};

fn main() -> anyhow::Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let mut db = Database::with_gpu(gpu);

    let users = table! {
        id: i32 => [1, 2, 3],
        age: u32 => [21, 22, 23],
        name: utf8 => ["Alice", "Bob", "Charlie"],
    };
    db.try_register("users", users)?;

    let result = db.query("SELECT name FROM users WHERE id > 1")?;
    for row in result.rows {
        println!("{}", row[0]);
    }

    Ok(())
}
