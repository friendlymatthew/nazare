use nazare::{Database, gpu::GpuContext, table};

fn main() -> anyhow::Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let mut db = Database::with_gpu(gpu);

    let users = table! {
        id: i32 => [1, 2, 3],
        age: u32 => [21, 22, 23],
        name: utf8 => ["Alice", "Bob", "Charlie"],
        birthday: date => ["2003-05-12", "2002-09-23", "2001-07-04"],
        created_at: timestamp => [
            "2025-01-10T09:00:00Z",
            "2025-02-15T14:30:00Z",
            "2025-03-20T18:45:00Z",
        ],
    };

    db.try_register("users", users)?;

    let out = db.query("SELECT name, birthday, created_at FROM users WHERE id > 1")?;

    let [names, _birthday, _created_at] = out.columns() else {
        panic!("something went wrong here");
    };

    let names = names.to_vec::<&str>()?;

    println!("{names:?}");
    assert_eq!(names, vec!["Bob", "Charlie"]);

    Ok(())
}
