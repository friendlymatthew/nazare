pub const COMPATIBILITY: &str = include_str!("compatibility.sql");

pub fn analytical() -> impl Iterator<Item = (u32, &'static str)> {
    include_str!("analytical.sql")
        .lines()
        .filter(|sql| !sql.trim().is_empty())
        .enumerate()
        .map(|(i, sql)| (i as u32 + 1, sql))
}
