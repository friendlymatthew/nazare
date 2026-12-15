pub const BASE: [(u32, &str); 7] = [
    (1, include_str!("q1.sql")),
    (3, include_str!("q3.sql")),
    (4, include_str!("q4.sql")),
    (10, include_str!("q10.sql")),
    (12, include_str!("q12.sql")),
    (6, include_str!("q6.sql")),
    (14, include_str!("q14.sql")),
];

pub const EXTENDED: [(u32, &str); 3] = [
    (5, include_str!("q5.sql")),
    (7, include_str!("q7.sql")),
    (9, include_str!("q9.sql")),
];

pub const CONDITIONAL: [(u32, &str); 2] =
    [(8, include_str!("q8.sql")), (19, include_str!("q19.sql"))];

pub const GROUPED: [(u32, &str); 2] =
    [(15, include_str!("q15.sql")), (18, include_str!("q18.sql"))];

pub const OUTER: [(u32, &str); 1] = [(13, include_str!("q13.sql"))];

pub const CORRELATED: [(u32, &str); 3] = [
    (2, include_str!("q2.sql")),
    (17, include_str!("q17.sql")),
    (20, include_str!("q20.sql")),
];

pub const REMAINING: [(u32, &str); 3] = [
    (11, include_str!("q11.sql")),
    (21, include_str!("q21.sql")),
    (22, include_str!("q22.sql")),
];

pub const DISTINCT: [(u32, &str); 1] = [(16, include_str!("q16.sql"))];
