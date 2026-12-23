use anyhow::Result;
use nazare::{
    DataType, IntegerType,
    catalog::Catalog,
    execution::prepare,
    gpu::GpuContext,
    storage::{Column, Field, Table},
};
use sqllogictest::{ColumnType, DB, DBOutput, Runner};
use std::io;

struct Connection<'a> {
    gpu: &'a GpuContext,
    catalog: &'a Catalog,
}

// check the declared types even for queries that return no rows
#[derive(Clone, Debug, PartialEq, Eq)]
struct Type(char);

impl ColumnType for Type {
    fn from_char(c: char) -> Option<Self> {
        matches!(c, 'I' | 'N' | 'B' | 'T' | 'R' | 'D').then_some(Self(c))
    }

    fn to_char(&self) -> char {
        self.0
    }
}

impl DB for Connection<'_> {
    type Error = io::Error;
    type ColumnType = Type;

    fn run(&mut self, sql: &str) -> Result<DBOutput<Type>, Self::Error> {
        let result = prepare(self.gpu, self.catalog, sql)
            .and_then(|mut query| query.execute())
            .map_err(io::Error::other)?;
        let mut types = Vec::new();

        for field in result.fields() {
            types.push(match field.data_type {
                DataType::Integer { scale: 0, .. } => Type('I'),
                DataType::Integer { .. } => Type('N'),
                DataType::Float64 => Type('R'),
                DataType::Boolean => Type('B'),
                DataType::Date => Type('D'),
                DataType::Utf8 => Type('T'),
                ty => return Err(io::Error::other(format!("unsupported SLT type {ty:?}"))),
            });
        }

        Ok(DBOutput::Rows {
            types,
            rows: result
                .iter()
                .map(|row| row.iter().map(|v| v.to_string()).collect())
                .collect(),
        })
    }
}

fn orders(gpu: &GpuContext) -> Result<Table> {
    let integer = |name: &str, scale| Field {
        name: name.into(),
        data_type: DataType::integer(IntegerType::I32, scale),
    };

    let quantities = [5, 15, 20, 10, 0, 25, 10, 1, 16, 9];
    let prices = [
        1001i32, 250, 399, 12345, 23456, 45678, 34567, 500, 2000, 1600,
    ];
    let discounts = [0, 4, 5, 5, 6, 7, 7, 8, 10, 50];

    // days since 1970-01-01, including both boundaries of 1994
    let ship_dates = [-1i32, 0, 8765, 8766, 8824, 8917, 9130, 9131, 9132, 11016];
    let ship_date = Field {
        name: "ship_date".into(),
        data_type: DataType::Date,
    };

    let ids: Vec<i32> = (1..=quantities.len() as i32).collect();

    Table::new([
        Column::upload_fixed(gpu, integer("id", 0), &ids)?,
        Column::upload_packed(gpu, integer("quantity", 0), &quantities)?,
        Column::upload_fixed(gpu, integer("extendedprice", 2), &prices)?,
        Column::upload_packed(gpu, integer("discount", 2), &discounts)?,
        Column::upload_fixed(gpu, ship_date, &ship_dates)?,
    ])
}

#[test]
#[ignore = "requires a GPU or software adapter"]
fn slt() -> Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let mut catalog = Catalog::default();
    catalog.register("orders", orders(&gpu)?)?;

    let integer = |name: &str, values: &[i32]| {
        Column::upload_fixed(
            &gpu,
            Field {
                name: name.into(),
                data_type: DataType::integer(IntegerType::I32, 0),
            },
            values,
        )
    };
    for (name, value) in [
        ("safe_square", 46_340),
        ("wide_square", 50_000),
        ("max_int", i32::MAX),
        ("min_int", i32::MIN),
    ] {
        catalog.register(name, Table::new([integer("x", &[value])?])?)?;
    }
    catalog.register(
        "measurements",
        Table::new([
            integer("owner", &[1, 1, 1, 2, 2, 2, 3, 3, 5, 6])?,
            integer("reading", &[25, 25, 25, 75, 75, 76, 99, 100, -5, 126])?,
            integer(
                "amount",
                &[
                    2_000_000_000,
                    2_000_000_000,
                    2_000_000_000,
                    2_000_000_000,
                    2_000_000_000,
                    2_000_000_000,
                    2_000_000_000,
                    2_000_000_000,
                    -1,
                    1,
                ],
            )?,
        ])?,
    )?;

    catalog.register(
        "offers",
        Table::new([
            integer("item", &[1, 1, 2, 2, 3, 3])?,
            integer("vendor", &[1, 2, 1, 2, 1, 2])?,
            integer("stock", &[5, 6, 1, 10, 100, 1])?,
            Column::upload_utf8(
                &gpu,
                "label",
                &["green", "forest green", "forest", "égreen", "gre", "en"],
            )?,
        ])?,
    )?;
    catalog.register(
        "shipments",
        Table::new([
            integer("shipment", &[1, 1, 33, 33])?,
            integer("carrier", &[1, 2, 1, 1])?,
        ])?,
    )?;
    catalog.register(
        "vendors",
        Table::new([
            integer("code", &[1, 2, 3])?,
            Column::upload_utf8(&gpu, "title", &["A", "B", "李"])?,
            Column::upload_utf8(&gpu, "note", &["north", "west", "east"])?,
        ])?,
    )?;
    catalog.register(
        "sales",
        Table::new([
            integer("sku", &[1, 1, 1, 2, 2, 3, 3])?,
            integer("seller", &[1, 1, 2, 1, 2, 2, 2])?,
            integer("day", &[1, 2, 1, 1, 3, 2, 3])?,
            Column::upload_fixed(
                &gpu,
                Field {
                    name: "qty".into(),
                    data_type: DataType::integer(IntegerType::I32, 2),
                },
                &[400i32, 600, 1199, 201, 100, 200, 200],
            )?,
        ])?,
    )?;
    // Non-contiguous prefix matches on both sides of a bitmap word boundary.
    let labels: Vec<_> = (0..35)
        .map(|i| match i {
            0 => "PROMO".to_owned(),
            31 | 32 => format!("PROMO {i}"),
            33 => "promo".to_owned(),
            _ => format!("OTHER {i}"),
        })
        .collect();
    let labels: Vec<_> = labels.iter().map(String::as_str).collect();
    catalog.register(
        "parts",
        Table::new([Column::upload_dictionary(&gpu, "kind", &labels)?])?,
    )?;

    let mut runner = Runner::new(|| async {
        Ok(Connection {
            gpu: &gpu,
            catalog: &catalog,
        })
    });

    runner.with_column_validator(sqllogictest::strict_column_validator);

    // the older aggregate and distinct suites use a separate events fixture
    let mut files = std::fs::read_dir("tests/slt/orders")?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<io::Result<Vec<_>>>()?;

    files.retain(|path| path.extension().is_some_and(|ext| ext == "slt") && path.is_file());
    files.sort();

    anyhow::ensure!(!files.is_empty(), "no orders SLT cases found");

    for path in files {
        runner.run_file(path)?;
    }

    Ok(())
}

#[test]
#[ignore = "requires a GPU or software adapter"]
fn integer_joins_and_limits() -> Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let mut catalog = Catalog::default();
    let integer = |name: &str| Field {
        name: name.into(),
        data_type: DataType::integer(IntegerType::I32, 0),
    };
    catalog.register(
        "customers",
        Table::new([
            Column::upload_fixed(&gpu, integer("id"), &[4i32, -2, 1])?,
            Column::upload_dictionary(&gpu, "segment", &["A", "A", "B"])?,
            Column::upload_packed(
                &gpu,
                Field {
                    name: "packed".into(),
                    data_type: DataType::integer(IntegerType::U64, 0),
                },
                &[77, 88, 99],
            )?,
            Column::upload_fixed(
                &gpu,
                Field {
                    name: "wide".into(),
                    data_type: DataType::integer(IntegerType::I64, 0),
                },
                &[-9_000_000_000i64, 6, 7],
            )?,
        ])?,
    )?;
    catalog.register(
        "sales",
        Table::new([
            Column::upload_packed(&gpu, integer("id"), &[1, 2, 3, 4, 5, 6, 7])?,
            Column::upload_fixed(&gpu, integer("customer"), &[-3i32, -2, 0, 1, 4, 4, 5])?,
        ])?,
    )?;
    catalog.register(
        "items",
        Table::new([
            Column::upload_packed(&gpu, integer("sale"), &[2, 2, 3, 4, 5, 6, 6, 7])?,
            Column::upload_packed(&gpu, integer("price"), &[2, 4, 20, 21, 9, 1, 2, 22])?,
        ])?,
    )?;
    catalog.register(
        "empty_keys",
        Table::new([Column::upload_fixed(&gpu, integer("id"), &[] as &[i32])?])?,
    )?;
    // Membership must neither multiply matching probes nor deduplicate them.
    for sql in [
        "select s.id from sales s where exists (select * from items i where i.sale = s.id and i.price > s.customer)",
        "select i.price from sales s where exists (select * from items i where i.sale = s.id)",
        "select id from sales where exists (select * from items where price > 1)",
    ] {
        assert!(prepare(&gpu, &catalog, sql).is_err(), "{sql}");
    }
    for (sql, expected) in [
        (
            "select s.customer, count(*) from sales s where s.id >= 2 and exists
             (select * from items i where i.sale = s.id and i.price > 1)
             group by s.customer order by s.customer",
            "-2 1\n0 1\n1 1\n4 2\n5 1",
        ),
        (
            "select s.id from sales s where exists
             (select 1 from sales t where s.customer = t.customer and t.id = 6)
             order by s.id",
            "5\n6",
        ),
        (
            "select count(*) from sales s where exists
             (select * from empty_keys e where e.id = s.id)",
            "0",
        ),
        (
            "select s.id, sum(i.price) from items i, customers c join sales s
             on c.id = s.customer and c.segment = 'A'
             where i.sale = s.id group by s.id order by s.id",
            "2 6\n5 9\n6 3",
        ),
        (
            "select s.id, sum(i.price) as revenue from customers c, sales s, items i
          where c.segment = 'A' and c.id = s.customer and i.sale = s.id and i.price > 0
          group by s.id order by revenue desc, s.id limit 2",
            "5 9\n2 6",
        ),
        (
            "select c.segment, s.id from sales s inner join customers c on c.id = s.customer
          order by s.id limit 100",
            "A 2\nB 4\nA 5\nA 6",
        ),
        (
            "select s.id, c.segment from sales s join customers c on c.id = s.customer
             where c.segment = 'A' and s.id > 2 and s.id < 6 and s.customer > 0",
            "5 A",
        ),
        (
            "select count(*) from sales s join customers c on c.id = s.customer
             where s.id > 99 and c.segment <> 'B'",
            "0",
        ),
        (
            "select count(*) from customers c join sales s on c.id = s.customer",
            "4",
        ),
        (
            "select s.id from customers c, sales s where c.id = s.customer and 'missing' = segment",
            "",
        ),
        (
            "select s.id from empty_keys e join sales s on s.customer = e.id",
            "",
        ),
        (
            "select s.id, c.packed, c.wide from customers c join sales s on c.id = s.customer
             where c.segment <> 'B' order by s.id",
            "2 88 6\n5 77 -9000000000\n6 77 -9000000000",
        ),
        (
            "select count(*) from empty_keys e join sales s on e.id=s.id and e.id=s.customer",
            "0",
        ),
        (
            "select s.id from sales s join customers c on c.id=s.customer
             where c.segment not in ('B', 'missing') and s.id in (2, 2, 1+4) order by s.id",
            "2\n5",
        ),
        ("select id from sales order by id desc limit 0", ""),
        ("select id from sales where id < 6 limit 0", ""),
        (
            "select count(*) from (select id from sales order by id desc limit 2) t",
            "2",
        ),
        ("select id from sales limit 2", "1\n2"),
        ("select id from sales where id > 3 limit 2", "4\n5"),
        (
            "select sum(id) from (select id from sales order by id desc limit 2) t",
            "13",
        ),
        (
            "select id + 1 as x from (select id from sales order by id desc limit 2) t",
            "8\n7",
        ),
    ] {
        let mut query = prepare(&gpu, &catalog, sql)?;
        for _ in 0..2 {
            let rows = query.execute()?;
            let actual = rows
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .collect::<Vec<_>>()
                .join("\n");
            assert_eq!(actual, expected, "{sql}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a gpu"]
fn compressed_joins_reject_aliases_and_preserve_original_keys() -> Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let field = || Field {
        name: "id".into(),
        data_type: DataType::integer(IntegerType::I32, 0),
    };
    for (keys, probes, expected) in [
        (
            vec![8, 9, 10, 11, 40, 41, 42, 43],
            vec![0, 8, 9, 12, 16, 32, 40, 41, 41, 44],
            vec![8, 9, 40, 41, 41],
        ),
        (
            vec![-7, -3, 1, 5],
            vec![-11, -7, -6, -3, -1, 0, 1, 2, 5, 9],
            vec![-7, -3, 1, 5],
        ),
        (
            vec![i32::MIN, 0],
            vec![i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX],
            vec![i32::MIN, 0],
        ),
    ] {
        let mut catalog = Catalog::default();
        for (name, values) in [("keys", keys), ("facts", probes)] {
            catalog.register(
                name,
                Table::new([Column::upload_fixed(&gpu, field(), &values)?])?,
            )?;
        }
        let mut query = prepare(
            &gpu,
            &catalog,
            "select k.id, f.id from keys k join facts f on k.id = f.id order by k.id",
        )?;
        let rows = expected
            .into_iter()
            .map(|v| vec![nazare::ScalarValue::from(v); 2])
            .collect::<Vec<_>>();
        assert_eq!(query.execute()?.to_rows(), rows);
    }
    Ok(())
}

#[test]
#[ignore = "requires a GPU or software adapter"]
fn q19_preserves_branch_conditions_and_decimal_bounds() -> Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let mut catalog = Catalog::default();
    let packed = |name: &str, scale, values: &[u32]| {
        Column::upload_packed(
            &gpu,
            Field {
                name: name.into(),
                data_type: DataType::integer(IntegerType::I32, scale),
            },
            values,
        )
    };
    let labels = |name, values: &[&str]| Column::upload_dictionary(&gpu, name, values);

    catalog.register(
        "part",
        Table::new([
            packed("p_partkey", 0, &[1, 2, 3, 4])?,
            labels("p_brand", &["Brand#12", "Brand#23", "Brand#34", "Brand#12"])?,
            labels("p_container", &["SM BOX", "MED BAG", "LG PKG", "MED BAG"])?,
            packed("p_size", 0, &[5, 10, 15, 1])?,
        ])?,
    )?;

    // The first three rows hit the inclusive upper bounds. The others
    // fail on quantity, container, shipping mode, instructions or join key.
    let mut instructions = ["DELIVER IN PERSON"; 8];
    instructions[6] = "NONE";
    catalog.register(
        "lineitem",
        Table::new([
            packed("l_partkey", 0, &[1, 2, 3, 1, 4, 2, 3, 5])?,
            packed(
                "l_quantity",
                2,
                &[1100, 2000, 3000, 1101, 1000, 1000, 2000, 1000],
            )?,
            packed(
                "l_extendedprice",
                2,
                &[100, 200, 300, 400, 500, 600, 700, 800],
            )?,
            packed("l_discount", 2, &[10; 8])?,
            labels(
                "l_shipmode",
                &["AIR", "AIR REG", "AIR", "AIR", "AIR", "SHIP", "AIR", "AIR"],
            )?,
            labels("l_shipinstruct", &instructions)?,
        ])?,
    )?;

    let sql = include_str!("../benches/queries/tpch/q19.sql");
    let mut query = prepare(&gpu, &catalog, sql)?;
    for _ in 0..2 {
        assert_eq!(
            query.execute()?.to_rows(),
            [[nazare::ScalarValue::I64 {
                units: 54000,
                scale: 4
            }]]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a GPU or software adapter"]
fn grouped_text_follows_winning_source_keys() -> Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let mut catalog = Catalog::default();
    let numbers = |name: &str, values: &[i32]| {
        Column::upload_fixed(
            &gpu,
            Field {
                name: name.into(),
                data_type: DataType::integer(IntegerType::I32, 0),
            },
            values,
        )
    };
    catalog.register(
        "customers",
        Table::new([
            numbers("id", &[8, 9, 10, 11, 12, 13, 14, 15])?,
            numbers("non_unique", &[8, 9, 10, 11, 12, 13, 14, 14])?,
            Column::upload_utf8(&gpu, "name", &["Cat", "Z", "Ana", "A", "B", "C", "D", "李"])?,
            Column::upload_utf8(&gpu, "note", &["", "a", "bbb", "b", "c", "d", "e", "café"])?,
        ])?,
    )?;
    catalog.register(
        "sales",
        Table::new([
            numbers("buyer", &[8, 15, 15, 10, 9, 8, 8, 15])?,
            numbers("amount", &[2, 15, 10, 6, 3, 4, 5, 8])?,
        ])?,
    )?;
    let sql = "select name as label, id, sum(amount) as total, note
               from customers, sales where id=buyer
               group by id, note, name order by total desc limit";
    for limit in [0, 1, 2, 5, 8] {
        let mut query = prepare(&gpu, &catalog, &format!("{sql} {limit}"))?;
        for _ in 0..2 {
            let result = query.execute()?;
            let fields: Vec<_> = result.fields().map(|f| f.name.as_str()).collect();
            assert_eq!(fields, ["label", "id", "total", "note"]);
            let rows: Vec<_> = result
                .iter()
                .map(|r| {
                    r.iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join("|")
                })
                .collect();
            assert_eq!(
                rows,
                &["李|15|33|café", "Cat|8|11|", "Ana|10|6|bbb", "Z|9|3|a"][..limit.min(4)]
            );
        }
    }
    let invalid = "select non_unique, name, count(*) as n from customers
                   group by non_unique, name order by n limit 1";
    assert!(prepare(&gpu, &catalog, invalid).is_err());
    Ok(())
}

#[test]
#[ignore = "requires a GPU or software adapter"]
fn having_compares_wide_decimal_products_exactly() -> Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let mut catalog = Catalog::default();
    let column = |name: &str, scale, values: &[i32]| {
        Column::upload_fixed(
            &gpu,
            Field {
                name: name.into(),
                data_type: DataType::integer(IntegerType::I32, scale),
            },
            values,
        )
    };
    // Sums for groups 1 and 2 differ by one stored unit above 2^53.
    // Scaling by 10,000 also takes the comparison past the 64-bit range.
    catalog.register(
        "totals",
        Table::new([
            column("k", 0, &[1, 2, 2, 3, 4])?,
            column("x", 2, &[2_000_000_000, 2_000_000_000, 1, 200_000, 200_000])?,
            column(
                "y",
                0,
                &[
                    2_000_000_000,
                    2_000_000_000,
                    1,
                    2_000_000_000,
                    2_000_000_001,
                ],
            )?,
        ])?,
    )?;
    for (factor, expected) in [("1", vec![2]), ("0.0001000000", vec![1, 2, 4])] {
        let sql = format!(
            "select k from totals group by k having sum(x*y) >
            (select sum(x*y) * {factor} from totals where k=1) order by k"
        );
        let mut query = prepare(&gpu, &catalog, &sql)?;
        for _ in 0..2 {
            let result = query.execute()?;
            assert_eq!(result.fields().len(), 1);
            assert_eq!(
                result.to_rows(),
                expected
                    .iter()
                    .map(|&k| vec![nazare::ScalarValue::from(k)])
                    .collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a GPU or software adapter"]
fn checked_arithmetic_observes_live_rows_on_every_execution() -> Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let mut catalog = Catalog::default();
    let field = |kind| Field {
        name: "x".into(),
        data_type: DataType::integer(kind, 0),
    };
    let signed = Column::upload_fixed(
        &gpu,
        field(IntegerType::I32),
        &[i32::MIN, -46_340, 46_340, i32::MAX],
    )?;
    let unsigned = Column::upload_fixed(&gpu, field(IntegerType::U32), &[0, 65_535, u32::MAX])?;
    catalog.register("s", Table::new([signed])?)?;
    catalog.register("u", Table::new([unsigned])?)?;

    for sql in [
        "select sum(x*x) from s where x > 0",
        "select sum(x+1) from s where x > 0",
        "select sum(x-1) from s where x < 0",
        "select sum(x / -1) from s where x < 0",
        "select sum(x*x) from u where x > 0",
        "select sum(x+1) from u where x > 0",
        "select sum(x-1) from u where x = 0",
    ] {
        let mut query = prepare(&gpu, &catalog, sql)?;
        for _ in 0..2 {
            let error = query.execute().expect_err("expected runtime overflow");
            assert!(error.to_string().contains("overflow"), "{sql}: {error}");
        }
    }
    for (sql, expected) in [
        (
            "select sum(x*x), sum(x+1), sum(x-1), sum(x / -1) from s where x >= -46340 and x <= 46340",
            ["4294791200", "2", "-2", "0"],
        ),
        (
            "select x*x as square, x+1 as inc, x-1 as dec, x as orig from u where x = 65535",
            ["4294836225", "65536", "65534", "65535"],
        ),
    ] {
        let mut query = prepare(&gpu, &catalog, sql)?;
        for _ in 0..2 {
            let rows = query.execute()?;
            assert_eq!(rows.len(), 1);
            assert_eq!(
                rows.row(0)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }
    Ok(())
}
