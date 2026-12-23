use super::QueryResult;
use crate::{DataType, ScalarRef};
use std::{borrow::Cow, fmt};
use unicode_width::UnicodeWidthStr;

// Keep each row on one line, including when a text value contains terminal controls.
fn text(value: &str) -> Cow<'_, str> {
    if !value.chars().any(char::is_control) {
        return Cow::Borrowed(value);
    }
    let mut escaped = String::new();
    for c in value.chars() {
        if c.is_control() {
            escaped.extend(c.escape_debug());
        } else {
            escaped.push(c);
        }
    }
    Cow::Owned(escaped)
}

fn cell(value: ScalarRef<'_>) -> Cow<'_, str> {
    match value {
        ScalarRef::Utf8(value) => text(value),
        _ => Cow::Owned(value.to_string()),
    }
}

impl fmt::Display for QueryResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.columns().is_empty() {
            return f.write_str("(no columns)");
        }

        // Measure first so we can print aligned rows without buffering the entire result.
        let headers: Vec<_> = self.fields().map(|field| text(&field.name)).collect();
        let mut widths: Vec<_> = headers.iter().map(|name| name.width()).collect();
        for (width, column) in widths.iter_mut().zip(self.columns()) {
            for value in column.iter() {
                *width = (*width).max(cell(value).width());
            }
        }

        let border = |f: &mut fmt::Formatter<'_>, left, middle, right| {
            for (i, width) in widths.iter().enumerate() {
                let joint = if i == 0 { left } else { middle };
                write!(f, "{joint}{}", "─".repeat(width + 2))?;
            }
            write!(f, "{right}")
        };

        border(f, '┌', '┬', '┐')?;
        write!(f, "\n│")?;
        for (name, width) in headers.iter().zip(&widths) {
            let pad = width - name.width();
            write!(f, " {name}{:pad$} │", "")?;
        }
        writeln!(f)?;
        if !self.is_empty() {
            border(f, '├', '┼', '┤')?;
            writeln!(f)?;
        }
        for row in self {
            f.write_str("│")?;
            for ((field, width), value) in self.fields().zip(&widths).zip(row.iter()) {
                let value = cell(value);
                let pad = width - value.width();
                if matches!(
                    field.data_type,
                    DataType::Integer { .. } | DataType::Float64
                ) {
                    write!(f, " {:pad$}{value} │", "")?;
                } else {
                    write!(f, " {value}{:pad$} │", "")?;
                }
            }
            writeln!(f)?;
        }
        border(f, '└', '┴', '┘')
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ScalarValue,
        execution::{ColumnData, ResultColumn},
        field,
    };

    #[test]
    fn aligns_unicode_text_numbers_and_nulls() {
        let result = QueryResult {
            row_count: 2,
            columns: vec![
                ResultColumn {
                    field: field!(name: utf8).into(),
                    data: ColumnData::Utf8 {
                        offsets: vec![0, 6, 9],
                        values: "東京a\nb".into(),
                    },
                    nulls: vec![],
                },
                ResultColumn {
                    field: field!(price:i32,2).into(),
                    data: ColumnData::I32(vec![-1234, 0]),
                    nulls: vec![2],
                },
            ],
        };
        insta::assert_debug_snapshot!(format_args!("{result}"), @r"
        ┌──────┬────────┐
        │ name │ price  │
        ├──────┼────────┤
        │ 東京 │ -12.34 │
        │ a\nb │   NULL │
        └──────┴────────┘
        ");
    }

    #[test]
    fn displays_dates_and_utc_microseconds() {
        let result = QueryResult {
            row_count: 1,
            columns: vec![
                ResultColumn {
                    field: field!(day:date).into(),
                    data: ColumnData::I32(vec![-1]),
                    nulls: vec![],
                },
                ResultColumn {
                    field: field!(time:timestamp).into(),
                    data: ColumnData::I64(vec![-1]),
                    nulls: vec![],
                },
            ],
        };
        insta::assert_debug_snapshot!(format_args!("{result}"), @r"
        ┌────────────┬─────────────────────────────┐
        │ day        │ time                        │
        ├────────────┼─────────────────────────────┤
        │ 1969-12-31 │ 1969-12-31T23:59:59.999999Z │
        └────────────┴─────────────────────────────┘
        ");
        insta::assert_debug_snapshot!(format_args!("{}", ScalarValue::Timestamp(i64::MAX)), @"9223372036854775807");
    }

    #[test]
    fn empty_results_keep_the_header() {
        let result = QueryResult {
            row_count: 0,
            columns: vec![ResultColumn {
                field: field!(id:i32).into(),
                data: ColumnData::I32(vec![]),
                nulls: vec![],
            }],
        };
        insta::assert_debug_snapshot!(format_args!("{result}"), @r"
        ┌────┐
        │ id │
        └────┘
        ");
    }
}
