use crate::{DataType, IntegerType};
use jiff::{Span, civil::Date};
use std::fmt;

const UNIX_EPOCH: Date = Date::constant(1970, 1, 1);

pub(crate) fn epoch_days(date: Date) -> i32 {
    (date - UNIX_EPOCH).get_days()
}

pub type ScalarValue = Scalar<String>;
/// A cell borrowed from a query result. Text points into the result's storage.
pub type ScalarRef<'a> = Scalar<&'a str>;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar<S> {
    Null(DataType),
    Boolean(bool),
    F64(f64),
    I32 { units: i32, scale: u8 },
    U32 { units: u32, scale: u8 },
    I64 { units: i64, scale: u8 },
    U64 { units: u64, scale: u8 },
    Date(i32),
    Timestamp(i64),
    Utf8(S),
}

impl<S> Scalar<S> {
    pub fn data_type(&self) -> DataType {
        match self {
            Self::Null(ty) => *ty,
            Self::F64(_) => DataType::Float64,
            Self::Boolean(_) => DataType::Boolean,
            Self::I32 { scale, .. } => DataType::integer(IntegerType::I32, *scale),
            Self::U32 { scale, .. } => DataType::integer(IntegerType::U32, *scale),
            Self::I64 { scale, .. } => DataType::integer(IntegerType::I64, *scale),
            Self::U64 { scale, .. } => DataType::integer(IntegerType::U64, *scale),
            Self::Date(_) => DataType::Date,
            Self::Timestamp(_) => DataType::Timestamp,
            Self::Utf8(_) => DataType::Utf8,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null(_))
    }
}

impl From<ScalarRef<'_>> for ScalarValue {
    fn from(value: ScalarRef<'_>) -> Self {
        match value {
            ScalarRef::Null(ty) => Self::Null(ty),
            ScalarRef::Boolean(v) => Self::Boolean(v),
            ScalarRef::F64(v) => Self::F64(v),
            ScalarRef::I32 { units, scale } => Self::I32 { units, scale },
            ScalarRef::U32 { units, scale } => Self::U32 { units, scale },
            ScalarRef::I64 { units, scale } => Self::I64 { units, scale },
            ScalarRef::U64 { units, scale } => Self::U64 { units, scale },
            ScalarRef::Date(v) => Self::Date(v),
            ScalarRef::Timestamp(v) => Self::Timestamp(v),
            ScalarRef::Utf8(v) => Self::from(v),
        }
    }
}

macro_rules! from_integer {
    ($ty:ty, $variant:ident) => {
        impl From<$ty> for ScalarValue {
            fn from(units: $ty) -> Self {
                Self::$variant { units, scale: 0 }
            }
        }
    };
}

from_integer!(i32, I32);
from_integer!(u32, U32);
from_integer!(i64, I64);
from_integer!(u64, U64);

impl From<bool> for ScalarValue {
    fn from(value: bool) -> Self {
        Self::Boolean(value)
    }
}

impl From<Date> for ScalarValue {
    fn from(date: Date) -> Self {
        Self::Date(epoch_days(date))
    }
}

impl From<String> for ScalarValue {
    fn from(value: String) -> Self {
        Self::Utf8(value)
    }
}

impl From<&str> for ScalarValue {
    fn from(value: &str) -> Self {
        Self::Utf8(value.to_owned())
    }
}

impl<S: AsRef<str>> fmt::Display for Scalar<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (units, scale) = match self {
            Self::Null(_) => return f.write_str("NULL"),
            Self::F64(v) => return v.fmt(f),
            Self::Boolean(v) => return v.fmt(f),
            Self::I32 { units, scale } => (i128::from(*units), *scale),
            Self::U32 { units, scale } => (i128::from(*units), *scale),
            Self::I64 { units, scale } => (i128::from(*units), *scale),
            Self::U64 { units, scale } => (i128::from(*units), *scale),
            Self::Date(days) => {
                let date = Span::new()
                    .try_days(*days)
                    .and_then(|span| UNIX_EPOCH.checked_add(span));

                return match date {
                    Ok(date) => date.fmt(f),
                    Err(_) => days.fmt(f),
                };
            }
            Self::Timestamp(micros) => {
                return match jiff::Timestamp::from_microsecond(*micros) {
                    Ok(timestamp) => timestamp.fmt(f),
                    Err(_) => micros.fmt(f),
                };
            }
            Self::Utf8(text) => return f.write_str(text.as_ref()),
        };

        if scale == 0 {
            return units.fmt(f);
        }

        if units < 0 {
            f.write_str("-")?;
        }

        let digits = units.unsigned_abs().to_string();
        let places = usize::from(scale);

        if places >= digits.len() {
            return write!(f, "0.{digits:0>places$}");
        }

        let (whole, fraction) = digits.split_at(digits.len() - places);

        write!(f, "{whole}.{fraction}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_conversions_preserve_width_and_signedness() {
        for (value, kind, units) in [
            (
                ScalarValue::from(i32::MIN),
                IntegerType::I32,
                i128::from(i32::MIN),
            ),
            (
                ScalarValue::from(u32::MAX),
                IntegerType::U32,
                i128::from(u32::MAX),
            ),
            (
                ScalarValue::from(i64::MIN),
                IntegerType::I64,
                i128::from(i64::MIN),
            ),
            (
                ScalarValue::from(u64::MAX),
                IntegerType::U64,
                i128::from(u64::MAX),
            ),
        ] {
            assert_eq!(value.data_type(), DataType::integer(kind, 0));
            assert_eq!(value.to_string(), units.to_string());
        }
    }

    #[test]
    fn native_values_convert_to_matching_variants() {
        assert_eq!(ScalarValue::from(true), ScalarValue::Boolean(true));

        let text = String::from("café");

        assert_eq!(
            ScalarValue::from(text.as_str()),
            ScalarValue::Utf8(text.clone())
        );
        assert_eq!(ScalarValue::from(text), ScalarValue::Utf8("café".into()));
    }

    #[test]
    fn date_display_preserves_days_outside_the_calendar_range() {
        assert_eq!(ScalarValue::Date(-1).to_string(), "1969-12-31");
        assert_eq!(ScalarValue::Date(0).to_string(), "1970-01-01");

        for days in [i32::MIN, i32::MAX] {
            assert_eq!(ScalarValue::Date(days).to_string(), days.to_string());
        }
    }

    #[test]
    fn decimal_values_are_exact() {
        for (value, kind, scale, text) in [
            (
                ScalarValue::I32 {
                    units: -5,
                    scale: 2,
                },
                IntegerType::I32,
                2,
                "-0.05",
            ),
            (
                ScalarValue::U32 { units: 0, scale: 0 },
                IntegerType::U32,
                0,
                "0",
            ),
            (
                ScalarValue::I64 {
                    units: i64::MIN,
                    scale: 3,
                },
                IntegerType::I64,
                3,
                "-9223372036854775.808",
            ),
            (
                ScalarValue::U64 {
                    units: u64::MAX,
                    scale: 2,
                },
                IntegerType::U64,
                2,
                "184467440737095516.15",
            ),
        ] {
            let ty = DataType::integer(kind, scale);

            assert_eq!(value.data_type(), ty);
            assert_eq!(value.to_string(), text);
            assert_eq!(ScalarValue::Null(ty).data_type(), ty);
        }
    }
}
