use crate::{DataType, IntegerType};
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum ScalarValue {
    Null(DataType),
    Boolean(bool),
    I32 { units: i32, scale: u8 },
    U32 { units: u32, scale: u8 },
    I64 { units: i64, scale: u8 },
    U64 { units: u64, scale: u8 },
    // F32(f32),
    // F64(f64),
    Date(i32),
    Timestamp(i64),
    Utf8(String),
}

impl ScalarValue {
    pub fn data_type(&self) -> DataType {
        match self {
            Self::Null(ty) => *ty,
            Self::Boolean(_) => DataType::Boolean,
            Self::I32 { scale, .. } => DataType::integer(IntegerType::I32, *scale),
            Self::U32 { scale, .. } => DataType::integer(IntegerType::U32, *scale),
            Self::I64 { scale, .. } => DataType::integer(IntegerType::I64, *scale),
            Self::U64 { scale, .. } => DataType::integer(IntegerType::U64, *scale),
            // Self::F32(_) => DataType::F32,
            // Self::F64(_) => DataType::F64,
            Self::Date(_) => DataType::Date,
            Self::Timestamp(_) => DataType::Timestamp,
            Self::Utf8(_) => DataType::Utf8,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null(_))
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

// impl From<f32> for ScalarValue {
//     fn from(value: f32) -> Self {
//         Self::F32(value)
//     }
// }
//
// impl From<f64> for ScalarValue {
//     fn from(value: f64) -> Self {
//         Self::F64(value)
//     }
// }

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

impl fmt::Display for ScalarValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (units, scale) = match self {
            Self::Null(_) => return f.write_str("NULL"),
            Self::Boolean(v) => return v.fmt(f),
            Self::I32 { units, scale } => (i128::from(*units), *scale),
            Self::U32 { units, scale } => (i128::from(*units), *scale),
            Self::I64 { units, scale } => (i128::from(*units), *scale),
            Self::U64 { units, scale } => (i128::from(*units), *scale),
            // Self::F32(v) => return v.fmt(f),
            // Self::F64(v) => return v.fmt(f),
            Self::Date(days) => return days.fmt(f),
            Self::Timestamp(micros) => return micros.fmt(f),
            Self::Utf8(text) => return f.write_str(text),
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
        // assert_eq!(ScalarValue::from(1.5f32), ScalarValue::F32(1.5));
        // assert_eq!(ScalarValue::from(1.5f64), ScalarValue::F64(1.5));
        let text = String::from("café");
        assert_eq!(
            ScalarValue::from(text.as_str()),
            ScalarValue::Utf8(text.clone())
        );
        assert_eq!(ScalarValue::from(text), ScalarValue::Utf8("café".into()));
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
