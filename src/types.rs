#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntegerType {
    I32,
    U32,
    I64,
    U64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataType {
    Boolean,
    Float64,
    /// value is the stored integer multiplied by 10^(-scale)
    /// note: a scale of zero represents an ordinary integer
    Integer {
        kind: IntegerType,
        scale: u8,
    },
    /// signed days since the unix epoch
    Date,
    /// signed microseconds since the unix epoch
    Timestamp,
    Utf8,
}

impl DataType {
    pub const fn integer(kind: IntegerType, scale: u8) -> Self {
        Self::Integer { kind, scale }
    }

    pub(crate) fn is_signed_integer(self) -> bool {
        matches!(
            self,
            Self::Integer {
                kind: IntegerType::I32 | IntegerType::I64,
                ..
            }
        )
    }

    pub(crate) fn sum_type(self) -> Option<Self> {
        let Self::Integer { kind, scale } = self else {
            return None;
        };

        let wide = match kind {
            IntegerType::I32 => IntegerType::I64,
            IntegerType::U32 => IntegerType::U64,
            _ => return None,
        };

        Some(Self::integer(wide, scale))
    }

    /// bytes per uncompressed fixed-width value
    pub const fn fixed_width_bytes(self) -> Option<u32> {
        match self {
            Self::Float64
            | Self::Timestamp
            | Self::Integer {
                kind: IntegerType::I64 | IntegerType::U64,
                ..
            } => Some(8),
            Self::Boolean
            | Self::Date
            | Self::Integer {
                kind: IntegerType::I32 | IntegerType::U32,
                ..
            } => Some(4),
            Self::Utf8 => None,
        }
    }
}
