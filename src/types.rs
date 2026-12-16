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

    /// bytes per uncompressed fixed-width value
    pub const fn fixed_width_bytes(self) -> Option<u32> {
        match self {
            Self::Timestamp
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
