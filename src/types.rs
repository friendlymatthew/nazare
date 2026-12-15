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
    /// value is the stored integer multiplied by 10^(-scale).
    /// note: a scale of zero represents an ordinary integer.
    Integer {
        kind: IntegerType,
        scale: u8,
    },
    // F32,
    // F64,
    /// signed days since the Unix epoch
    Date,
    /// signed microseconds since the Unix epoch.
    Timestamp,
    Utf8,
}

impl DataType {
    pub const fn integer(kind: IntegerType, scale: u8) -> Self {
        Self::Integer { kind, scale }
    }
}
