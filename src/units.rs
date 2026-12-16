pub const MB: u64 = 1_000_000;
pub const GB: u64 = 1_000_000_000;
pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

#[cfg(test)]
mod tests {
    #[test]
    fn byte_units_distinguish_decimal_and_binary_sizes() {
        use super::*;

        assert_eq!(400 * MB, 100_000_000 * size_of::<u32>() as u64);
        assert_eq!(GB, 1_000_000_000);

        assert_eq!(MIB, 1_048_576);
        assert_eq!(GIB, 1_073_741_824);
    }
}
