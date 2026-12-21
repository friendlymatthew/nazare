// Exact 64 x 32 -> 96 multiplication, with a nonnegative scale factor.
// Sign extension subtracts the factor from the top word for negative inputs.
fn scale_integer(x: vec2u, factor: u32, signed_value: bool) -> vec3u {
    let lo = wide_product(x.x, factor, false);
    let hi = wide_product(x.y, factor, false);
    let mid = lo.y + hi.x;
    let extension = select(0u, factor, signed_value && x.y >= 0x80000000u);
    return vec3u(lo.x, mid, hi.y + u32(mid < lo.y) - extension);
}

fn compare_scaled(x: vec2u, a: u32, y: vec2u, b: u32, signed_value: bool) -> i32 {
    let lhs = scale_integer(x, a, signed_value);
    let rhs = scale_integer(y, b, signed_value);
    let mask = select(0u, 0x80000000u, signed_value);
    if lhs.z != rhs.z { return select(1, -1, (lhs.z ^ mask) < (rhs.z ^ mask)); }
    if lhs.y != rhs.y { return select(1, -1, lhs.y < rhs.y); }
    return i32(lhs.x > rhs.x) - i32(lhs.x < rhs.x);
}

fn times_count(x: u32, count: u32, signed_value: bool) -> vec2u {
    let product = wide_product(x, count, false);
    return vec2u(product.x, product.y - select(0u, count, signed_value && x >= 0x80000000u));
}
