// Match Finalizer::average, including rounding after the integer conversion
// and each division. Words are low first. Every nonzero result is normal:
// the count fits u32 and the decimal scale fits u8.
fn less(a: vec2u, b: vec2u) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

fn subtract(a: vec2u, b: vec2u) -> vec2u {
    return a - b - vec2u(0u, u32(a.x < b.x));
}

fn twice(a: vec2u) -> vec2u {
    return vec2u(a.x << 1u, (a.y << 1u) | (a.x >> 31u));
}

// Round to nearest, ties to even. A carry into the exponent is intentional.
fn rounded(bits: vec2u, remainder: vec2u, half: vec2u) -> vec2u {
    if less(half, remainder) || (all(half == remainder) && (bits.x & 1u) != 0u) {
        return bits + vec2u(1u, u32(bits.x == 0xffffffffu));
    }

    return bits;
}

// Normalize a positive integer to bit 63, retaining 53 significant bits.
fn from_integer(value: vec2u) -> vec2u {
    var v = value;
    var exponent = 1023u + 63u;

    if v.y == 0u {
        v = vec2u(0u, v.x);
        exponent -= 32u;
    }

    let shift = countLeadingZeros(v.y);
    if shift != 0u {
        v = vec2u(v.x << shift, (v.y << shift) | (v.x >> (32u - shift)));
        exponent -= shift;
    }

    let lo = (v.x >> 11u) | (v.y << 21u);
    let hi = (exponent << 20u) | ((v.y >> 11u) & 0xfffffu);
    return rounded(vec2u(lo, hi), vec2u(v.x & 2047u, 0u), vec2u(1024u, 0u));
}

fn significand(bits: vec2u) -> vec2u {
    return vec2u(bits.x, (bits.y & 0xfffffu) | 0x100000u);
}

// Binary long division of positive normal values. After the last bit
// the remainder has already been doubled for the rounding comparison.
fn divide(a: vec2u, b: vec2u) -> vec2u {
    var exponent = (a.y >> 20u) + 1023u - (b.y >> 20u);
    var r = significand(a);
    let d = significand(b);

    if less(r, d) {
        r = twice(r);
        exponent -= 1u;
    }

    var q = vec2u(0u);
    for (var i = 0u; i < 53u; i++) {
        q = twice(q);
        if !less(r, d) {
            r = subtract(r, d);
            q.x |= 1u;
        }
        r = twice(r);
    }

    q.y = (exponent << 20u) | (q.y & 0xfffffu);
    return rounded(q, r, d);
}

fn average_bits(sum: vec2u, count: u32, is_signed: bool, scale: vec2u) -> vec2u {
    if all(sum == vec2u(0u)) { return vec2u(0u); }

    let negative = is_signed && i32(sum.y) < 0;
    let magnitude = select(sum, subtract(vec2u(0u), sum), negative);

    var bits = divide(from_integer(magnitude), from_integer(vec2u(count, 0u)));
    if any(scale != vec2u(0u, 0x3ff00000u)) {
        bits = divide(bits, scale);
    }

    bits.y |= select(0u, 0x80000000u, negative);
    return bits;
}
