// Gregorian cycles beginning January 1, year 1. Split before shifting the
// epoch so the full signed day range fits. 1970 starts 11323 days before 2001.
fn calendar_year(days: i32) -> i32 {
    let cycles = days / 146097;
    let offset = days % 146097 - 11323;
    let adjust = (offset - 146096) / 146097;
    let day = offset - adjust * 146097;
    // A 400-year cycle ends with an extra leap day, as does a four-year block.
    let century = min(day / 36524, 3);
    let within = day - century * 36524;
    let years = (within / 1461) * 4 + min((within % 1461) / 365, 3);
    return 2001 + (cycles + adjust) * 400 + century * 100 + years;
}
