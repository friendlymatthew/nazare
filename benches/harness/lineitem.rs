use nazare::{ColumnFormat, DataType, JsonField};

pub fn columns(packed: bool) -> [(&'static str, JsonField); 7] {
    let narrow = |format: ColumnFormat, width| {
        if packed {
            format.packed(width)
        } else {
            format.into()
        }
    };

    [
        ("l_quantity", narrow(ColumnFormat::Scaled(0), 8)),
        ("l_extendedprice", ColumnFormat::Scaled(2).into()),
        ("l_discount", narrow(ColumnFormat::Scaled(2), 4)),
        ("l_tax", narrow(ColumnFormat::Scaled(2), 4)),
        (
            "l_returnflag",
            narrow(ColumnFormat::Category("ANR".into()), 2),
        ),
        (
            "l_linestatus",
            narrow(ColumnFormat::Category("FO".into()), 1),
        ),
        (
            "l_shipdate",
            narrow(ColumnFormat::Native(DataType::Date), 16),
        ),
    ]
}
