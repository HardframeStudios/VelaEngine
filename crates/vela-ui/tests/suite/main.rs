#[cfg(feature = "kit")]
pub mod kit;
#[cfg(feature = "kit")]
pub mod review_015b;
use vela_ui::metrics;

#[test]
fn vector_cells_match_unicode_columns_and_trailing_breaks() {
    for padding in 0..=32 {
        for text in [
            "",
            "\n\n",
            "a\nβ\n猫\n",
            "𐐀Z",
            "\nabcdefghijklmnop\n",
            "a\nб\n",
        ] {
            let label = format!("{}{}", "p".repeat(padding), text.repeat(17));
            assert_eq!(metrics::cells(&label), metrics::scalar(&label));
        }
    }
    assert_eq!(metrics::measure("ab\n\n", 1.5), [24., 45.]);
}
