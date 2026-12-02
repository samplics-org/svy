use super::*;

#[test]
fn sort_labels_orders_numbers_by_value() {
    let mut ints = vec!["10".to_string(), "2".to_string(), "1".to_string()];
    sort_labels(&mut ints, &DataType::Int64);
    assert_eq!(ints, ["1", "2", "10"]);

    let mut floats = vec!["10.5".to_string(), "-1.0".to_string(), "2.0".to_string()];
    sort_labels(&mut floats, &DataType::Float64);
    assert_eq!(floats, ["-1.0", "2.0", "10.5"]);

    let mut text = vec!["b".to_string(), "10".to_string(), "2".to_string()];
    sort_labels(&mut text, &DataType::String);
    assert_eq!(text, ["10", "2", "b"]);
}

#[test]
fn ranktest_by_domains_with_two_and_three_groups_stack() {
    // Domain "a" compares three groups, domain "b" two: one F row, one t row.
    let df = df![
        "y" => [3.1, 4.7, 2.2, 5.9, 1.4, 6.3, 2.8, 7.5, 3.6, 4.1, 5.2, 6.8,
                1.9, 2.5, 3.3, 4.4, 5.1, 6.0, 7.2, 8.6],
        "g" => ["1", "2", "3", "1", "2", "3", "1", "2", "3", "1", "2", "3",
                "1", "2", "1", "2", "1", "2", "1", "2"],
        "by" => ["a", "a", "a", "a", "a", "a", "a", "a", "a", "a", "a", "a",
                 "b", "b", "b", "b", "b", "b", "b", "b"],
        "w" => [1.0; 20],
    ]
    .unwrap();
    let out = compute_svyranktest(
        &df,
        "y",
        "g",
        "w",
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some("by"),
        None,
        None,
        false,
    )
    .unwrap();
    let col = |name: &str| out.column(name).unwrap().as_materialized_series().clone();
    let types: Vec<_> = col("type")
        .str()
        .unwrap()
        .iter()
        .flatten()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let by: Vec<_> = col("by")
        .str()
        .unwrap()
        .iter()
        .flatten()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    assert_eq!(by, ["a", "b"]);
    assert_eq!(types, ["k-sample", "two-sample"]);
    // Each row fills its own test's columns and leaves the other's null.
    assert_eq!(col("f_stat").null_count(), 1);
    assert!(col("f_stat").f64().unwrap().get(0).is_some());
    assert_eq!(col("delta").null_count(), 1);
    assert!(col("delta").f64().unwrap().get(1).is_some());
    assert_eq!(col("ndf").u32().unwrap().get(0), Some(2));
    assert_eq!(col("level_0").str().unwrap().get(1), Some("1"));
}
