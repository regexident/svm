#[cfg(test)]
extern crate expectest;

#[cfg(test)]
mod multi_class {
    use suvema::dense_vec;
    use suvema::label::multi::MultiClassLabel;
    use suvema::svc::SVC;

    #[test]
    fn three_class_one_vs_one() {
        let mut svc = SVC::rbf(0.5).c(10.0).tolerance(0.001).max_passes(500);

        let examples = vec![
            dense_vec![-2.0, -2.0],
            dense_vec![-2.5, -1.5],
            dense_vec![-1.5, -2.5],
            dense_vec![-2.0, -1.0],
            dense_vec![-1.0, -2.0],
            dense_vec![0.0, 2.0],
            dense_vec![0.5, 2.5],
            dense_vec![-0.5, 1.5],
            dense_vec![1.0, 2.0],
            dense_vec![0.0, 3.0],
            dense_vec![2.0, -2.0],
            dense_vec![2.5, -1.5],
            dense_vec![1.5, -2.5],
            dense_vec![3.0, -2.0],
            dense_vec![2.0, -1.0],
        ];
        let labels = vec![
            MultiClassLabel::Inclusive(0),
            MultiClassLabel::Inclusive(0),
            MultiClassLabel::Inclusive(0),
            MultiClassLabel::Inclusive(0),
            MultiClassLabel::Inclusive(0),
            MultiClassLabel::Inclusive(1),
            MultiClassLabel::Inclusive(1),
            MultiClassLabel::Inclusive(1),
            MultiClassLabel::Inclusive(1),
            MultiClassLabel::Inclusive(1),
            MultiClassLabel::Inclusive(2),
            MultiClassLabel::Inclusive(2),
            MultiClassLabel::Inclusive(2),
            MultiClassLabel::Inclusive(2),
            MultiClassLabel::Inclusive(2),
        ];

        svc.fit(examples, labels).unwrap();

        let test_examples = [
            dense_vec![-2.0, -2.0],
            dense_vec![0.0, 2.0],
            dense_vec![2.0, -2.0],
        ];
        let expected = [
            MultiClassLabel::Inclusive(0),
            MultiClassLabel::Inclusive(1),
            MultiClassLabel::Inclusive(2),
        ];

        for (example, expected_label) in test_examples.iter().zip(expected.iter()) {
            let (predicted, _confidence) =
                svc.predict_one::<_, MultiClassLabel<i32>>(example).unwrap();
            assert_eq!(predicted, *expected_label);
        }
    }
}
