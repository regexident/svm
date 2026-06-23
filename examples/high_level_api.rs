// Any copyright is dedicated to the Public Domain.
// http://creativecommons.org/publicdomain/zero/1.0/

//! High-level API example demonstrating the sklearn-style SVC interface.
//!
//! This example shows how to use the SVC API to train and evaluate
//! a multi-class classifier on a simple synthetic dataset.

use suvema::dense_vec;
use vectors::dense::DenseVec;

use suvema::label::multi::MultiClassLabel;
use suvema::svc::SVC;

fn main() {
    // Create a simple 3-class dataset
    // Class 0: points near origin
    // Class 1: points near (2, 2)
    // Class 2: points near (0, 2)

    let mut train_examples = vec![];
    let mut train_labels = vec![];

    // Class 0 examples (near origin)
    for &(x, y) in &[(0.0, 0.0), (0.1, 0.1), (0.0, 0.2), (0.2, 0.0)] {
        train_examples.push(dense_vec![x, y]);
        train_labels.push(MultiClassLabel::Inclusive(0));
    }

    // Class 1 examples (near (2, 2))
    for &(x, y) in &[(2.0, 2.0), (1.9, 2.1), (2.1, 1.9), (2.0, 2.2)] {
        train_examples.push(dense_vec![x, y]);
        train_labels.push(MultiClassLabel::Inclusive(1));
    }

    // Class 2 examples (near (0, 2))
    for &(x, y) in &[(0.0, 2.0), (0.1, 2.1), (0.0, 1.9), (0.2, 2.0)] {
        train_examples.push(dense_vec![x, y]);
        train_labels.push(MultiClassLabel::Inclusive(2));
    }

    println!(
        "Training SVC on {} examples across 3 classes...",
        train_examples.len()
    );

    // Create and train SVC with RBF kernel
    let mut svc = SVC::rbf(0.5).c(1.0).tolerance(0.001).max_passes(100);

    svc.fit(train_examples.clone(), train_labels.clone())
        .expect("Training failed");

    println!("Training complete!");

    // Evaluate on training data
    let train_score = svc
        .score(&train_examples, &train_labels)
        .expect("Scoring failed");
    println!("Training accuracy: {:.2}%", train_score * 100.0);

    // Make predictions on new test points
    println!("\nPredictions on test points:");

    let test_cases = vec![
        (dense_vec![0.05, 0.05], "near origin", 0),
        (dense_vec![1.95, 1.95], "near (1,1)", 1),
        (dense_vec![0.05, 1.95], "near (0,2)", 2),
    ];

    for (test_point, description, expected) in test_cases {
        let (predicted, confidence) = svc
            .predict_one::<DenseVec<f64>, MultiClassLabel<i32>>(&test_point)
            .expect("Prediction failed");

        let predicted_class = match predicted {
            MultiClassLabel::Inclusive(c) => c,
            MultiClassLabel::Exclusive(_) => panic!("Unexpected exclusive label"),
        };

        println!(
            "  Point {} -> Class {} (confidence: {:.2}%) [expected: {}] {}",
            description,
            predicted_class,
            confidence * 100.0,
            expected,
            if predicted_class == expected {
                "✓"
            } else {
                "✗"
            }
        );
    }

    // Demonstrate batch prediction
    println!("\nBatch prediction:");
    let batch_examples = vec![
        dense_vec![0.0, 0.0],
        dense_vec![2.0, 2.0],
        dense_vec![0.0, 2.0],
    ];

    let predictions = svc
        .predict::<DenseVec<f64>, MultiClassLabel<i32>>(&batch_examples)
        .expect("Batch prediction failed");

    for (i, (label, conf)) in predictions.iter().enumerate() {
        let class = match label {
            MultiClassLabel::Inclusive(c) => c,
            MultiClassLabel::Exclusive(_) => panic!("Unexpected exclusive label"),
        };
        println!(
            "  Example {} -> Class {} (confidence: {:.2}%)",
            i,
            class,
            conf * 100.0
        );
    }

    println!("\nExample complete!");
}
