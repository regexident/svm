// Any copyright is dedicated to the Public Domain.
// http://creativecommons.org/publicdomain/zero/1.0/

//! Example demonstrating custom string kernel for text classification.
//!
//! This example shows how to implement a custom example type and kernel
//! for non-vector data. Here we classify short text strings using
//! edit distance as a similarity measure.

use std::cmp;

use suvema::cache::hashmap::HashMapCache;
use suvema::example::Example;
use suvema::heuristic::nonlinear::working_set::WorkingSetHeuristic;
use suvema::kernel::Kernel;
use suvema::label::binary::Label;
use suvema::model::binary::nonlinear::borrowed::BorrowedNonlinearBinaryModel;
use suvema::optimizer::nonlinear::Optimizer as _;
use suvema::optimizer::nonlinear::smo::SmoOptimizer;
use suvema::parameters::nonlinear::NonlinearParameters;
use suvema::policy::nonlinear::simple::SimpleNonlinearPolicy;
use suvema::problem::binary::owned::OwnedBinaryProblem;
use suvema::step::nonlinear::smo::SmoStep;

/// A custom example type wrapping a string
#[derive(Clone, Debug)]
struct StringExample(String);

/// Implement the basic Example for StringExample
impl Example for StringExample {
    type Scalar = f64;

    fn dot_product(&self, rhs: &Self) -> Self::Scalar {
        // For string examples, dot product doesn't make much sense
        // We'll use it to return string length similarity
        1.0 / (1.0 + (self.0.len() as f64 - rhs.0.len() as f64).abs())
    }
}

// NonlinearExample is automatically implemented via blanket impl in suvema
// for any type that implements Example

/// Custom kernel based on edit distance (Levenshtein distance)
#[derive(Clone, Debug)]
struct EditDistanceKernel {
    /// Scaling parameter for the kernel
    sigma: f64,
}

impl EditDistanceKernel {
    fn new(sigma: f64) -> Self {
        EditDistanceKernel { sigma }
    }

    /// Compute Levenshtein (edit) distance between two strings
    fn edit_distance(s1: &str, s2: &str) -> usize {
        let len1 = s1.len();
        let len2 = s2.len();

        if len1 == 0 {
            return len2;
        }
        if len2 == 0 {
            return len1;
        }

        let mut matrix = vec![vec![0; len2 + 1]; len1 + 1];

        // Initialize first column and row
        for (i, row) in matrix.iter_mut().enumerate() {
            row[0] = i;
        }
        for (j, val) in matrix[0].iter_mut().enumerate() {
            *val = j;
        }

        // Fill the matrix
        for (i, c1) in s1.chars().enumerate() {
            for (j, c2) in s2.chars().enumerate() {
                let cost = if c1 == c2 { 0 } else { 1 };
                matrix[i + 1][j + 1] = cmp::min(
                    cmp::min(
                        matrix[i][j + 1] + 1, // deletion
                        matrix[i + 1][j] + 1, // insertion
                    ),
                    matrix[i][j] + cost, // substitution
                );
            }
        }

        matrix[len1][len2]
    }
}

impl Kernel<StringExample> for EditDistanceKernel {
    fn eval(&self, lhs: &StringExample, rhs: &StringExample) -> f64 {
        // Convert edit distance to similarity using RBF-like kernel
        let distance = Self::edit_distance(&lhs.0, &rhs.0) as f64;
        (-self.sigma * distance * distance).exp()
    }
}

fn main() {
    // Create a simple text classification problem
    // Positive class: greetings
    // Negative class: farewells
    let problem = OwnedBinaryProblem::new(
        (
            Label::Positive,
            vec![
                StringExample("hello".to_string()),
                StringExample("hi there".to_string()),
                StringExample("hey".to_string()),
                StringExample("good morning".to_string()),
            ],
        ),
        (
            Label::Negative,
            vec![
                StringExample("goodbye".to_string()),
                StringExample("bye".to_string()),
                StringExample("see you".to_string()),
                StringExample("farewell".to_string()),
            ],
        ),
    );

    // Set up the optimizer with working set heuristic
    let mut optimizer = SmoOptimizer::new(
        WorkingSetHeuristic::default(),
        SmoStep::new(HashMapCache::default()),
        SimpleNonlinearPolicy::default(),
    );

    // Create kernel with appropriate sigma
    let kernel = EditDistanceKernel::new(0.1);

    // Train the model
    let model = optimizer.optimize(
        BorrowedNonlinearBinaryModel::default(&problem, kernel),
        NonlinearParameters::new(2, 1.0, 0.0001).unwrap(),
    );

    println!("Training complete!");
    println!("Model: {:?}", model);

    // The trained model can now classify new strings based on
    // their edit distance similarity to the training examples
}
