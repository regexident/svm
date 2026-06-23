// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! One-vs-one multi-class model using voting strategy.

use std::collections::HashMap;
use std::fmt;

use crate::example::Example;
use crate::kernel::Kernel;
use crate::label::multi::MultiLabel;
use crate::model::binary::BinaryModel;

/// Multi-class model using one-vs-one decomposition.
///
/// For N classes, this model trains N(N-1)/2 binary classifiers,
/// one for each pair of classes. Prediction uses a voting strategy
/// where each binary classifier votes for one of its two classes.
pub struct OneVsOneMultiModel<L, E, K, M>
where
    L: MultiLabel,
    E: Example,
    K: Kernel<E>,
    M: BinaryModel<Label = L, Example = E>,
{
    labels: Vec<L>,
    classifiers: HashMap<(L, L), M>,
    _marker: std::marker::PhantomData<(E, K)>,
}

impl<L, E, K, M> OneVsOneMultiModel<L, E, K, M>
where
    L: MultiLabel,
    E: Example,
    K: Kernel<E>,
    M: BinaryModel<Label = L, Example = E>,
{
    /// Creates a new one-vs-one multi-class model.
    pub fn new(labels: Vec<L>, classifiers: HashMap<(L, L), M>) -> Self {
        OneVsOneMultiModel {
            labels,
            classifiers,
            _marker: std::marker::PhantomData,
        }
    }

    /// Returns all class labels.
    pub fn labels(&self) -> &[L] {
        &self.labels
    }

    /// Returns the number of binary classifiers.
    pub fn num_classifiers(&self) -> usize {
        self.classifiers.len()
    }

    /// Predicts the class label for an example using voting.
    ///
    /// Each binary classifier votes for one of its two classes.
    /// Returns the label with the most votes and a confidence score
    /// (fraction of votes received).
    ///
    /// Returns `None` if no classifiers are available.
    pub fn predict(&self, example: &E) -> Option<(&L, f64)>
    where
        L: fmt::Debug,
    {
        let mut votes: HashMap<&L, usize> = HashMap::new();

        // Each binary classifier votes for one of its two classes
        for ((label_i, label_j), classifier) in &self.classifiers {
            let (predicted_label, _margin) = classifier.predict(example);
            // The predicted label will be either label_i or label_j
            let winner = if predicted_label == label_i {
                label_i
            } else {
                label_j
            };
            *votes.entry(winner).or_insert(0) += 1;
        }

        if votes.is_empty() {
            return None;
        }

        // Sort by vote count descending, then by Debug representation for
        // deterministic tie-breaking
        let mut sorted_votes: Vec<(&L, usize)> = votes.into_iter().collect();
        sorted_votes.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| format!("{:?}", a.0).cmp(&format!("{:?}", b.0)))
        });

        let (winner, vote_count) = sorted_votes.into_iter().next().unwrap();
        let confidence = vote_count as f64 / self.classifiers.len() as f64;
        Some((winner, confidence))
    }

    /// Predicts class labels for multiple examples.
    pub fn predict_batch(&self, examples: &[E]) -> Vec<Option<(&L, f64)>>
    where
        L: fmt::Debug,
    {
        examples.iter().map(|ex| self.predict(ex)).collect()
    }

    /// Returns the margin scores for all one-vs-one pairs.
    pub fn decision_function(&self, example: &E) -> HashMap<(&L, &L), f64> {
        self.classifiers
            .iter()
            .map(|((label_i, label_j), classifier)| {
                let margin = classifier.margin(example);
                ((label_i, label_j), margin)
            })
            .collect()
    }
}

impl<L, E, K, M> fmt::Debug for OneVsOneMultiModel<L, E, K, M>
where
    L: MultiLabel + fmt::Debug,
    E: Example,
    K: Kernel<E>,
    M: BinaryModel<Label = L, Example = E> + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "OneVsOneModel {{ labels: {:?}, classifiers: {} }}",
            self.labels,
            self.classifiers.len()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::label::binary::BinaryLabel;
    use crate::topic::Topic;
    use crate::topic::binary::BinaryTopic;
    use std::ops::Not;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum TestLabel {
        A,
        B,
        C,
    }

    impl Not for TestLabel {
        type Output = Self;
        fn not(self) -> Self::Output {
            self
        }
    }

    impl BinaryLabel for TestLabel {
        fn is_member_of(&self, rhs: &Self) -> bool {
            self == rhs
        }
    }

    impl MultiLabel for TestLabel {}

    #[derive(Debug, Clone)]
    struct TestExample {
        value: f64,
    }

    impl Example for TestExample {
        type Scalar = f64;

        fn dot_product(&self, other: &Self) -> f64 {
            self.value * other.value
        }
    }

    #[derive(Debug, Clone)]
    struct MockBinaryModel {
        label_positive: TestLabel,
        label_negative: TestLabel,
        winner: TestLabel,
    }

    #[derive(Debug, Clone)]
    struct MockKernel;

    impl Kernel<TestExample> for MockKernel {
        fn eval(&self, lhs: &TestExample, rhs: &TestExample) -> f64 {
            lhs.dot_product(rhs)
        }
    }

    impl Topic for MockBinaryModel {
        type Label = TestLabel;
        type Example = TestExample;
    }

    impl BinaryTopic for MockBinaryModel {
        fn labels(&self) -> (&Self::Label, &Self::Label) {
            (&self.label_positive, &self.label_negative)
        }
    }

    impl BinaryModel for MockBinaryModel {
        fn margin(&self, _example: &Self::Example) -> f64 {
            if self.winner == self.label_positive {
                1.0
            } else {
                -1.0
            }
        }
    }

    #[test]
    fn test_one_vs_one_prediction() {
        let labels = vec![TestLabel::A, TestLabel::B, TestLabel::C];
        let mut classifiers = HashMap::new();

        // A vs B: A wins
        classifiers.insert(
            (TestLabel::A, TestLabel::B),
            MockBinaryModel {
                label_positive: TestLabel::A,
                label_negative: TestLabel::B,
                winner: TestLabel::A,
            },
        );

        // A vs C: A wins
        classifiers.insert(
            (TestLabel::A, TestLabel::C),
            MockBinaryModel {
                label_positive: TestLabel::A,
                label_negative: TestLabel::C,
                winner: TestLabel::A,
            },
        );

        // B vs C: B wins
        classifiers.insert(
            (TestLabel::B, TestLabel::C),
            MockBinaryModel {
                label_positive: TestLabel::B,
                label_negative: TestLabel::C,
                winner: TestLabel::B,
            },
        );

        let model = OneVsOneMultiModel::<TestLabel, TestExample, MockKernel, MockBinaryModel>::new(
            labels,
            classifiers,
        );

        let example = TestExample { value: 1.0 };
        let result = model.predict(&example);
        assert!(result.is_some());
        let (predicted, confidence) = result.unwrap();

        // A should win with 2/3 votes
        assert_eq!(*predicted, TestLabel::A);
        assert!((confidence - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_one_vs_one_num_classifiers() {
        let labels = vec![TestLabel::A, TestLabel::B, TestLabel::C];
        let classifiers = HashMap::new();

        let model = OneVsOneMultiModel::<TestLabel, TestExample, MockKernel, MockBinaryModel>::new(
            labels,
            classifiers,
        );

        // For 3 classes, should have 3 * 2 / 2 = 3 classifiers
        assert_eq!(model.num_classifiers(), 0); // Empty for this test
    }
}
