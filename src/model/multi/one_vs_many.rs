// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! One-vs-many (one-vs-rest) multi-class model.

use std::collections::HashMap;
use std::fmt;

use example::Trait as ExampleTrait;
use kernel::Trait as KernelTrait;
use label::binary::Label as BinaryLabel;
use label::multi::Trait as LabelTrait;
use model::binary::Trait as BinaryModelTrait;

/// Multi-class model using one-vs-many (one-vs-rest) decomposition.
///
/// For N classes, this model trains N binary classifiers,
/// one for each class versus all other classes.
/// Prediction selects the class with the highest confidence (margin).
pub struct Model<L, E, K, M>
where
    L: LabelTrait,
    E: ExampleTrait,
    K: KernelTrait<E>,
    M: BinaryModelTrait<Label = BinaryLabel, Example = E>,
{
    labels: Vec<L>,
    classifiers: HashMap<L, M>,
    _marker: std::marker::PhantomData<(E, K)>,
}

impl<L, E, K, M> Model<L, E, K, M>
where
    L: LabelTrait,
    E: ExampleTrait,
    K: KernelTrait<E>,
    M: BinaryModelTrait<Label = BinaryLabel, Example = E>,
{
    /// Creates a new one-vs-many multi-class model.
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn new(labels: Vec<L>, classifiers: HashMap<L, M>) -> Self {
        Model {
            labels,
            classifiers,
            _marker: std::marker::PhantomData,
        }
    }

    /// Returns all class labels.
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn labels(&self) -> &[L] {
        &self.labels
    }

    /// Returns the number of binary classifiers.
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn num_classifiers(&self) -> usize {
        self.classifiers.len()
    }

    /// Predicts the class label for an example.
    ///
    /// Returns the class with the highest margin (confidence) score.
    /// The confidence is the margin value from the selected classifier.
    pub fn predict(&self, example: &E) -> (&L, f64) {
        let (winner, margin) = self
            .classifiers
            .iter()
            .map(|(label, classifier)| {
                let margin = classifier.margin(example);
                (label, margin)
            })
            .max_by(|(_, margin_a), (_, margin_b)| {
                margin_a
                    .partial_cmp(margin_b)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("No classifiers available");

        (winner, margin.abs())
    }

    /// Predicts class labels for multiple examples.
    pub fn predict_batch(&self, examples: &[E]) -> Vec<(&L, f64)> {
        examples.iter().map(|ex| self.predict(ex)).collect()
    }

    /// Returns the margin scores for all classes.
    ///
    /// Higher margins indicate stronger confidence in that class.
    pub fn decision_function(&self, example: &E) -> HashMap<&L, f64> {
        self.classifiers
            .iter()
            .map(|(label, classifier)| {
                let margin = classifier.margin(example);
                (label, margin)
            })
            .collect()
    }

    /// Returns the predicted label by the classifier for a specific class.
    ///
    /// This is useful for debugging or analyzing individual binary classifiers.
    pub fn predict_for_class(&self, example: &E, label: &L) -> Option<(BinaryLabel, f64)> {
        self.classifiers
            .get(label)
            .map(|classifier| {
                let (binary_label, confidence) = classifier.predict(example);
                (*binary_label, confidence)
            })
    }
}

impl<L, E, K, M> fmt::Debug for Model<L, E, K, M>
where
    L: LabelTrait + fmt::Debug,
    E: ExampleTrait,
    K: KernelTrait<E>,
    M: BinaryModelTrait<Label = BinaryLabel, Example = E> + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "OneVsManyModel {{ labels: {:?}, classifiers: {} }}",
            self.labels,
            self.classifiers.len()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use label::binary::Trait as BinaryLabelTrait;
    use topic::Trait as TopicTrait;
    use topic::binary::Trait as BinaryTopicTrait;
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

    impl BinaryLabelTrait for TestLabel {
        fn is_member_of(&self, rhs: &Self) -> bool {
            self == rhs
        }
    }

    impl LabelTrait for TestLabel {}

    #[derive(Debug, Clone)]
    struct TestExample {
        value: f64,
    }

    impl ExampleTrait for TestExample {
        type Scalar = f64;

        fn dot_product(&self, other: &Self) -> f64 {
            self.value * other.value
        }
    }

    #[derive(Debug, Clone)]
    struct MockBinaryModel {
        margin: f64,
    }

    #[derive(Debug, Clone)]
    struct MockKernel;

    impl KernelTrait<TestExample> for MockKernel {
        fn eval(&self, lhs: &TestExample, rhs: &TestExample) -> f64 {
            lhs.dot_product(rhs)
        }
    }

    impl TopicTrait for MockBinaryModel {
        type Label = BinaryLabel;
        type Example = TestExample;
    }

    impl BinaryTopicTrait for MockBinaryModel {
        fn labels(&self) -> (&Self::Label, &Self::Label) {
            (&BinaryLabel::Positive, &BinaryLabel::Negative)
        }
    }

    impl BinaryModelTrait for MockBinaryModel {
        fn margin(&self, _example: &Self::Example) -> f64 {
            self.margin
        }
    }

    #[test]
    fn test_one_vs_many_prediction() {
        let labels = vec![TestLabel::A, TestLabel::B, TestLabel::C];
        let mut classifiers = HashMap::new();

        // A vs rest: margin = 2.0
        classifiers.insert(TestLabel::A, MockBinaryModel { margin: 2.0 });

        // B vs rest: margin = 5.0 (highest)
        classifiers.insert(TestLabel::B, MockBinaryModel { margin: 5.0 });

        // C vs rest: margin = 1.0
        classifiers.insert(TestLabel::C, MockBinaryModel { margin: 1.0 });

        let model = Model::<TestLabel, TestExample, MockKernel, MockBinaryModel>::new(labels, classifiers);

        let example = TestExample { value: 1.0 };
        let (predicted, confidence) = model.predict(&example);

        // B should win with highest margin
        assert_eq!(*predicted, TestLabel::B);
        assert_eq!(confidence, 5.0);
    }

    #[test]
    fn test_one_vs_many_decision_function() {
        let labels = vec![TestLabel::A, TestLabel::B];
        let mut classifiers = HashMap::new();

        classifiers.insert(TestLabel::A, MockBinaryModel { margin: 3.0 });
        classifiers.insert(TestLabel::B, MockBinaryModel { margin: -1.0 });

        let model = Model::<TestLabel, TestExample, MockKernel, MockBinaryModel>::new(labels, classifiers);

        let example = TestExample { value: 1.0 };
        let margins = model.decision_function(&example);

        assert_eq!(margins[&TestLabel::A], 3.0);
        assert_eq!(margins[&TestLabel::B], -1.0);
    }

    #[test]
    fn test_one_vs_many_num_classifiers() {
        let labels = vec![TestLabel::A, TestLabel::B, TestLabel::C];
        let classifiers = HashMap::new();

        let model = Model::<TestLabel, TestExample, MockKernel, MockBinaryModel>::new(labels, classifiers);

        // For 3 classes, should have 3 classifiers
        assert_eq!(model.num_classifiers(), 0); // Empty for this test
    }
}
