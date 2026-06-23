// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Multi-class problem that owns its examples.

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::ops::Range;

use example::Trait as ExampleTrait;
use label::multi::Trait as LabelTrait;
use problem::meta::Trait as MetaProblemTrait;
use problem::multi::Trait as MultiProblemTrait;
use problem::Trait as ProblemTrait;
use topic::multi::Trait as MultiTopicTrait;
use topic::Trait as TopicTrait;

use problem::binary::borrowed::Problem as BinaryProblem;
use sampler::range::Sampler;

/// Problem that owns its examples.
pub struct Problem<L, E>
where
    L: Hash,
{
    label_ranges: HashMap<L, Range<usize>>,
    examples: Vec<E>,
}

impl<L, E> Problem<L, E>
where
    L: LabelTrait,
    E: ExampleTrait,
{
    #[cfg_attr(feature = "inline_it", inline)]
    pub fn new<I, J>(classes: I) -> Self
    where
        I: IntoIterator<Item = (L, J)>,
        I::IntoIter: ExactSizeIterator,
        J: IntoIterator<Item = E>,
        J::IntoIter: ExactSizeIterator,
    {
        let mut label_ranges = HashMap::new();
        let mut examples = vec![];
        for (label, iter) in classes {
            let start = examples.len();
            for example in iter {
                examples.push(example);
            }
            let end = examples.len();
            label_ranges.insert(label, start..end);
        }
        Problem {
            label_ranges: label_ranges,
            examples: examples,
        }
    }
}

impl<L, E> TopicTrait for Problem<L, E>
where
    L: LabelTrait,
    E: ExampleTrait,
{
    type Label = L;
    type Example = E;
}

impl<L, E> MultiTopicTrait for Problem<L, E>
where
    L: LabelTrait,
    E: ExampleTrait,
{
    type Labels = Vec<L>;

    #[cfg_attr(feature = "inline_it", inline)]
    fn labels(&self) -> Self::Labels {
        self.label_ranges.keys().cloned().collect()
    }
}

impl<L, E> ProblemTrait for Problem<L, E>
where
    L: LabelTrait,
    E: ExampleTrait,
{
    type Identifier = usize;
    type Identifiers = Range<Self::Identifier>;
    type Sampler = Sampler;

    #[cfg_attr(feature = "inline_it", inline)]
    fn identifiers(&self, label: &Self::Label) -> Self::Identifiers {
        self.label_ranges[label].clone()
    }

    #[cfg_attr(feature = "inline_it", inline)]
    fn label(&self, identifier: &Self::Identifier) -> &Self::Label {
        self.label_ranges
            .iter()
            .find(|&(_, ref range)| {
                // FIXME: Migrate to `Range*::contains` once
                // https://github.com/rust-lang/rust/issues/32311 has been accepted:
                // range.contains(identifier)
                (range.start <= *identifier) && (range.end > *identifier)
            })
            .map(|(label, _)| label)
            .expect("Unrecognized identifier")
    }

    #[cfg_attr(feature = "inline_it", inline)]
    fn example(&self, identifier: &Self::Identifier) -> &E {
        if *identifier < self.examples.len() {
            &self.examples[*identifier]
        } else {
            panic!("Unrecognized identifier");
        }
    }

    #[cfg_attr(feature = "inline_it", inline)]
    fn sampler(&self, label: &Self::Label) -> Self::Sampler {
        if let Some(range) = self.label_ranges.get(label) {
            Sampler::new(range.clone())
        } else {
            panic!("Unrecognized label");
        }
    }
}

impl<L, E> MultiProblemTrait for Problem<L, E>
where
    L: LabelTrait,
    E: ExampleTrait,
{
}

impl<'a, L, E> MetaProblemTrait<'a> for Problem<L, E>
where
    Self: 'a,
    L: LabelTrait,
    E: ExampleTrait,
{
    type SubProblem = BinaryProblem<'a, Self>;
    type SubProblems = Vec<Self::SubProblem>;

    fn sub_problems(&'a self) -> Self::SubProblems {
        let mut sub_problems = vec![];
        for lhs in self.labels() {
            for rhs in self.labels() {
                if lhs != rhs {
                    let labels = (lhs.clone(), rhs);
                    let sub_problem = Self::SubProblem::from(self, labels);
                    sub_problems.push(sub_problem);
                }
            }
        }
        sub_problems
    }
}

impl<L, E> fmt::Debug for Problem<L, E>
where
    L: LabelTrait + fmt::Debug,
    E: ExampleTrait + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        for label in self.labels() {
            let count = self.identifiers(&label).into_iter().count();
            let _ = write!(f, "{:?}: {:?}, ", label, count);
        }
        let _ = write!(f, " }}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use label::binary::Trait as BinaryLabelTrait;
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

    #[test]
    fn multi_problem_range_boundaries() {
        // Create examples for two classes with different counts
        let class_a = vec![
            TestExample { value: 1.0 },
            TestExample { value: 2.0 },
        ];
        let class_b = vec![
            TestExample { value: 3.0 },
            TestExample { value: 4.0 },
            TestExample { value: 5.0 },
        ];

        let problem = Problem::new(vec![
            (TestLabel::A, class_a),
            (TestLabel::B, class_b),
        ]);

        // Verify ranges are correct
        let range_a = problem.identifiers(&TestLabel::A);
        let range_b = problem.identifiers(&TestLabel::B);

        assert_eq!(range_a.len(), 2, "Class A should have 2 examples");
        assert_eq!(range_b.len(), 3, "Class B should have 3 examples");

        // Verify identifiers are in correct ranges
        let ids_a: Vec<_> = range_a.collect();
        let ids_b: Vec<_> = range_b.collect();

        assert_eq!(ids_a, vec![0, 1], "Class A identifiers should be [0, 1]");
        assert_eq!(
            ids_b,
            vec![2, 3, 4],
            "Class B identifiers should be [2, 3, 4]"
        );

        // Verify label lookup for all examples
        assert_eq!(problem.label(&0), &TestLabel::A);
        assert_eq!(problem.label(&1), &TestLabel::A);
        assert_eq!(problem.label(&2), &TestLabel::B);
        assert_eq!(problem.label(&3), &TestLabel::B);
        assert_eq!(problem.label(&4), &TestLabel::B);

        // Verify example access for all identifiers (especially the last one)
        let _ = problem.example(&0);
        let _ = problem.example(&1);
        let _ = problem.example(&2);
        let _ = problem.example(&3);
        let _ = problem.example(&4);
    }

    #[test]
    fn multi_problem_three_classes() {
        let class_a = vec![TestExample { value: 1.0 }];
        let class_b = vec![TestExample { value: 2.0 }, TestExample { value: 3.0 }];
        let class_c = vec![
            TestExample { value: 4.0 },
            TestExample { value: 5.0 },
            TestExample { value: 6.0 },
        ];

        let problem = Problem::new(vec![
            (TestLabel::A, class_a),
            (TestLabel::B, class_b),
            (TestLabel::C, class_c),
        ]);

        // Verify all labels are present
        let labels = problem.labels();
        assert_eq!(labels.len(), 3);
        assert!(labels.contains(&TestLabel::A));
        assert!(labels.contains(&TestLabel::B));
        assert!(labels.contains(&TestLabel::C));

        // Verify ranges
        assert_eq!(problem.identifiers(&TestLabel::A).len(), 1);
        assert_eq!(problem.identifiers(&TestLabel::B).len(), 2);
        assert_eq!(problem.identifiers(&TestLabel::C).len(), 3);

        // Verify boundary access
        let last_id = 5;
        assert_eq!(problem.label(&last_id), &TestLabel::C);
        let _ = problem.example(&last_id);
    }

    #[test]
    fn multi_problem_single_example_per_class() {
        let class_a = vec![TestExample { value: 1.0 }];
        let class_b = vec![TestExample { value: 2.0 }];

        let problem = Problem::new(vec![
            (TestLabel::A, class_a),
            (TestLabel::B, class_b),
        ]);

        assert_eq!(problem.identifiers(&TestLabel::A).len(), 1);
        assert_eq!(problem.identifiers(&TestLabel::B).len(), 1);

        assert_eq!(problem.label(&0), &TestLabel::A);
        assert_eq!(problem.label(&1), &TestLabel::B);

        let _ = problem.example(&0);
        let _ = problem.example(&1);
    }

    #[test]
    #[should_panic(expected = "Unrecognized identifier")]
    fn multi_problem_out_of_bounds_label() {
        let class_a = vec![TestExample { value: 1.0 }];
        let problem = Problem::new(vec![(TestLabel::A, class_a)]);

        // This should panic because identifier 1 is out of bounds
        let _ = problem.label(&1);
    }

    #[test]
    #[should_panic(expected = "Unrecognized identifier")]
    fn multi_problem_out_of_bounds_example() {
        let class_a = vec![TestExample { value: 1.0 }];
        let problem = Problem::new(vec![(TestLabel::A, class_a)]);

        // This should panic because identifier 1 is out of bounds
        let _ = problem.example(&1);
    }
}
