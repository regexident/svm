// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Multi-class problem that owns its examples.

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::ops::Range;

use crate::example::Example;
use crate::label::multi::MultiLabel;
use crate::problem::meta::MetaProblem;
use crate::problem::Problem as _;
use crate::problem::multi::MultiProblem;
use crate::problem::Problem as _;
use crate::topic::multi::MultiTopic;
use crate::topic::Topic;

use crate::problem::binary::borrowed::Problem as BinaryProblem;
use crate::problem::Problem as _;
use crate::sampler::range::Sampler;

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
    L: MultiLabel,
    E: Example,
{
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

impl<L, E> Topic for Problem<L, E>
where
    L: MultiLabel,
    E: Example,
{
    type Label = L;
    type Example = E;
}

impl<L, E> MultiTopic for Problem<L, E>
where
    L: MultiLabel + Ord,
    E: Example,
{
    type Labels = Vec<L>;

    fn labels(&self) -> Self::Labels {
        let mut labels: Vec<L> = self.label_ranges.keys().cloned().collect();
        labels.sort();
        labels
    }
}

impl<L, E> crate::problem::Problem for Problem<L, E>
where
    L: MultiLabel,
    E: Example,
{
    type Identifier = usize;
    type Identifiers = Range<Self::Identifier>;
    type Sampler = Sampler;

    fn identifiers(&self, label: &Self::Label) -> Option<Self::Identifiers> {
        self.label_ranges.get(label).cloned()
    }

    fn label(&self, identifier: &Self::Identifier) -> Option<&Self::Label> {
        self.label_ranges
            .iter()
            .find(|&(_, ref range)| {
                range.contains(identifier)
            })
            .map(|(label, _)| label)
    }

    fn example(&self, identifier: &Self::Identifier) -> Option<&E> {
        if *identifier < self.examples.len() {
            Some(&self.examples[*identifier])
        } else {
            None
        }
    }

    fn sampler(&self, label: &Self::Label) -> Option<Self::Sampler> {
        self.label_ranges.get(label).map(|range| Sampler::new(range.clone()))
    }
}

impl<L, E> MultiProblem for Problem<L, E>
where
    L: MultiLabel,
    E: Example,
{
}

impl<'a, L, E> MetaProblem<'a> for Problem<L, E>
where
    Self: 'a,
    L: MultiLabel + Ord,
    E: Example,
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
    L: MultiLabel + Ord + fmt::Debug,
    E: Example + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let _ = write!(f, "{{ ");
        for label in self.labels() {
            let count = self.identifiers(&label)
                .expect("label is from self.labels() so it is guaranteed valid")
                .into_iter()
                .count();
            let _ = write!(f, "{:?}: {:?}, ", label, count);
        }
        let _ = write!(f, " }}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::label::binary::BinaryLabel;
    use std::ops::Not;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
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
        let range_a = problem.identifiers(&TestLabel::A).unwrap();
        let range_b = problem.identifiers(&TestLabel::B).unwrap();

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
        assert_eq!(problem.label(&0), Some(&TestLabel::A));
        assert_eq!(problem.label(&1), Some(&TestLabel::A));
        assert_eq!(problem.label(&2), Some(&TestLabel::B));
        assert_eq!(problem.label(&3), Some(&TestLabel::B));
        assert_eq!(problem.label(&4), Some(&TestLabel::B));

        // Verify example access for all identifiers (especially the last one)
        assert!(problem.example(&0).is_some());
        assert!(problem.example(&1).is_some());
        assert!(problem.example(&2).is_some());
        assert!(problem.example(&3).is_some());
        assert!(problem.example(&4).is_some());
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
        assert_eq!(problem.identifiers(&TestLabel::A).unwrap().len(), 1);
        assert_eq!(problem.identifiers(&TestLabel::B).unwrap().len(), 2);
        assert_eq!(problem.identifiers(&TestLabel::C).unwrap().len(), 3);

        // Verify boundary access
        let last_id = 5;
        assert_eq!(problem.label(&last_id), Some(&TestLabel::C));
        assert!(problem.example(&last_id).is_some());
    }

    #[test]
    fn multi_problem_single_example_per_class() {
        let class_a = vec![TestExample { value: 1.0 }];
        let class_b = vec![TestExample { value: 2.0 }];

        let problem = Problem::new(vec![
            (TestLabel::A, class_a),
            (TestLabel::B, class_b),
        ]);

        assert_eq!(problem.identifiers(&TestLabel::A).unwrap().len(), 1);
        assert_eq!(problem.identifiers(&TestLabel::B).unwrap().len(), 1);

        assert_eq!(problem.label(&0), Some(&TestLabel::A));
        assert_eq!(problem.label(&1), Some(&TestLabel::B));

        assert!(problem.example(&0).is_some());
        assert!(problem.example(&1).is_some());
    }

    #[test]
    fn multi_problem_out_of_bounds_label() {
        let class_a = vec![TestExample { value: 1.0 }];
        let problem = Problem::new(vec![(TestLabel::A, class_a)]);

        // This should return None because identifier 1 is out of bounds
        assert!(problem.label(&1).is_none());
    }

    #[test]
    fn multi_problem_out_of_bounds_example() {
        let class_a = vec![TestExample { value: 1.0 }];
        let problem = Problem::new(vec![(TestLabel::A, class_a)]);

        // This should return None because identifier 1 is out of bounds
        assert!(problem.example(&1).is_none());
    }
}
