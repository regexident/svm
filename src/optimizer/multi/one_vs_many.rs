// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! One-vs-many (one-vs-rest) multi-class optimizer.

use std::collections::HashMap;

use crate::example::nonlinear::Trait as ExampleTrait;
use crate::kernel::Trait as KernelTrait;
use crate::label::binary::Label as BinaryLabel;
use crate::label::multi::Trait as LabelTrait;
use crate::model::binary::nonlinear::borrowed::Model as BorrowedBinaryModel;
use crate::model::binary::nonlinear::owned::Model as OwnedBinaryModel;
use crate::model::multi::one_vs_many::Model as OneVsManyModel;
use crate::optimizer::nonlinear::Trait as BinaryOptimizerTrait;
use crate::parameters::nonlinear::Parameters;
use crate::problem::binary::owned::Problem as OwnedBinaryProblem;
use crate::problem::multi::Trait as MultiProblemTrait;
use crate::topic::multi::Trait as MultiTopicTrait;

/// One-vs-many (one-vs-rest) multi-class optimizer.
///
/// Trains N binary classifiers for N classes,
/// one for each class versus all other classes combined.
pub struct Optimizer<O> {
    binary_optimizer: O,
}

impl<O> Optimizer<O> {
    /// Creates a new one-vs-many optimizer with a binary optimizer.
    pub fn new(binary_optimizer: O) -> Self {
        Optimizer { binary_optimizer }
    }
}

impl<O> Optimizer<O> {
    /// Optimizes a multi-class problem using one-vs-many decomposition.
    ///
    /// For each class, trains a binary classifier that distinguishes
    /// that class from all other classes combined.
    /// Returns a one-vs-many multi-class model.
    pub fn optimize<P, K>(
        &mut self,
        problem: &P,
        kernel: K,
        parameters: Parameters,
    ) -> OneVsManyModel<P::Label, P::Example, K, OwnedBinaryModel<BinaryLabel, P::Example, K>>
    where
        P: MultiProblemTrait + MultiTopicTrait,
        P::Label: LabelTrait,
        P::Example: ExampleTrait + Clone + 'static,
        K: KernelTrait<P::Example> + Clone + 'static,
        O: for<'a> BinaryOptimizerTrait<BorrowedBinaryModel<'a, OwnedBinaryProblem<BinaryLabel, P::Example>, K>>,
    {
        let labels: Vec<P::Label> = problem.labels().into_iter().collect();
        let mut classifiers = HashMap::new();

        // For each class, create a one-vs-rest binary problem
        for target_label in &labels {
            let mut positive_examples = Vec::new();
            let mut negative_examples = Vec::new();

            // Collect all examples
            for label in &labels {
                let identifiers = problem.identifiers(label);
                for identifier in identifiers {
                    let example = problem.example(&identifier).clone();
                    if label == target_label {
                        positive_examples.push(example);
                    } else {
                        negative_examples.push(example);
                    }
                }
            }

            // Create binary problem: target class (positive) vs rest (negative)
            let binary_problem = OwnedBinaryProblem::new(
                (BinaryLabel::Positive, positive_examples),
                (BinaryLabel::Negative, negative_examples),
            );

            // Create and train binary model
            let model = BorrowedBinaryModel::default(&binary_problem, kernel.clone());
            let trained = self.binary_optimizer.optimize(model, parameters);

            // Convert to owned model
            let owned_model = OwnedBinaryModel::from(trained);

            classifiers.insert(target_label.clone(), owned_model);
        }

        OneVsManyModel::new(labels, classifiers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_optimizer_creation() {
        use crate::cache::hashmap::Cache;
        use crate::heuristic::nonlinear::simple::Heuristic;
        use crate::policy::nonlinear::simple::Policy;
        use crate::step::nonlinear::smo::Step;
        use crate::optimizer::nonlinear::smo::Optimizer as SMOOptimizer;

        let heuristic = Heuristic::default();
        let cache: Cache<usize> = Cache::default();
        let step = Step::new(cache);
        let policy = Policy::new(100);
        let binary_optimizer = SMOOptimizer::new(heuristic, step, policy);

        let _multi_optimizer = Optimizer::new(binary_optimizer);
    }
}
