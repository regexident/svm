// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! One-vs-many (one-vs-rest) multi-class optimizer.

use std::collections::HashMap;

use crate::example::nonlinear::NonlinearExample;
use crate::kernel::Kernel;
use crate::label::binary::Label;
use crate::label::multi::MultiLabel;
use crate::model::binary::nonlinear::borrowed::BorrowedNonlinearBinaryModel as BorrowedBinaryModel;
use crate::model::binary::nonlinear::owned::OwnedNonlinearBinaryModel as OwnedBinaryModel;
use crate::model::multi::one_vs_many::OneVsManyMultiModel as OneVsManyModel;
use crate::parameters::nonlinear::NonlinearParameters;
use crate::problem::binary::owned::OwnedBinaryProblem;
use crate::problem::multi::MultiProblem;
use crate::topic::multi::MultiTopic;

/// One-vs-many (one-vs-rest) multi-class optimizer.
///
/// Trains N binary classifiers for N classes,
/// one for each class versus all other classes combined.
pub struct OneVsManyOptimizer<O> {
    binary_optimizer: O,
}

impl<O> OneVsManyOptimizer<O> {
    /// Creates a new one-vs-many optimizer with a binary optimizer.
    pub fn new(binary_optimizer: O) -> Self {
        OneVsManyOptimizer { binary_optimizer }
    }
}

impl<O> OneVsManyOptimizer<O> {
    /// Optimizes a multi-class problem using one-vs-many decomposition.
    ///
    /// For each class, trains a binary classifier that distinguishes
    /// that class from all other classes combined.
    /// Returns a one-vs-many multi-class model.
    #[allow(clippy::type_complexity)]
    pub fn optimize<P, K>(
        &mut self,
        problem: &P,
        kernel: K,
        parameters: NonlinearParameters,
    ) -> OneVsManyModel<P::Label, P::Example, K, OwnedBinaryModel<Label, P::Example, K>>
    where
        P: MultiProblem + MultiTopic,
        P::Label: MultiLabel,
        P::Example: NonlinearExample + Clone + 'static,
        K: Kernel<P::Example> + Clone + 'static,
        O: for<'a> crate::optimizer::nonlinear::Optimizer<
                BorrowedBinaryModel<'a, OwnedBinaryProblem<Label, P::Example>, K>,
            >,
    {
        let labels: Vec<P::Label> = problem.labels().into_iter().collect();
        let mut classifiers = HashMap::new();

        // For each class, create a one-vs-rest binary problem
        for target_label in &labels {
            let mut positive_examples = Vec::new();
            let mut negative_examples = Vec::new();

            // Collect all examples
            for label in &labels {
                let identifiers = problem
                    .identifiers(label)
                    .expect("label is from problem.labels()");
                for identifier in identifiers {
                    let example = problem
                        .example(&identifier)
                        .expect("identifier is from problem.identifiers()")
                        .clone();
                    if label == target_label {
                        positive_examples.push(example);
                    } else {
                        negative_examples.push(example);
                    }
                }
            }

            // Create binary problem: target class (positive) vs rest (negative)
            let binary_problem = OwnedBinaryProblem::new(
                (Label::Positive, positive_examples),
                (Label::Negative, negative_examples),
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
        use crate::cache::hashmap::HashMapCache;
        use crate::heuristic::nonlinear::simple::SimpleHeuristic;
        use crate::optimizer::nonlinear::smo::SmoOptimizer;
        use crate::policy::nonlinear::simple::SimpleNonlinearPolicy;
        use crate::step::nonlinear::smo::SmoStep;

        let heuristic = SimpleHeuristic::default();
        let cache: HashMapCache<usize> = HashMapCache::default();
        let step = SmoStep::new(cache);
        let policy = SimpleNonlinearPolicy::new(100);
        let binary_optimizer = SmoOptimizer::new(heuristic, step, policy);

        let _multi_optimizer = OneVsManyOptimizer::new(binary_optimizer);
    }
}
