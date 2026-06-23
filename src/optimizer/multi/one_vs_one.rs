// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! One-vs-one multi-class optimizer.

use std::collections::HashMap;

use crate::example::nonlinear::NonlinearExample;
use crate::kernel::Kernel;
use crate::label::multi::MultiLabel;
use crate::model::binary::nonlinear::borrowed::BorrowedNonlinearBinaryModel as BorrowedBinaryModel;
use crate::model::binary::nonlinear::owned::OwnedNonlinearBinaryModel as OwnedBinaryModel;
use crate::model::multi::one_vs_one::OneVsOneMultiModel as OneVsOneModel;
use crate::parameters::nonlinear::NonlinearParameters;
use crate::problem::Problem;
use crate::problem::binary::owned::OwnedBinaryProblem;
use crate::topic::multi::MultiTopic;

/// One-vs-one multi-class optimizer.
///
/// Trains N(N-1)/2 binary classifiers for N classes,
/// one for each pair of classes.
pub struct OneVsOneOptimizer<O> {
    binary_optimizer: O,
}

impl<O> OneVsOneOptimizer<O> {
    /// Creates a new one-vs-one optimizer with a binary optimizer.
    pub fn new(binary_optimizer: O) -> Self {
        OneVsOneOptimizer { binary_optimizer }
    }
}

impl<O> OneVsOneOptimizer<O> {
    /// Optimizes a multi-class problem using one-vs-one decomposition.
    ///
    /// For each pair of classes, trains a binary classifier.
    /// Returns a one-vs-one multi-class model.
    #[allow(clippy::type_complexity)]
    pub fn optimize<P, K>(
        &mut self,
        problem: &P,
        kernel: K,
        parameters: NonlinearParameters,
    ) -> OneVsOneModel<P::Label, P::Example, K, OwnedBinaryModel<P::Label, P::Example, K>>
    where
        P: Problem + MultiTopic,
        P::Label: MultiLabel + Ord,
        P::Example: NonlinearExample + Clone + 'static,
        K: Kernel<P::Example> + Clone + 'static,
        O: for<'a> crate::optimizer::nonlinear::Optimizer<
                BorrowedBinaryModel<'a, OwnedBinaryProblem<P::Label, P::Example>, K>,
            >,
    {
        let labels: Vec<P::Label> = problem.labels().into_iter().collect();
        let mut classifiers = HashMap::new();

        // Generate all one-vs-one pairs
        for i in 0..labels.len() {
            for j in (i + 1)..labels.len() {
                let label_i = &labels[i];
                let label_j = &labels[j];

                // Collect examples for this pair
                let mut examples_i = Vec::new();
                let mut examples_j = Vec::new();

                for label in &labels {
                    let identifiers = problem
                        .identifiers(label)
                        .expect("label is from problem.labels()");
                    for identifier in identifiers {
                        let example = problem
                            .example(&identifier)
                            .expect("identifier is from problem.identifiers()")
                            .clone();
                        if label == label_i {
                            examples_i.push(example);
                        } else if label == label_j {
                            examples_j.push(example);
                        }
                    }
                }

                // Create binary problem
                let binary_problem = OwnedBinaryProblem::new(
                    (label_i.clone(), examples_i),
                    (label_j.clone(), examples_j),
                );

                // Create and train binary model
                let model = BorrowedBinaryModel::default(&binary_problem, kernel.clone());
                let trained = self.binary_optimizer.optimize(model, parameters);

                // Convert to owned model
                let owned_model = OwnedBinaryModel::from(trained);

                classifiers.insert((label_i.clone(), label_j.clone()), owned_model);
            }
        }

        OneVsOneModel::new(labels, classifiers)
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

        let _multi_optimizer = OneVsOneOptimizer::new(binary_optimizer);
    }
}
