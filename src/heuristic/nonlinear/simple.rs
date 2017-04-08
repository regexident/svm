// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use example::nonlinear::Trait as ExampleTrait;
use heuristic::nonlinear::Trait;
use model::binary::nonlinear::optimizable::Trait as NonlinearModelTrait;

use heuristic::nonlinear::{Parameters, Sample, SampleSet};

use rand;

/// A Heuristic based on simplified SMO paper.
///
/// The heuristic returns a pair of langrange modifiers consisting of:
///
/// - The lhs langrange modifier returned by the problem's `Identifier`
/// iterator which violates the Karush–Kuhn–Tucker (KKT) condition.
/// - A randomly selected langrange modifier.
pub struct Heuristic {
    rng: rand::XorShiftRng,
}

impl Default for Heuristic {
    #[cfg_attr(feature="inline_it", inline)]
    fn default() -> Self {
        Heuristic { rng: rand::weak_rng() }
    }
}

impl Trait for Heuristic {
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    fn apply<M>(&mut self, model: &M, parameters: &Parameters) -> Option<SampleSet<M::Identifier>>
        where M: NonlinearModelTrait,
              M::Example: ExampleTrait
    {
        let (lhs_label, rhs_label) = model.labels();
        let random_label = || if rand::random::<bool>() {
            lhs_label
        } else {
            rhs_label
        };
        let label = random_label();
        let identifiers = model.identifiers(label);
        // FIXME: This always starts at beginning of `identifiers`.
        //        while SMO chooses `lhs` via round-robin for-loop.
        //        Could this cause solver to get stuck on an example?
        let mut samples = identifiers.into_iter().map(|identifier| {
            let example = model.example(&identifier);
            let alpha = model.alpha(&identifier);
            let margin = model.margin(example);
            Sample {
                identifier: identifier,
                sign: model.sign(lhs_label),
                alpha: alpha,
                margin: margin,
            }
        });
        // let violator = Some(rand::sample(&mut self.rng, samples, 1)[0].clone());
        let violator = samples.find(|sample| {
                                        Heuristic::violates_kkt(sample.sign,
                                                                sample.margin,
                                                                sample.alpha,
                                                                parameters)
                                    });
        violator.map(|lhs| {
            let label = random_label();
            let identifiers = model.identifiers(rhs_label);
            let identifier = rand::sample(&mut self.rng, identifiers, 1)[0];
            let example = model.example(&identifier);
            let alpha = model.alpha(&identifier);
            let margin = model.margin(example);
            let rhs = Sample {
                identifier: identifier,
                sign: model.sign(label),
                alpha: alpha,
                margin: margin,
            };
            SampleSet {
                lhs: lhs,
                rhs: rhs,
            }
        })
    }
}
