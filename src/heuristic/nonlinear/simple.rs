// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use example::nonlinear::Trait as ExampleTrait;
use heuristic::nonlinear::Trait;
use model::binary::nonlinear::optimizable::Trait as NonlinearModelTrait;

use heuristic::nonlinear::Sample;
use label::binary::Label as BinaryLabel;
use optimizer::nonlinear::Parameters;

use rand;

/// A Heuristic based on simplified SMO paper.
///
/// The heuristic returns a pair of langrange modifiers consisting of:
///
/// - The first langrange modifier returned by the problem's `Identifier`
/// iterator which violates the Karush–Kuhn–Tucker (KKT) condition.
/// - A randomly selected langrange modifier.
pub struct Heuristic {
    rng: rand::XorShiftRng,
}

impl Default for Heuristic {
    #[inline]
    fn default() -> Self {
        Heuristic { rng: rand::weak_rng() }
    }
}

impl Trait for Heuristic {
    #[inline]
    fn apply<M>(&mut self,
                model: &M,
                parameters: &Parameters)
                -> Option<(Sample<M::Identifier>, Sample<M::Identifier>)>
        where M: NonlinearModelTrait,
              M::Example: ExampleTrait
    {
        let first_label = BinaryLabel::random();
        let identifiers = model.identifiers_for(&first_label);
        // FIXME: This always starts at beginning of `identifiers`.
        //        while SMO chooses `first` via round-robin for-loop.
        //        Could this cause solver to get stuck on an example?
        let mut samples = identifiers.into_iter().map(|identifier| {
            let example = model.example(&identifier);
            let alpha = model.alpha(&identifier);
            let margin = model.margin(example);
            (first_label, identifier, alpha, margin)
        });
        let violator = samples.find(|sample| {
            Heuristic::violates_kkt(first_label.sign(),
                                    sample.3,
                                    sample.2,
                                    parameters.tolerance,
                                    parameters.c)
        });
        violator.map(|first| {
            let second_label = BinaryLabel::random();
            let identifiers = model.identifiers_for(&second_label);
            let identifier = rand::sample(&mut self.rng, identifiers, 1)[0].clone();
            let example = model.example(&identifier);
            let alpha = model.alpha(&identifier);
            let margin = model.margin(example);
            let second = (second_label, identifier, alpha, margin);
            (first, second)
        })
    }
}
