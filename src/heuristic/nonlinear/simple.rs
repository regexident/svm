use example::nonlinear::Trait as ExampleTrait;
use heuristic::nonlinear::Trait;
use model::binary::nonlinear::optimizable::Trait as NonlinearModelTrait;

use heuristic::nonlinear::Choices;
use label::binary::Label as BinaryLabel;
use optimizer::nonlinear::Parameters;

use rand;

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
    fn apply<M>(&mut self, model: &M, parameters: &Parameters) -> Option<Choices<M::Identifier>>
        where M: NonlinearModelTrait,
              M::Example: ExampleTrait
    {
        let first_label = BinaryLabel::random();
        let identifiers = model.identifiers_for(&first_label);
        // FIXME: This always starts at beginning of `identifiers`.
        //        while SMO chooses `first` via round-robin for-loop.
        //        Could this cause solver to get stuck on an example?
        let mut choices = identifiers.into_iter().map(|identifier| {
            let example = model.example(&identifier);
            let alpha = model.alpha(&identifier);
            let margin = model.margin(example);
            (identifier, alpha, margin)
        });
        let violator = choices.find(|choice| {
            Heuristic::violates_kkt(first_label.sign(),
                                    choice.2,
                                    choice.1,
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
            let second = (identifier, alpha, margin);
            Choices {
                labels: (first_label, second_label),
                identifiers: (first.0, second.0),
                alphas: (first.1, second.1),
                margins: (first.2, second.2),
            }
        })
    }
}
