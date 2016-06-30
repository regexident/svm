use problem::binary::Trait as ProblemTrait;
use heuristic::nonlinear::Trait;

use label::binary::Label as BinaryLabel;

use rand;

pub struct Heuristic {
    rng: rand::XorShiftRng,
}

impl Heuristic {
    fn labels() -> [BinaryLabel; 2] {
        [BinaryLabel::Positive, BinaryLabel::Negative]
    }
}

impl Default for Heuristic {
    fn default() -> Self {
        Heuristic { rng: rand::weak_rng() }
    }
}

impl Trait for Heuristic {
    fn next<P, M>(&mut self,
                  problem: &P,
                  model: &M)
                  -> ((BinaryLabel, P::Identifier), (BinaryLabel, P::Identifier))
        where P: ProblemTrait
    {
        let dice_roll = rand::random::<bool>();
        let first_label = &Heuristic::labels()[dice_roll as usize];
        let second_label = &Heuristic::labels()[!dice_roll as usize];
        let first_vec = rand::sample(&mut self.rng, problem.identifiers(first_label), 1);
        let second_vec = rand::sample(&mut self.rng, problem.identifiers(second_label), 1);
        // ((first_label.clone(), first_vec[0]), (second_label.clone(), second_vec[0]))
    }
}
