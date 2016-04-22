pub use problem::binary::Trait as ProblemTrait;
pub use model::binary::Trait as ModelTrait;
pub use heuristic::primal::Trait as PrimalTrait;
pub use heuristic::dual::Trait as DualTrait;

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

impl PrimalTrait for Heuristic {
    fn next<P, M>(&mut self,
                  problem: &P,
                  _model: &M,
                  max_count: usize)
                  -> (BinaryLabel, Vec<P::Identifier>)
        where P: ProblemTrait,
              M: ModelTrait
    {
        let dice_roll = rand::random::<bool>();
        let label = &Heuristic::labels()[dice_roll as usize];
        (label.clone(), rand::sample(&mut self.rng, problem.identifiers(label), max_count))
    }
}

impl DualTrait for Heuristic {
    fn next<P, M>(&mut self,
                  problem: &P,
                  _model: &M,
                  max_count: usize)
                  -> ((BinaryLabel, Vec<P::Identifier>), (BinaryLabel, Vec<P::Identifier>))
        where P: ProblemTrait,
              M: ModelTrait
    {
        let dice_roll = rand::random::<bool>();
        let first_label = &Heuristic::labels()[dice_roll as usize];
        let second_label = &Heuristic::labels()[!dice_roll as usize];
        let first_vec = rand::sample(&mut self.rng, problem.identifiers(first_label), max_count);
        let second_vec = rand::sample(&mut self.rng, problem.identifiers(second_label), max_count);
        ((first_label.clone(), first_vec), (second_label.clone(), second_vec))
    }
}
