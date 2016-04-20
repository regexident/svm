use problem::binary::Trait as ProblemTrait;
use model::binary::Trait as ModelTrait;

use heuristic::primal::Trait as PrimalTrait;
use heuristic::dual::Trait as DualTrait;

use label::binary::Label as BinaryLabel;

use rand;

pub struct Heuristic {
    rng: rand::XorShiftRng,
}

impl Heuristic {
    pub fn new() -> Self {
        Heuristic { rng: rand::weak_rng() }
    }
    fn labels() -> [BinaryLabel; 2] {
        [BinaryLabel::Positive, BinaryLabel::Negative]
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
        let ref label = Heuristic::labels()[dice_roll as usize];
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
        let ref first_label = Heuristic::labels()[dice_roll as usize];
        let ref second_label = Heuristic::labels()[!dice_roll as usize];
        let first_vec = rand::sample(&mut self.rng, problem.identifiers(first_label), max_count);
        let second_vec = rand::sample(&mut self.rng, problem.identifiers(second_label), max_count);
        ((first_label.clone(), first_vec), (second_label.clone(), second_vec))
    }
}
