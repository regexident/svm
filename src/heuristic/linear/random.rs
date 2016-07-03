use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;
use heuristic::linear::Trait;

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
    fn next<M>(&mut self,
               model: &M,
               max_count: usize)
               -> ((BinaryLabel, Vec<M::Identifier>), (BinaryLabel, Vec<M::Identifier>))
        where M: ModelTrait,
              M::Example: ExampleTrait
    {
        let dice_roll = rand::random::<bool>();
        let first_label = &Heuristic::labels()[dice_roll as usize];
        let second_label = &Heuristic::labels()[!dice_roll as usize];
        let first_vec = rand::sample(&mut self.rng, model.identifiers(first_label), max_count);
        let second_vec = rand::sample(&mut self.rng, model.identifiers(second_label), max_count);
        ((first_label.clone(), first_vec), (second_label.clone(), second_vec))
    }
}
