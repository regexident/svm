use example::Trait as ExampleTrait;

pub trait Trait: ExampleTrait {
    fn dot(&self, rhs: &Self) -> f64;
}
