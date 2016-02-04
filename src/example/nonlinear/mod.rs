use example::Example as ExampleTrait;

pub trait Example: ExampleTrait {
    fn dot(&self, rhs: &Self) -> f64;
}
