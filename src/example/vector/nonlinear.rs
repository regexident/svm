use example::vector::Trait as VectorExampleTrait;

pub trait Dot<RHS = Self> {
    type Output;
    fn dot(&self, rhs: &RHS) -> Self::Output;
}

pub trait Trait: VectorExampleTrait {
    fn dot(&self, rhs: &Self) -> f64;
}
