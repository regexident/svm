pub mod hashmap;

use identifier::Trait as IdentifierTrait;

pub trait Trait {
    type Identifier: IdentifierTrait;

    fn get_or_insert<F>(&mut self, identifiers: (Self::Identifier, Self::Identifier), f: F) -> f64
        where F: FnOnce() -> f64;
}
