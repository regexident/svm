pub mod binary;
pub mod multi;
pub mod tree;

use std::ops::Not;

pub trait Trait: Clone + Eq + Not {
    fn is_member_of(&self, rhs: &Self) -> bool;
}
