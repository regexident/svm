pub mod binary;

use std::ops::Not;

pub trait Label: Clone + Eq + Not {
    fn is_member_of(&self, rhs: &Self) -> bool;
}
