pub mod binary;
pub mod multi;
pub mod tree;

use std::ops::Not;

pub trait Label: Clone + Eq + Not {
    fn is_member_of(&self, rhs: &Self) -> bool;
}

pub trait MultiLabel: Label {

}

pub trait HierarchicalLabel: Label {
    fn is_parent_of(&self, rhs: &Self) -> bool;
    fn is_child_of(&self, rhs: &Self) -> bool;

    fn parent(&self) -> Option<Self>;
    fn common_parent(&self, rhs: &Self) -> Option<Self>;
}
