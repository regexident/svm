//! Identifiers used for referencing training examples.
//!
//! Every type that implements `Eq + Ord + Hash + Copy` is a valid `Identifier`.
//!
//! As such *stdlib* comes with batteries already included:
//!
//! - `usize`, `isize`
//! - `u8`, `i8`
//! - `u16`, `i16`
//! - `u32`, `i32`
//! - `i64`, `i64`
//!
//! Implementors of `Identifier` are expected to be light-weight and cheaply copied.

use std::hash::Hash;

/// A trait for identifying training examples.
pub trait Trait: Eq + Ord + Hash + Copy {}

impl<T> Trait for T where T: Eq + Ord + Hash + Copy {}
