pub trait Cache {
    fn get_or_insert<F>(&mut self, key: (usize, usize), f: F) -> f64 where F: FnOnce() -> f64;
}
