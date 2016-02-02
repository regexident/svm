pub mod binary;

use self::binary::Error as BinaryError;

#[derive(Debug)]
pub enum Error {
    Binary(BinaryError)
}
