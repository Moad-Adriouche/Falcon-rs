//! Cooperative cancellation. One token, shared by clones: the
//! caller keeps a clone, hands the original to the request, and
//! cancels from any thread. The backend checks the flag between
//! tokens; the drain checks it while waiting. Nothing here spawns
//! work or invents a timeout: the token is only a flag.

pub use falcon_backends::CancellationToken;
