//! Loopback port utilities for server lifecycle.
//!
//! Bind to `127.0.0.1` literally (never `localhost`) — the Rust client does not
//! fall back from a `localhost`→`::1` resolution, so IPv4 loopback is fixed.

use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::time::Duration;

/// Whether a loopback port can be bound (i.e. nothing is using it).
pub fn is_port_free(port: u16) -> bool {
    TcpListener::bind((Ipv4Addr::LOCALHOST, port)).is_ok()
}

/// Ask the OS for a free loopback port.
pub fn free_port() -> Option<u16> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).ok()?;
    listener.local_addr().ok().map(|a| a.port())
}

/// Whether something is listening on a loopback port (upstream liveness).
///
/// This is the `not is_port_free` signal the launcher uses to infer the server
/// is up before probing the proxy target.
pub fn is_port_listening(port: u16) -> bool {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_ok()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Whether `port` becomes bindable within two seconds. Other tests in this
    /// binary bind ephemeral loopback ports in parallel, and one of them can be
    /// handed the port a test just released and hold it for a moment; that
    /// failed `a_dropped_listener_frees_its_port` on Linux and macOS CI. A
    /// short wait tolerates the transient holder; a port that never frees still
    /// fails.
    fn frees_soon(port: u16) -> bool {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if is_port_free(port) {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn free_port_is_bindable() {
        let port = free_port().unwrap();
        // Just released by free_port -> bindable again.
        assert!(frees_soon(port));
    }

    #[test]
    fn bound_port_is_listening_and_not_free() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        assert!(is_port_listening(port)); // OS accepts into the backlog
        assert!(!is_port_free(port)); // in use
    }

    #[test]
    fn a_dropped_listener_frees_its_port() {
        // No connection is made here: a connection that was queued on the
        // listener can leave the port in a closing state for a moment on some
        // systems, which is the OS's business, not this check's.
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        assert!(!is_port_free(port));
        drop(listener);
        assert!(frees_soon(port));
    }
}
