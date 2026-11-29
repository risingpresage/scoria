use std::fs;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};

pub trait ByteStream: Read + Write + Send {}
impl ByteStream for TcpStream {}
impl ByteStream for UnixStream {}

pub enum ListenerHandle {
    Tcp {
        listener: TcpListener,
        addr: SocketAddr,
    },
    Unix {
        listener: UnixListener,
        path: PathBuf,
    },
}

impl ListenerHandle {
    pub fn bind_tcp(addr: &str) -> io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        let local = listener.local_addr()?;
        Ok(Self::Tcp {
            listener,
            addr: local,
        })
    }

    pub fn bind_unix(path: &Path) -> io::Result<Self> {
        if path.exists() {
            if UnixStream::connect(path).is_ok() {
                return Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    format!(
                        "unix socket {} is already served by a live process",
                        path.display()
                    ),
                ));
            }
            fs::remove_file(path)?;
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let listener = UnixListener::bind(path)?;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        Ok(Self::Unix {
            listener,
            path: path.to_path_buf(),
        })
    }

    pub fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        match self {
            Self::Tcp { listener, .. } => listener.set_nonblocking(nonblocking),
            Self::Unix { listener, .. } => listener.set_nonblocking(nonblocking),
        }
    }

    pub fn accept(&self) -> io::Result<Box<dyn ByteStream>> {
        match self {
            Self::Tcp { listener, .. } => listener
                .accept()
                .map(|(s, _)| Box::new(s) as Box<dyn ByteStream>),
            Self::Unix { listener, .. } => listener
                .accept()
                .map(|(s, _)| Box::new(s) as Box<dyn ByteStream>),
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Self::Tcp { addr, .. } => format!("http://{addr}"),
            Self::Unix { path, .. } => format!("unix://{}", path.display()),
        }
    }
}

impl Drop for ListenerHandle {
    fn drop(&mut self) {
        if let Self::Unix { path, .. } = self {
            let _ = fs::remove_file(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uds_refuses_live_socket_and_cleans_stale_socket() {
        let dir = std::env::temp_dir();
        let sock = dir.join(format!("scoria_uds_guard_{}.sock", std::process::id()));
        let _ = fs::remove_file(&sock);

        // Stale socket file on disk (no listener) gets cleaned cleanly.
        fs::write(&sock, b"").unwrap();
        let h1 = ListenerHandle::bind_unix(&sock).expect("bind over stale socket");
        let perm = fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(perm, 0o600);

        // Second bind while first listener is alive must fail with AddrInUse.
        let err = ListenerHandle::bind_unix(&sock).err().expect("must fail");
        assert_eq!(err.kind(), io::ErrorKind::AddrInUse);

        drop(h1);
        assert!(!sock.exists(), "Drop should unlink socket file");
    }
}
